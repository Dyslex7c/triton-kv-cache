"""Probe standalone Qwen KV capacity under a reproducible MPS process memory limit."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def worker(args):
    import torch
    from growing_cache import GrowingKVCache

    config = json.loads(args.config.read_text())
    layers, kv_heads = config["num_hidden_layers"], config["num_key_value_heads"]
    heads = config["num_attention_heads"]
    dim = config["hidden_size"] // heads
    limit = args.limit_mib * 2**20
    backend = getattr(torch, args.device)
    cuda = args.device == "cuda"
    recommended = torch.cuda.get_device_properties(0).total_memory if cuda else torch.mps.recommended_max_memory()
    if limit > recommended or not recommended:
        raise ValueError("Allocation limit exceeds available device memory")
    backend.set_per_process_memory_fraction(limit / recommended)
    b, t = args.probe
    record = {"batch": b, "context_tokens": t, "format": args.format,
              "hardware": torch.cuda.get_device_name() if cuda else torch.backends.mps.get_name(), "torch": str(torch.__version__),
              "recommended_working_set_bytes": recommended, "process_limit_bytes": limit}
    stage = "input allocation"
    layer = None
    try:
        # A constant cache makes the correct output exactly one for every head.
        # The source is shared across layer prefills. Every layer owns its encoded cache.
        options = {"device": args.device, "dtype": torch.float16}
        prompt = torch.ones((b, kv_heads, t - 1, dim), **options)
        one = torch.ones((b, kv_heads, 1, dim), **options)
        q = torch.ones((b, heads, dim), **options)
        scale = torch.ones((), device=args.device)
        caches = []
        stage = "prefill"
        for layer in range(layers):
            cache = GrowingKVCache(args.format, scales=(scale, scale) if args.format == "fp8" else None)
            cache.prefill(prompt, prompt)
            caches.append(cache)
        backend.synchronize()
        del prompt
        backend.empty_cache()
        outputs = []
        for layer, cache in enumerate(caches):
            stage = "append"
            cache.append(one, one)
            stage = "decode"
            outputs.append(cache.decode(q))
        backend.synchronize()
        record["cache_bytes"] = sum(c.storage_bytes()["total"] for c in caches)
        if cuda:
            record["peak_allocator_bytes"] = torch.cuda.max_memory_allocated()
        else:
            record["driver_allocated_bytes_after_decode"] = torch.mps.driver_allocated_memory()
        for out in outputs:
            if not torch.all(out.cpu() == 1):
                raise AssertionError("The full-context decode produced incorrect values")
        record["status"] = "passed"
    except RuntimeError as exc:
        if not isinstance(exc, torch.OutOfMemoryError) and "mps backend out of memory" not in str(exc).lower():
            raise
        record.update(status="allocator_oom", stage=stage, layer_index=layer, error=str(exc))
    print(json.dumps(record, allow_nan=False))


def sweep(args):
    config = json.loads(args.config.read_text())
    limit_t = config["max_position_embeddings"]
    trials = {}

    def trial(fmt, batch, context):
        key = fmt, batch, context
        if key not in trials:
            command = [sys.executable, __file__, "--device", args.device, "--config", str(args.config),
                       "--limit-mib", str(args.limit_mib), "--format", fmt,
                       "--probe", str(batch), str(context)]
            proc = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
            result = json.loads(proc.stdout)
            trials[key] = result
            print(f"{fmt} B={batch} T={context} {result['status']}", flush=True)
        return trials[key]["status"] == "passed"

    def bracket(check, units, step):
        # Exponential search followed by bisection on this axis. Keep the actual
        # successful shape and its tested failing neighbor in the raw evidence.
        lo, hi = 0, 1
        while check(hi * step):
            lo = hi
            if lo == units:
                return {"largest_pass": lo * step, "next_oom": None, "step": step}
            hi = min(hi * 2, units)
        while hi - lo > 1:
            mid = (hi + lo) // 2
            if check(mid * step):
                lo = mid
            else:
                hi = mid
        return {"largest_pass": lo * step, "next_oom": hi * step, "step": step}

    boundaries = {}
    for fmt in ("fp16", "fp8", "int8"):
        batch_result = bracket(lambda b: trial(fmt, b, args.fixed_context), args.max_batch, 1)
        context_result = bracket(lambda t: trial(fmt, args.fixed_batch, t),
                                 limit_t // args.context_step, args.context_step)
        boundaries[fmt] = {"batch_at_fixed_context": batch_result, "context_at_fixed_batch": context_result}
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_config": config.get("_name_or_path", args.config.parent.name),
            "num_layers": config["num_hidden_layers"],
            "method": "Fresh process per shape. All layers hold independent KV tensors. Prefill T-1 "
                      "synthetic tokens, append one token and check a real fused attention result for every "
                      "layer. The limit covers the device allocator including temporaries. The model weights "
                      "and non-attention layers are excluded. Context boundaries use a fixed token grid.",
            "device": args.device, "process_limit_mib": args.limit_mib, "fixed_batch": args.fixed_batch,
            "fixed_context": args.fixed_context, "context_step": args.context_step,
            "max_batch_searched": args.max_batch, "model_context_limit": limit_t,
            "boundaries": boundaries, "trials": list(trials.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps","cuda"], default="mps")
    parser.add_argument("--config", type=Path, default=Path(".models/qwen-fp16/config.json"))
    parser.add_argument("--limit-mib", type=int, default=2048)
    parser.add_argument("--fixed-batch", type=int, default=4)
    parser.add_argument("--fixed-context", type=int, default=8192)
    parser.add_argument("--context-step", type=int, default=512)
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--format", choices=("fp16", "fp8", "int8"), help=argparse.SUPPRESS)
    parser.add_argument("--probe", type=int, nargs=2, metavar=("B", "T"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    model_limit = json.loads(args.config.read_text())["max_position_embeddings"]
    if (min(args.limit_mib, args.fixed_batch, args.max_batch) < 1 or
            not 2 <= args.context_step <= model_limit or not 2 <= args.fixed_context <= model_limit):
        parser.error("Invalid allocation limit, batch, or context settings")
    if args.probe:
        if not args.format or args.probe[0] < 1 or not 2 <= args.probe[1] <= model_limit:
            parser.error("A probe requires a format, positive batch and valid context")
        worker(args)
    elif args.output:
        report = sweep(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        parser.error("Specify a path for --output")

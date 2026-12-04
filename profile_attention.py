r"""Time one-token GQA decode on a resident FP16, E4M3FN FP8 or groupwise INT8 cache.

Example CUDA counter capture (Nsight Compute, one launch after warmup):
  ncu --nvtx --nvtx-include 'kvqt_decode/' --launch-count 1 --set full \
      -o kvqt-decode python profile_attention.py --device cuda --ncu \
      --contexts 2048 --blocks 32 --layouts factored
"""

from run_events import emit

import argparse
import json
import os
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch

from fused_attention import fp16_attention, fused_attention
from quantize_kv import quantize_kv
from validate_attention import attention_reference


QUERY_HEADS = 12
KV_HEADS = 2
HEAD_DIM = 128
GROUP_SIZE = 32
FP8_CALIBRATION_SHAPE = (1, KV_HEADS, 4096, HEAD_DIM)


def summarize(samples):
    return {
        "median": statistics.median(samples),
        "mean": statistics.mean(samples),
        "sample_sd": statistics.stdev(samples),
        "samples": samples,
    }


def measure(call, sync, launches, cuda_events, metal_timer):
    # Single-request wall latency includes Python dispatch and the completion wait.
    sync()
    start = time.perf_counter_ns()
    call()
    sync()
    single_us = (time.perf_counter_ns() - start) / 1_000

    # Amortize the final synchronization across consecutive launches on the same tensors.
    start = time.perf_counter_ns()
    for _ in range(launches):
        call()
    sync()
    values = {"single_wall_us": single_us,
              "queued_wall_us_per_launch": (time.perf_counter_ns() - start) / (1_000 * launches)}

    if cuda_events:
        begin, end = cuda_events
        begin.record()
        for _ in range(launches):
            call()
        end.record()
        end.synchronize()
        values["cuda_stream_us_per_launch"] = begin.elapsed_time(end) * 1_000 / launches
    if metal_timer is not None:
        values["gpu_command_buffer_us"] = metal_timer.measure(call)
    return values


def expected_output(q, k, v, int8=()):
    q = q.cpu()
    if int8:
        qk, qv, sk, sv = (tensor.cpu() for tensor in int8)
        groups = torch.arange(qk.shape[2]) // GROUP_SIZE
        k = qk.float() * sk[:, :, groups, :]
        v = qv.float() * sv[:, :, groups, :]
    else:
        k, v = k.cpu(), v.cpu()
    # Evaluate one query head at a time to bound the dense FP64 oracle's scratch space.
    expected = torch.empty_like(q, dtype=torch.float64)
    for head in range(QUERY_HEADS):
        kv_head = head // (QUERY_HEADS // KV_HEADS)
        ref = attention_reference(q[:, head:head + 1], k[:, kv_head:kv_head + 1], v[:, kv_head:kv_head + 1])
        expected[:, head:head + 1] = ref["output"]
    return expected


def prepare_fp8(k, v, seed):
    from fp8_cache import encode_fp8

    # Calibrate on the same synthetic distribution, with disjoint RNG state from the timed inputs.
    calibration_seed = (seed ^ 0xF8) % (2**64)
    rng = torch.Generator().manual_seed(calibration_seed)
    packed, scales = [], []
    calibration = {"seed": calibration_seed, "shape_per_tensor": list(FP8_CALIBRATION_SHAPE)}
    for name, source in (("key", k), ("value", v)):
        samples = torch.randn(FP8_CALIBRATION_SHAPE, dtype=torch.float16, generator=rng)
        scale = samples.abs().max().float() / 448
        source_cpu = source.cpu()
        packed.append(encode_fp8(source_cpu, scale).to(source.device))
        scales.append(scale.to(source.device))
        calibration[name] = {
            "scale": scale.item(),
            "values_outside_finite_range": int((source_cpu.float().abs() > scale * 448).sum()),
            "total_values": source.numel(),
        }
    return (*packed, *scales), calibration


def profile_shape(args, batch, tokens, metal_timer):
    emit("phase", "Preparing resident cache", batch=batch, context=tokens)
    rng = torch.Generator().manual_seed(args.seed)
    device = args.device
    sync = torch.cuda.synchronize if device == "cuda" else torch.mps.synchronize
    q = torch.randn(batch, QUERY_HEADS, HEAD_DIM, generator=rng, dtype=torch.float16).to(device)
    cache_shape = (batch, KV_HEADS, tokens, HEAD_DIM)
    k = torch.randn(cache_shape, generator=rng, dtype=torch.float16).to(device)
    v = torch.randn(cache_shape, generator=rng, dtype=torch.float16).to(device)
    out = torch.empty_like(q)
    caches = {"fp16": (k, v)}
    if set(args.layouts) - {"fp16", "fp8"}:
        caches["int8"] = quantize_kv(k, v, GROUP_SIZE)
    result = {"batch": batch, "context_tokens": tokens, "variants": []}
    if "fp8" in args.layouts:
        from fused_attention import fp8_attention

        caches["fp8"], result["fp8_calibration"] = prepare_fp8(k, v, args.seed)

    calls = {}
    cache_formats = {layout: layout if layout in ("fp16", "fp8") else "int8" for layout in args.layouts}
    for block in args.blocks:
        for layout in args.layouts:
            common = dict(block_t=block, out=out, num_warps=args.warps)
            if layout == "fp16":
                call = partial(fp16_attention, q, k, v, **common)
            elif layout == "fp8":
                call = partial(fp8_attention, q, *caches["fp8"], **common)
            else:
                call = partial(fused_attention, q, *caches["int8"], group_size=GROUP_SIZE,
                               scale_layout=layout, **common)
            calls[(block, layout)] = call

    references = {}
    errors = {}
    for key, call in calls.items():
        emit("phase", "Warming up and checking attention", layout=key[1], block=key[0])
        # A missing store must fail even when the previous variant produced the same output.
        out.fill_(float("nan"))
        for _ in range(args.warmup):
            call()
        sync()
        fmt = cache_formats[key[1]]
        if fmt not in references:
            if fmt == "fp8":
                # PyTorch's native CPU dtype independently decodes the bytes fed to the Triton kernel.
                fk, fv, sk, sv = (t.cpu() for t in caches[fmt])
                dk = fk.view(torch.float8_e4m3fn).float() * sk
                dv = fv.view(torch.float8_e4m3fn).float() * sv
                references[fmt] = expected_output(q, dk, dv)
            else:
                references[fmt] = expected_output(q, k, v, caches[fmt] if fmt == "int8" else ())
        expected = references[fmt]
        observed = out.cpu().double()
        torch.testing.assert_close(observed, expected, atol=5e-5, rtol=1e-3)
        errors[key] = (observed - expected).abs().max().item()

    if args.ncu:
        # Setup, quantization, and Triton compilation occur outside the NVTX range.
        with torch.cuda.nvtx.range("kvqt_decode"):
            next(iter(calls.values()))()
            sync()
        print(f"Completed target range kvqt_decode: B={batch}, T={tokens}, "
              f"block={args.blocks[0]}, layout={args.layouts[0]}, warps={args.warps}")
        return

    events = None
    if device == "cuda":
        events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for event in events:  # Initialize lazy event handles before timed rounds.
            event.record()
        sync()
    order_rng = random.Random(args.seed)
    order = list(calls)
    samples = {key: {} for key in order}
    for repeat in range(args.repeats):
        emit("phase", "Timing attention", repeat=repeat + 1, total=args.repeats)
        order_rng.shuffle(order)
        for key in order:
            trial = measure(calls[key], sync, args.launches, events, metal_timer)
            for metric, value in trial.items():
                samples[key].setdefault(metric, []).append(value)

    for (block, layout), metrics in samples.items():
        fmt = cache_formats[layout]
        cache = caches[fmt]
        payload_bytes = sum(t.numel() * t.element_size() for t in cache[:2])
        scale_bytes = sum(t.numel() * t.element_size() for t in cache[2:])
        times = metrics["queued_wall_us_per_launch"]
        variant = {
            "block_t": block, "layout": layout, "num_warps": args.warps,
            "cache_format": fmt, "cache_payload_bytes": payload_bytes, "cache_scale_bytes": scale_bytes,
            "cache_tensor_bytes": payload_bytes + scale_bytes,
            "equivalent_tokens_per_s": 1e6 * batch / statistics.median(times),
            "equivalent_tokens_per_s_samples": [1e6 * batch / us for us in times],
            "output_max_abs_error": errors[(block, layout)],
            **{name: summarize(values) for name, values in metrics.items()},
        }
        result["variants"].append(variant)
        print(f"B={batch} T={tokens:5} {layout:6} block={block:2} "
              f"single={variant['single_wall_us']['median']:.1f} us  "
              f"queued={variant['queued_wall_us_per_launch']['median']:.1f} us", flush=True)
    return result


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=["cuda", "mps"])
    parser.add_argument("--contexts", nargs="+", type=int)
    parser.add_argument("--batches", nargs="+", type=int, default=[1])
    parser.add_argument("--blocks", nargs="+", type=int, choices=[8, 16, 32, 64, 128])
    parser.add_argument("--layouts", nargs="+", choices=["fp16", "fp8", "gather", "group", "factored"],
                        help="Cache format and scale strategy. Default sweep: fp16 gather group.")
    parser.add_argument("--warps", type=int, choices=[1, 2, 4, 8], default=4)
    parser.add_argument("--warmup", type=int, default=3, help="Untimed calls per specialization")
    parser.add_argument("--repeats", type=int, default=7, help="Timed rounds per variant")
    parser.add_argument("--launches", type=int, default=4, help="Calls per queued timing sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metal-timestamps", action="store_true",
                        help="Measure a separately submitted Metal command buffer with GPU timestamps")
    parser.add_argument("--ncu", action="store_true", help="Run a single warmed launch in an NVTX range")
    args = parser.parse_args()
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "mps")
    args.contexts = args.contexts or ([2048] if args.ncu else [256, 2048, 8192])
    args.blocks = args.blocks or ([32] if args.ncu else [16, 32, 64])
    args.layouts = args.layouts or (["group"] if args.ncu else ["fp16", "gather", "group"])
    if min(*args.contexts, *args.batches, args.warmup, args.launches) < 1 or args.repeats < 2:
        parser.error("Use positive sizes/warmups/launches and at least two timing repeats.")
    if any(len(set(seq)) != len(seq) for seq in (args.contexts, args.batches, args.layouts, args.blocks)):
        parser.error("Pass each shape or variant once.")
    if args.ncu and (args.device != "cuda" or args.output or
                     any(len(seq) != 1 for seq in (args.contexts, args.batches, args.layouts, args.blocks))):
        parser.error("--ncu requires CUDA and one shape/layout/block. Supply the report path to ncu -o.")
    if args.metal_timestamps and args.device != "mps":
        parser.error("--metal-timestamps requires --device mps.")
    if os.environ.get("TRITON_INTERPRET") == "1":
        parser.error("Unset TRITON_INTERPRET to measure GPU kernels.")
    return args


@torch.inference_mode()
def main():
    args = arguments()
    metal_timer = None
    if args.metal_timestamps:
        from metal_timing import MetalTimer
        metal_timer = MetalTimer()
    if args.device == "cuda":
        hardware = torch.cuda.get_device_name()
    else:
        hardware = torch.backends.mps.get_name()
    report = {
        "utc_start": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv], "device": args.device,
        "hardware": hardware, "platform": platform.platform(), "python": platform.python_version(),
        "torch": str(torch.__version__), "triton": version("triton"), "cuda": torch.version.cuda,
        "query_heads": QUERY_HEADS, "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "group_size": GROUP_SIZE,
        "seed": args.seed, "warmup_per_variant": args.warmup, "repeats": args.repeats,
        "launches_per_queued_sample": args.launches,
        "method": "Fixed synthetic cache, reused output, cache encoding excluded. Synchronize before each "
                  "single-call wall timing and after each single call or queued run. Interleave "
                  "warmed variants in a seeded random order each round.",
        "output_oracle": "Dense CPU PyTorch FP64 attention with the same cache values, checked "
                         "before timing for every specialization with atol=5e-5 and rtol=1e-3.",
        "cache_tensor_bytes_definition": "Elements times element size for one layer's unique K/V "
                                         "storage, including scale tensors. DRAM transfers require counters.",
        "equivalent_tokens_per_s_definition": "Aggregate one-layer decode rate, batch size divided by "
                                              "median queued wall seconds per launch. Each launch processes "
                                              "one query token per sequence. Rate samples use each trial.",
        "shapes": [],
    }
    if "fp8" in args.layouts:
        report["fp8_format"] = (
            "Standalone E4M3FN packed in uint8, with separate FP32 K/V tensor scales. Each scale is "
            "max absolute value / 448 on an independent deterministic FP16 normal calibration sample."
        )
    if args.device == "cuda":
        report["cuda_compute_capability"] = torch.cuda.get_device_capability()
        report["cuda_stream_us_definition"] = "CUDA event interval per queued launch, including stream idle gaps."
    else:
        report["metal_triton_plugin"] = version("nbx-triton-apple")
    if metal_timer is not None:
        report["gpu_command_buffer_us_definition"] = (
            "GPUEndTime minus GPUStartTime of a separate, warmed Metal command buffer for one decode call."
        )
    for batch in args.batches:
        for context in args.contexts:
            result = profile_shape(args, batch, context, metal_timer)
            if result:
                report["shapes"].append(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Benchmark consecutive single-token KV appends and attention decodes for one Qwen layer."""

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
from importlib.metadata import version
from pathlib import Path

import torch

from growing_cache import GrowingKVCache
from profile_attention import GROUP_SIZE, HEAD_DIM, KV_HEADS, QUERY_HEADS, expected_output, prepare_fp8, summarize
from validate_growing_cache import reference_prefix


MODES = ("fp16", "fp8", "int8")


def benchmark_shape(args, batch, first, sync):
    emit("phase", "Preparing growing cache", batch=batch, context=first)
    rng = torch.Generator().manual_seed(args.seed)
    last = first + args.steps - 1
    k, v = (torch.randn(batch, KV_HEADS, last, HEAD_DIM, generator=rng, dtype=torch.float16) for _ in range(2))
    queries = torch.randn(batch, QUERY_HEADS, args.steps, HEAD_DIM, generator=rng, dtype=torch.float16)
    updates = [(queries[:, :, i].contiguous().to(args.device),
                k[:, :, t:t + 1].contiguous().to(args.device), v[:, :, t:t + 1].contiguous().to(args.device))
               for i, t in enumerate(range(first - 1, last))]
    prompt = tuple(x[:, :, :first - 1].contiguous().to(args.device) for x in (k, v))
    packed, calibration = prepare_fp8(k, v, args.seed)
    cpu_scales = packed[2:]
    device_scales = tuple(s.to(args.device) for s in cpu_scales)
    del packed
    references = {}
    for mode in MODES:
        dense = reference_prefix(mode, k, v, cpu_scales, GROUP_SIZE)[1]
        references[mode] = expected_output(queries[:, :, -1], *dense)
        del dense

    def start_cache(mode):
        cache = GrowingKVCache(mode, group_size=GROUP_SIZE, scales=device_scales if mode == "fp8" else None)
        if first > 1:
            cache.prefill(*prompt)
        return cache

    # Warm every context specialization, validate the last query and capture storage off the clock.
    storage = {}
    for mode in MODES:
        emit("phase", "Warming up and checking cache", mode=mode)
        for _ in range(args.warmup):
            cache = start_cache(mode)
            history = []
            for q, key, value in updates:
                cache.append(key, value)
                out = cache.decode(q)
                history.append(cache.storage_bytes())
            sync()
        torch.testing.assert_close(out.cpu().double(), references[mode], rtol=1e-3, atol=5e-5)
        storage[mode] = history
        del cache, out

    elapsed = {mode: [] for mode in MODES}
    order = list(MODES)
    order_rng = random.Random(args.seed)
    for repeat in range(args.repeats):
        emit("phase", "Timing cache append and decode", repeat=repeat + 1, total=args.repeats)
        order_rng.shuffle(order)
        for mode in order:
            cache = start_cache(mode)
            sync()
            start = time.perf_counter_ns()
            for q, key, value in updates:
                cache.append(key, value)
                out = cache.decode(q)
            sync()
            elapsed[mode].append((time.perf_counter_ns() - start) / 1e6)
            if cache.length != last:
                raise RuntimeError("Timed append loop produced an incorrect cache length")
            del cache, out

    split = {}
    if args.split_phases:
        for mode in MODES:
            appends, decodes = [], []
            for _ in range(args.repeats):
                cache = start_cache(mode)
                sync()
                for q, key, value in updates:
                    start = time.perf_counter_ns()
                    cache.append(key, value)
                    sync()
                    middle = time.perf_counter_ns()
                    cache.decode(q)
                    sync()
                    appends.append((middle-start)/1e6)
                    decodes.append((time.perf_counter_ns()-middle)/1e6)
            split[mode] = dict(append_ms=summarize(appends), attention_ms=summarize(decodes))
    variants = []
    for mode in MODES:
        times_ms = elapsed[mode]
        token_rates = [1000 * batch * args.steps / ms for ms in times_ms]
        samples_per_step = [ms / args.steps for ms in times_ms]
        variants.append({
            "mode": mode,
            "sequence_wall_ms": summarize(times_ms),
            "wall_ms_per_step": summarize(samples_per_step),
            "equivalent_tokens_per_s": 1000 * batch * args.steps / statistics.median(times_ms),
            "equivalent_tokens_per_s_samples": token_rates,
            "persistent_bytes_after_each_step": storage[mode],
            "final_storage_bytes": storage[mode][-1],
        })
    print(f"B={batch} visible T={first}..{last} wall ms/step: " +
          ", ".join(f"{row['mode']} {row['wall_ms_per_step']['median']:.3f}" for row in variants), flush=True)
    return {
        "batch": batch, "prefill_tokens": first - 1, "first_visible_tokens": first, "last_visible_tokens": last,
        "int8_groups_closed_at_visible_tokens": [n for n in range(first, last + 1) if n % GROUP_SIZE == 0],
        "crosses_int8_group_boundary": (first - 1) // GROUP_SIZE != (last - 1) // GROUP_SIZE,
        "synchronized_phase_wall_times": split, "fp8_calibration": calibration, "variants": variants,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-phases", action="store_true", help="Separate diagnostic pass with synchronization after each operation")
    parser.add_argument("--device", choices=["mps", "cuda"], default="mps")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--contexts", nargs="+", type=int, default=[128, 2048],
                        help="Visible cache lengths for the first measured query")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2, help="Untimed full append/decode trajectories per mode")
    parser.add_argument("--repeats", type=int, default=7, help="Interleaved measurement rounds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if min(*args.batches, *args.contexts, args.steps, args.warmup) < 1 or args.repeats < 2:
        parser.error("Use positive sizes, warmup and step counts, and at least two repeats")
    if os.environ.get("TRITON_INTERPRET") == "1":
        parser.error("Unset TRITON_INTERPRET for GPU timing")
    backend = torch.cuda if args.device == "cuda" else torch.mps
    hardware = torch.cuda.get_device_name() if args.device == "cuda" else torch.backends.mps.get_name()
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "command": [sys.executable, *sys.argv],
        "device": args.device, "hardware": hardware, "platform": platform.platform(),
        "python": platform.python_version(), "torch": str(torch.__version__), "triton": version("triton"),
        "seed": args.seed, "query_heads": QUERY_HEADS, "kv_heads": KV_HEADS, "head_dim": HEAD_DIM,
        "group_size": GROUP_SIZE, "steps": args.steps, "warmup_per_mode": args.warmup, "repeats": args.repeats,
        "method": "Fresh prefilled one-layer cache per trajectory. Synchronize after prefill, time consecutive "
                  "one-token append and decode calls, synchronize after the final decode. Timings include new "
                  "token encoding, live INT8 group updates, contiguous cache copies, output allocations, "
                  "Python dispatch and final synchronization. Inputs are synthetic and already on device.",
        "equivalent_tokens_per_s_definition": "Batch times decoded steps divided by median trajectory wall "
                                              "seconds. Each token contributes one layer's decode.",
        "storage_definition": "Persistent K/V payload, scales, and FP16 live-group input after each append.",
        "shapes": [benchmark_shape(args, batch, first, backend.synchronize)
                   for batch in args.batches for first in args.contexts],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

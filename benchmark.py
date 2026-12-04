"""Benchmark a vLLM KV cache dtype with FP16 model weights."""

from run_events import emit

import argparse
import json
import math
import os
import re
import shlex
import statistics
import subprocess
from pathlib import Path


def measure(command, output, label):
    emit("phase", "Running vLLM benchmark", trial=label)
    raw = output / f"{label}.json"
    command = [*command, "--output-json", str(raw)]
    (output / f"{label}-command.txt").write_text(shlex.join(command) + "\n")
    log = output / f"{label}.log"
    print(f"Running {label}. Log at {log}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f"{label} exited with status {result.returncode}. See {log}")
    return json.loads(raw.read_text()), log


def summarize(samples):
    if not all(math.isfinite(x) and x > 0 for x in samples):
        raise ValueError(f"Invalid benchmark samples: {samples}")
    return {"n": len(samples), "mean": statistics.mean(samples),
            "sample_sd": statistics.stdev(samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local FP16 model directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="New results directory")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "fp8"), default="auto",
                        help="Use the model dtype (FP16) or request vLLM's FP8 KV cache")
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error("The model directory must exist")
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    os.environ.update(HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
    engine = [
        "--model", str(args.model.resolve()), "--dtype", "half", "--kv-cache-dtype", args.kv_cache_dtype,
        "--no-enable-prefix-caching", "--max-model-len", "512", "--max-num-seqs", "4",
        "--max-num-batched-tokens", "512", "--kv-cache-memory-bytes", "100663296",
        "--seed", "42",
    ]
    for name in ("throughput", "latency"):
        with (output / f"{name}-help.txt").open("w") as help_file:
            subprocess.run(["vllm", "bench", name, "--help"], stdout=help_file,
                           stderr=subprocess.STDOUT, check=True)

    throughput = ["vllm", "bench", "throughput", *engine, "--backend", "vllm",
                  "--dataset-name", "random", "--random-input-len", "128",
                  "--random-output-len", "32", "--num-warmups", "4", "--num-prompts", "8"]
    metrics = {"output_tokens_per_s": [], "total_tokens_per_s": [], "requests_per_s": []}
    for trial in range(1, 4):
        raw, log = measure(throughput, output, f"throughput-{trial}")
        # vLLM saves total tokens in JSON and prints the generated token count to stdout.
        match = re.search(r"Total num output tokens:\s*(\d+)", log.read_text())
        if raw["num_requests"] != 8 or not match or int(match[1]) != 8 * 32:
            raise ValueError(f"Unexpected completed workload. See {log}")
        metrics["output_tokens_per_s"].append(int(match[1]) / raw["elapsed_time"])
        metrics["total_tokens_per_s"].append(raw["tokens_per_second"])
        metrics["requests_per_s"].append(raw["requests_per_second"])

    summary = {"throughput": {name: summarize(values) for name, values in metrics.items()},
               "batch_latency_s": {}}
    for batch_size in (1, 4):
        latency = ["vllm", "bench", "latency", *engine, "--input-len", "128",
                   "--output-len", "32", "--batch-size", str(batch_size),
                   "--num-iters-warmup", "2", "--num-iters", "5"]
        raw, log = measure(latency, output, f"latency-batch-{batch_size}")
        if len(raw["latencies"]) != 5:
            raise ValueError(f"Missing batch latency samples. See {log}")
        summary["batch_latency_s"][str(batch_size)] = summarize(raw["latencies"])
    report = json.dumps(summary, indent=2, allow_nan=False)
    (output / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

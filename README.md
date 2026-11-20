# Qwen FP16 KV-cache baseline

This experiment serves Qwen2.5-1.5B-Instruct with vLLM on a 16 GB Apple M3 (for now, we're gonna use GPU too). It uses FP16 model weights and an FP16 KV cache. The source checkpoint is BF16. `prepare_model.py` pins the model revision, checks the source checksum, casts its weights to FP16, and verifies every saved tensor's shape and dtype. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

## Measured on November 19, 2026

With four concurrent requests, the HTTP server generated **72.83 ± 0.83 output tokens/s** and averaged **37.30 ± 0.83 ms per output token after the first**. The chat endpoint returned “Paris” for the capital of France. [Serving summary](results/serving-final/summary.json) · [Chat exchange](results/serving-final/chat.json)

| Built-in benchmark | Metric | Mean ± sample standard deviation |
| --- | --- | ---: |
| `bench throughput` | Generated tokens/s | 70.47 ± 0.24 |
| `bench throughput` | Prompt + generated tokens/s | 352.36 ± 1.21 |
| `bench latency`, batch 1 | Time to finish the batch | 1.344 ± 0.030 s |
| `bench latency`, batch 4 | Time to finish the batch | 1.873 ± 0.050 s |
| `bench serve`, concurrency 4 | Time to first token | 598.60 ± 8.13 ms |
| `bench serve`, concurrency 4 | End-to-end request latency | 1.755 ± 0.020 s |

Both throughput figures average three trials, each with four warmup requests and eight measured requests. Offline batch latencies average five iterations after two warmups. HTTP serving uses greedy decoding, while the offline commands use their built-in sampling settings. All runs use a 512-token context limit, at most four sequences and a 96 MiB KV cache budget. The measurements are specific to Apple Metal. [Offline summary](results/offline/summary.json) · [Hardware and package versions](results/metal.json) · [Weight verification](results/model.json)

## FP8 KV cache on the Apple M3

On November 19, 2026, both `vllm bench throughput` and `vllm serve` exited during engine configuration with `--kv-cache-dtype fp8`. vLLM Metal 0.33.0 rejects FP8 for the paged KV cache. The attempted run kept Qwen's FP16 weights and the FP16 benchmark settings. FP8 throughput, maximum resident batch size, and maximum per-request context are **unmeasured**. The engine exited before allocating the cache or processing a request. The configured four sequences and 512 tokens are workload limits. [Throughput log](results/fp8/offline/throughput-1.log) · [Server log](results/fp8/serving/server.log) · [Metal dtype validation](https://github.com/vllm-project/vllm-metal/blob/v0.33.0/vllm_metal/platform.py#L690-L718)

The same benchmark runners accept FP8 on a backend that supports it:

```bash
python benchmark.py --model .models/qwen-fp16 --output-dir results/fp8/offline-repeat --kv-cache-dtype fp8
bash run_serving.sh .models/qwen-fp16 results/fp8/serving-repeat fp8
```

These commands reproduce the fixed workload. Measuring capacity requires a separate run with the artificial 96 MiB cache cap lifted, context length held fixed while varying resident batch size, and batch size held fixed while varying context length. Record cache preemption, model limits, and allocator OOMs separately. For a hardware-matched comparison, measure FP16 and FP8 on the same device.

## Reproduce the local run

From the project directory on an Apple Silicon Mac with Metal access and Python 3.12, install the matching vLLM core and Metal plugin into a virtual environment. The upstream core wheel carries a `+cpu` build label. The plugin selects the Apple GPU at runtime. [vLLM Metal](https://github.com/vllm-project/vllm-metal)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install \
  'https://github.com/vllm-project/vllm/releases/download/v0.33.0rc3/vllm-0.33.0%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl' \
  'https://github.com/vllm-project/vllm-metal/releases/download/v0.33.0/vllm_metal-0.33.0-cp312-cp312-macosx_15_0_arm64.whl'
python prepare_model.py
python smoke.py metal --output results/metal-repeat.json
python benchmark.py --model .models/qwen-fp16 --output-dir results/offline-repeat
bash run_serving.sh .models/qwen-fp16 results/serving-repeat
```

The serving script binds to loopback, checks the model list, requests a chat completion, then runs the installed `vllm bench serve` three times. Each trial sends four warmup requests followed by eight measured requests at concurrency four. The random dataset targets 128 prompt tokens and 32 generated tokens per request. The seed is 42, early stopping on EOS is disabled for the benchmark, and prefix caching is disabled. Each trial saves vLLM's raw JSON, log and command. The script shuts down its server on exit.

Output throughput counts generated tokens per wall-clock second across requests. Time to first token includes request handling and prefill. Time per output token measures streaming latency after the first token. All three are end-to-end serving metrics. [vLLM serving benchmark](https://docs.vllm.ai/en/v0.33.0/cli/bench/serve/)

## Local Triton verification

The standalone smoke test compiled a Triton add-one kernel to Metal Shading Language with the NeuroBrix Apple backend. PyTorch compiled the emitted shader and dispatched it on the M3. All 513 FP16 outputs, including the masked final block, matched exactly. vLLM used its own MLX backend for the serving benchmarks. [Triton verification](results/local-triton.json) · [Apple backend release](https://github.com/NeuroBrix/triton-ext/releases/tag/apple-v0.1.0%2Btriton3.8.0)

To reproduce from the project directory, install the pinned Apple backend in a separate environment and reuse the benchmark environment's PyTorch package for dispatch.

```bash
uv venv --python 3.12 --seed .venv/triton-check
.venv/triton-check/bin/python -m pip install --no-index --no-deps \
  'https://github.com/NeuroBrix/triton-ext/releases/download/apple-v0.1.0%2Btriton3.8.0/triton-3.8.0%2Bgit4a15f415.nbx1-cp312-cp312-macosx_15_0_arm64.whl#sha256=b9084dc93ae7f1468062a03e713d49c9add9a1c9a609fae753a7b32a13b7a223' \
  'https://github.com/NeuroBrix/triton-ext/releases/download/apple-v0.1.0%2Btriton3.8.0/nbx_triton_apple-0.1.0-cp312-cp312-macosx_15_0_arm64.whl#sha256=b9ed95c983b220b1fbf1300481b1e2f52a0435c10ee618ef7ccf60a132fe263c'
PYTHONPATH="$PWD/.venv/lib/python3.12/site-packages" \
  .venv/triton-check/bin/python local_triton.py --output results/local-triton-repeat.json
```

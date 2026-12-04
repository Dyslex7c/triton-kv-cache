# KV-cache quantization for Qwen decode

Group-wise INT8 reduced KV storage by **43.75%** on a 16 GB Apple M3. At batch 4 and 8,192 tokens, one layer’s decode took **1.201 ms with INT8** and **1.083 ms with FP16**. On 3,072 held-out WikiText-2 predictions, changing from FP16 to INT8 moved perplexity by **+0.00065**. The experiment uses Qwen2.5-1.5B-Instruct with the same verified FP16 weights for all three cache formats. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Weight verification](results/model.json)

## Browser workbench

On this Mac, double-click **Open KV Lab.command** in Finder. The dashboard uses the existing Triton and model environments. Select an experiment, configure the cache and workload, and click **Run experiment**. The browser shows live output, keeps run history across reloads, and offers the raw logs and results for download. Run files live in `.dashboard-runs/`.

The execution trace records timestamped experiment stages and samples the runner process's CPU and resident memory. CUDA hosts also sample device-wide GPU 0 utilization and memory when `nvidia-smi` exposes them. During generation, the console displays emitted text, inter-token wall times and the visible cache length. For INT8 it shows occupied positions in the current 32-token group. Hover or focus the trace and use the arrow keys to inspect samples. Run history retains these measurements for runs made with tracing enabled. Instrumented throughput includes dashboard event collection overhead.

On the L4, upload `kvqt-dashboard.tar.gz` into the existing `kvqt-l4` directory. From that directory, start the server once per GPU session:

```bash
tar -xzf kvqt-dashboard.tar.gz
/opt/userenv/.venv/bin/python3 dashboard.py
```

Open the dashboard through a private localhost port forward. With SSH access, run `ssh -N -L 8788:127.0.0.1:8787 YOUR_GPU_SSH_ALIAS` on the Mac, then visit `http://127.0.0.1:8788/`. Leave the dashboard and forward running while experimenting. A new GPU allocation may require restarting them. A terminal-only GPU session needs a port-forwarding facility to display the remote dashboard.

Generation, standalone attention, correctness, and perplexity use the selected device. CPU uses Triton's interpreter. The GPU host needs the project's Torch, Triton, and Transformers environment. Nsight profiling also requires `ncu` and access to performance counters. Native FP8 dashboard tasks use the calibrated checkpoint described below. The standalone FP8 quality evaluation uses its own calibration. Set `KVQT_PYTHON` or `KVQT_VLLM_PYTHON` to an absolute interpreter path before starting the server to override the detected environments. The built-in L4 reference view contains previously recorded measurements.

### L4 comparison workflow

1. Run **Prepare native FP8 checkpoint** after preparing Qwen. This references the original FP16 weights and creates a separate 56-tensor scale shard from the verified calibration report.
2. Run **Native perplexity** for each cache dtype in the vLLM environment. The FP8 run checks all 28 loaded K/V pairs inside the worker. Scoring uses one-token prefill chunks so later positions must attend to cached history. This slow quality workload is separate from performance measurements.
3. Run **vLLM offline baseline** and **vLLM serving baseline** for each dtype. Run **Repeated generation** for standalone FP16, software FP8 and INT8 on the same prompt. Its JSON contains per-trial decode intervals, tokens/s, ms/token, means and sample standard deviations after one warmup per format.
4. Use **vLLM resident capacity** and **Native context at fixed batch** for the two native axes. The probe reserves 2 GiB of cache and verifies pool-derived shapes with requests and a preemption check. **Standalone cache capacity** searches for actual allocator failures across 28 caches, with a separate 2 GiB allocator limit including temporary tensors.
5. Run **Growing cache** for combined timings and a separate synchronized diagnostic pass. Its JSON reports append and attention wall time independently. Synchronizing between operations adds overhead. Use **Nsight Compute** on the L4 for hardware counters before choosing a kernel tuning change.

## Standalone MVP verification on December 1, 2026

The hypothesis was that an eight-bit cache could fit longer contexts while preserving next-token quality. The standalone decoder now prefills a cache, appends each newly computed K/V pair, and runs fused attention for each generated token. The INT8 path keeps the FP16 values of only the unfinished 32-token group. An append recomputes that group's scales, copies the packed prefix into contiguous storage, and leaves completed groups' codes and scales intact. The implementation pays for that copy on each append. On the M3, 45 successive prefix checks passed across three formats, including independent comparisons of stored codes, scales, FP16 tail storage and attention outputs. [Growing cache](growing_cache.py) · [Validation results](results/growing-cache-validation.json)

### Decode with a growing cache

The table reports median wall time per one-layer **append plus attention** over eight consecutive steps. Every trajectory crosses a 32-token group boundary. Inputs are already on the GPU. Each timing includes quantization, cache copies, output allocation, dispatch and final synchronization. Prefill is outside the timing. Each shape has two warmup trajectories per format and seven interleaved trials. [Benchmark](benchmark_growing.py) · [Raw timings, throughput and bytes at every step](results/growing-benchmark.json)

| Batch | Visible context at first → last step | FP16 ms/step | Software FP8 ms/step | INT8 ms/step |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 → 135 | 0.149 | 0.255 | 0.293 |
| 1 | 2,048 → 2,055 | 0.384 | 0.790 | 0.654 |
| 4 | 128 → 135 | 0.128 | 0.193 | 0.258 |
| 4 | 2,048 → 2,055 | 0.665 | 1.043 | 1.275 |

With four sequences starting at 2,048 visible tokens, those timings correspond to 6,018 layer tokens/s for FP16, 3,835 for software FP8 and 3,138 for INT8. The November sweep below isolates attention on a resident cache to show how much of the work is in the kernel itself.

### Capacity and generated text

Under a **2 GiB PyTorch MPS allocator ceiling**, each trial allocated 28 independent layer caches in a fresh process, appended a token and checked a full-context attention output at every layer. These limits describe this standalone workload, including temporary inputs and contiguous copies. Model weights and other transformer operations are outside the capacity probe. The batch search has single-sequence resolution. The context search has 512-token resolution. Every reported failing neighbor raised an actual allocator OOM. [Capacity probe](measure_cache_capacity.py) · [Per-shape outcomes and allocator messages](results/standalone-capacity.json)

| Cache | Largest passing batch at 8,192 tokens | First failing batch | Largest passing context at batch 4 | Next tested context, OOM |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 4 | 5 | 8,704 | 9,216 |
| Software FP8 | 8 | 9 | 17,920 | 18,432 |
| Group-wise INT8 | 7 | 8 | 15,872 | 16,384 |

In a separate native **vLLM FP16** run, automatic cache sizing selected a batch-one request limit of **3,776 tokens** under the Mac's memory pressure at startup. The engine completed a 3,774-token prompt and two generated tokens with zero preemptions. Qwen's configured model limit is 32,768. Available memory can change the engine-selected ceiling between runs. [Native context probe](measure_vllm_context.py) · [Completed request](results/vllm-fp16-context.json)

Greedy generation exercised the growing cache in all 28 model layers on three identical prompts per format. All three answered “Paris” and calculated two cups of flour. FP16 and INT8 also produced the same umbrella reminder. FP8 repeated “to” in that sentence. The standalone FP16 path agreed with stock Qwen on all ten next-token choices checked. [Generation harness](generate_comparison.py) · [Prompts, generated token IDs and complete responses](results/generation-comparison.json)

**Résumé bullet.** Built and validated Triton kernels for group-wise INT8 KV-cache quantization and fused decode attention on Qwen2.5-1.5B, reducing encoded KV storage by 43.75% with a +0.00065 perplexity change on 3,072 held-out WikiText-2 tokens.

## Resident-cache comparison on November 25, 2026

Memory and speed below are for one standalone attention layer at batch 4 and context 8,192. Perplexity covers the full 28-layer model on identical held-out continuations. The FP8 implementation stores E4M3FN bytes and decodes them in software inside the Triton kernel. The installed vLLM Metal backend rejects native FP8 KV serving. [Three-format comparison](results/cache-comparison.json) · [vLLM FP8 startup log](results/fp8/serving/server.log)

| KV format | Resident KV / layer | GPU decode latency | Aggregate layer tokens/s | Held-out perplexity | Δ vs FP16 (95% paired interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 32 MiB | 1.083 ms | 3,529 | 13.98833 | baseline |
| Calibrated FP8 E4M3FN | 16 MiB + 8 B | 2.368 ms | 1,655 | 17.35760 | +3.36928 [+2.64381, +4.22936] |
| Group-wise INT8 | 18 MiB | 1.201 ms | 3,206 | 13.98898 | +0.00065 [−0.01839, +0.01986] |

![Standalone throughput across 12 workload shapes and the three-format accuracy comparison](results/cache-comparison.png)

**Decode measurements.** The sweep covers batch sizes 1, 4 and 8 at contexts 128, 512, 2,048 and 8,192. Each format sees the same seeded queries and source cache, a 32-token tile, four warps and a preallocated output. The harness checks each kernel against dense attention, warms it five times and measures 11 interleaved rounds. Latency is the median Metal GPU time for one decode. Throughput is batch size divided by median wall time per queued launch, with six launches per round. Timings cover attention over an already encoded, reused cache. The JSON also includes raw timings, means, sample standard deviations and exact payload and scale bytes. FP16 had the highest queued throughput at all 12 shapes. [Harness](profile_attention.py) · [Sweep measurements](results/decode-comparison.json)

**Memory.** For this model’s two KV heads of dimension 128, FP16 consumes 1,024 bytes per sequence token per layer. FP8 consumes 512 bytes plus two FP32 scales per layer. INT8 consumes 512 bytes of codes per token and two per-channel FP32 scale tensors per 32-token group, averaging 576 bytes per token for full groups. The table counts encoded resident cache tensors. Model weights, allocator overhead, transient workspace and the live FP16 group used during updates are outside this measurement.

**Accuracy.** The evaluation takes one 128-token window from each of 48 WikiText-2 raw test articles. It conditions on 64 tokens and scores the following 64, with no chat template or inserted special token. It aggregates natural-log next-token losses across all 3,072 targets before exponentiating. Every scored query calls its cache kernel at every model layer. Completed INT8 groups are frozen, and the unfinished group uses only visible tokens. FP8 uses independent static max-absolute-value / 448 scales for K and V in each layer, fitted on 24 different training articles. The 95% intervals resample the same 48 articles for each format over 10,000 paired draws. They describe sampling uncertainty for this evaluation protocol. [WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext) · [Sample selection](prepare_wikitext.py) · [Per-window losses, calibration scales and hashes](results/perplexity.json)

**Reference checks.** Stock Hugging Face Qwen with scaled dot-product attention scored 13.99133 on the same targets. Its mean absolute per-token loss difference from the FP16 Triton path was 0.00360 nats. The initial eager FP16 backend produced nonfinite calibration activations on the M3, so all three runs use the verified SDPA path for their shared causal prefill. Separately, packed FP8 conversion on the M3 matched PyTorch for all 256 decoded byte values and all finite FP16 inputs at two scales. [Perplexity evaluator](evaluate_perplexity.py) · [FP8 validation](results/fp8-validation.json)

On the first two test windows, independent dense CPU attention with PyTorch’s native FP8 conversion also reproduced the direction of the FP8 loss increase. The mean FP8-minus-FP16 difference was +0.1331 nats per token in the reference and +0.1451 in the fused kernels. Changing the suffix of each window left all 64 earlier INT8 target losses exactly unchanged. [Independent reference](validate_perplexity.py) · [Token-level validation](results/perplexity-validation.json)

### Reproduce the final comparison

After preparing the local checkpoint and Triton environments described below, run these commands from the repository root. The dataset preparation step verifies the pinned WikiText parquet hashes and writes the sampled token windows into `.models/wikitext/`. Figure generation uses NumPy and Matplotlib.

```bash
.venv/bin/python prepare_wikitext.py
export PYTHONPATH="$PWD/.venv/lib/python3.12/site-packages"
.venv/triton-check/bin/python validate_fp8.py --device mps
.venv/triton-check/bin/python profile_attention.py --device mps --metal-timestamps \
  --batches 1 4 8 --contexts 128 512 2048 8192 --blocks 32 --warps 4 \
  --layouts fp16 fp8 gather --warmup 5 --repeats 11 --launches 6 \
  --output results/decode-comparison.json
.venv/triton-check/bin/python evaluate_perplexity.py --device mps --model .models/qwen-fp16 \
  --tokens .models/wikitext/windows.json --prefix 64 --score 64 --batch-size 16 \
  --output results/perplexity.json
.venv/triton-check/bin/python validate_perplexity.py --output results/perplexity-validation.json
env -u PYTHONPATH python3 compare_caches.py
```

Reproduce the growing-cache checks after setting the same `PYTHONPATH`.

```bash
.venv/triton-check/bin/python validate_growing_cache.py --device mps --output results/growing-validation-repeat.json
.venv/triton-check/bin/python benchmark_growing.py --device mps --output results/growing-benchmark-repeat.json
.venv/triton-check/bin/python generate_comparison.py --device mps --output results/generation-comparison-repeat.json
.venv/triton-check/bin/python measure_cache_capacity.py --limit-mib 2048 --output results/standalone-capacity-repeat.json
env -u PYTHONPATH .venv/bin/python measure_vllm_context.py --output results/vllm-fp16-context-repeat.json
```

## vLLM FP16 serving baseline on November 19, 2026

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

On November 19, 2026, both `vllm bench throughput` and `vllm serve` exited during engine configuration with `--kv-cache-dtype fp8`. vLLM Metal 0.33.0 rejects FP8 for the paged KV cache. The attempted run kept Qwen's FP16 weights and the FP16 benchmark settings. Native vLLM FP8 throughput, maximum resident batch size, and maximum per-request context are **unmeasured**. The engine exited before allocating the cache or processing a request. The configured four sequences and 512 tokens are workload limits. [Throughput log](results/fp8/offline/throughput-1.log) · [Server log](results/fp8/serving/server.log) · [Metal dtype validation](https://github.com/vllm-project/vllm-metal/blob/v0.33.0/vllm_metal/platform.py#L690-L718)

On a supported native backend, supply the same FP16 weights with calibrated KV scales in a checkpoint recognized by that vLLM installation. The plain local Qwen checkpoint has no such scales. The separate training-scale JSON feeds the standalone FP8 implementation. The commands below assume the path to a calibrated native checkpoint is set in the environment.

```bash
python benchmark.py --model "${CALIBRATED_FP16_MODEL:?set the calibrated checkpoint path}" --output-dir results/fp8/offline-repeat --kv-cache-dtype fp8
bash run_serving.sh "$CALIBRATED_FP16_MODEL" results/fp8/serving-repeat fp8
```

These commands use the fixed workload. The serving runner also accepts `KV_CACHE_MEMORY_BYTES=auto` for engine-selected sizing, `MAX_MODEL_LEN` and `MAX_NUM_SEQS` for scheduler limits, and `INPUT_LEN`, `OUTPUT_LEN`, `NUM_PROMPTS` and `BENCH_CONCURRENCY` for the request workload. It records Prometheus snapshots before and after the benchmark so preemptions can be distinguished from successful resident execution. A hardware-matched native FP16/FP8 comparison and Nsight Compute stall counters remain pending on a supported NVIDIA device.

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

## Triton exercises and group-wise INT8 quantization

The three exercises ran in order on the M3. Each compares a small kernel with PyTorch on aligned and partial tiles. [Exercise code](tutorials.py) · [Measured errors](results/triton-tutorials.json)

| Exercise | How the work is divided | Boundary case checked |
| --- | --- | --- |
| [Vector add](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html) | Each program adds 128 elements. Its grid index selects the first element. | With 259 inputs, only three lanes of the last program may load or store. |
| [Fused softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) | Each program subtracts one row's maximum, exponentiates, sums, and normalizes in one kernel. | A 53-column row occupies a 64-lane tile. Padding with negative infinity gives those lanes zero probability. |
| [Matrix multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) | Each program owns a 16 × 16 output tile. Each `tl.dot` multiplies two FP16 tiles and adds the product to an FP32 accumulator. | For (19 × 35) times (35 × 23), zero-padded loads handle the inner tail and masked stores handle both output edges. |

`qk, qv, sk, sv = quantize_kv(k, v, group_size=32)` accepts finite FP16 tensors in **[batch, KV head, token, channel]** order. K and V have independent scales. For each batch, head and channel, consecutive tokens share an FP32 scale equal to their maximum absolute value divided by 127. A group of zeros uses scale 1. The kernel rounds to nearest, ties to even, and stores signed INT8 codes. To reconstruct token `t` of K, multiply its code by `sk[b, h, t // group_size, d]`. V uses `sv` identically. A partially filled group uses only its valid tokens. [Kernel](quantize_kv.py)

On nine synthetic cases, all 74,338 codes and 3,178 scales matched the independent PyTorch reference exactly on the M3. Reconstruction error peaked at 0.500002 times the local scale, including FP32 rounding. The saved 4 × 4 example includes the inputs, signed codes and scales for both K and V. Other cases exercise group sizes 16, 32 and 64, FP16 subnormals, isolated outliers, and non-contiguous inputs. [Reference and checks](validate_quantization.py) · [Validation results](results/quantization.json)

Run from the project directory after the local Triton setup above:

```bash
export PYTHONPATH="$PWD/.venv/lib/python3.12/site-packages"
.venv/triton-check/bin/python tutorials.py all --device mps
.venv/triton-check/bin/python validate_quantization.py --device mps
```

## Fused INT8 decode attention

`fused_attention` computes attention for one query token per sequence, using the same group-wise INT8 cache produced by `quantize_kv`. The query is FP16 with shape `[batch, query heads, head dimension]`. Each sequence supplies its visible context in a contiguous cache, and adjacent query heads share a KV head. One Triton program streams the cache for one query head. It keeps the softmax maximum, denominator and weighted value sum in FP32, and writes one FP16 output vector. Decoded K/V and attention weights stay off the global-memory write path. [Kernel](fused_attention.py)

```python
from fused_attention import fused_attention
from quantize_kv import quantize_kv

cache = quantize_kv(k, v, group_size=32)
output = fused_attention(q, *cache, group_size=32)
```

### Correctness

All 22 configurations across seven synthetic cases passed with both four and eight warps on the M3 and in the Triton CPU interpreter. The validator checks an example by hand, partial token groups and head dimensions, grouped-query head mapping, zero and uniform attention, and large logits whose maximum changes across tiles. Debug mode returns scaled attention logits and the kernel's log-sum-exp. The validator reconstructs probabilities with `exp(logits - logsumexp)`, checks that each row sums to one, and independently checks the output of the production kernel. [Validator](validate_attention.py) · [Four-warp errors and tolerances](results/attention-validation.json) · [Eight-warp errors and tolerances](results/attention-validation-w8.json)

The Qwen-shaped fixture used 12 query heads, 2 KV heads, 193 tokens and a head dimension of 128. The table gives maximum absolute errors across layouts, tile sizes and both warp counts.

| Inputs to the dense CPU FP64 reference | Attention logits | Attention weights | Attention output |
| --- | ---: | ---: | ---: |
| Original FP16 cache | 0.020083 | 0.0011022 | 0.003603 |
| Explicitly dequantized INT8 cache | 4.17e-7 | 4.15e-8 | 0.000121 |

The second row isolates the numerical error of the fused computation. The weight tolerance against this reference is `3e-5`. For the original FP16 cache, the validator also allows for the perturbation introduced by quantization, using bounds computed from each fixture's actual K/V errors before running attention. The extreme-logit fixture produced the largest weight difference from FP16 at 0.01965. These checks measure single-layer decode attention on synthetic inputs.

### Profiling the decode kernel

The M3 benchmark uses a fixed, prequantized cache per shape and a preallocated output. The FP16 control uses the same work distribution and online softmax. Each specialization is checked against dense PyTorch attention, warmed three times, then timed in seven shuffled rounds. The primary metric below is the median Metal GPU command-buffer interval for one decode. The reports also include all individual samples, single-call wall time and wall time per call with four launches queued. [Benchmark](profile_attention.py) · [Initial block and scale-access sweep](results/attention-profile.json)

The initial sweep compared token tiles of 16, 32 and 64. At batch 4 and context 8,192, increasing the tile from 32 to 64 raised the INT8 per-token scale gather time from 1.203 ms to 13.022 ms. The FP16 control also slowed from 1.095 ms to 9.617 ms. Both paths read complete tiles at this shape. A third path loads one pair of scale vectors per group-aligned tile and broadcasts them across tokens. This path masks surplus lanes when the tile is larger than the quantization group.

A second sweep tested moving each group’s K scale into the query and applying its V scale after the tile’s weighted reduction (`factored`). At batch 4 and context 8,192, this reduced the 16-token broadcast path from 1.259 to 1.201 ms. Gathering scales on a 32-token tile took 1.198 ms. At that tile size, INT8 took 10.6% longer than FP16 despite reducing one layer’s KV storage from 32 MiB to 18 MiB, including scales. These times measure a standalone decode over a reused cache. The storage figures count tensor bytes, and a DRAM traffic measurement requires hardware counters. [Scale placement sweep](results/attention-tuning.json)

| Batch | Context tokens | FP16, 32-token tile | INT8 gather, 32-token tile | INT8 factored, 16-token tile |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2,048 | 148 µs | 160 µs | 169 µs |
| 1 | 8,192 | 564 µs | 628 µs | 677 µs |
| 4 | 2,048 | 276 µs | 296 µs | 299 µs |
| 4 | 8,192 | 1,083 µs | 1,198 µs | 1,201 µs |

For the FP16 and gather paths at four warps, the generated Metal shader's threadgroup scratch allocation doubled from 16 KiB at tile size 32 to 32 KiB at tile size 64. The 64-token tile also introduced a shared-memory exchange for the token mask. Increasing to eight warps reduced the 64-token gather time from 13.022 ms to 3.634 ms at batch 4 and context 8,192. The four-warp, 32-token gather still finished fastest among the tested INT8 configurations at that shape. The decode API uses those settings by default. Scratch allocation and timings show sensitivity to tile and workgroup size, while the cost of individual instructions remains unmeasured. [Eight-warp sweep](results/attention-tuning-w8.json)

Reproduce the measurements on the M3 with the local Triton environment above.

```bash
export PYTHONPATH="$PWD/.venv/lib/python3.12/site-packages"
.venv/triton-check/bin/python validate_attention.py --device mps
.venv/triton-check/bin/python profile_attention.py --device mps --metal-timestamps \
  --batches 1 4 --contexts 256 2048 8192 --output results/attention-profile-repeat.json
.venv/triton-check/bin/python profile_attention.py --device mps --metal-timestamps \
  --batches 1 4 --contexts 256 2048 8192 --blocks 16 32 --layouts fp16 gather group factored \
  --output results/attention-tuning-repeat.json
.venv/triton-check/bin/python validate_attention.py --device mps --warps 8
.venv/triton-check/bin/python profile_attention.py --device mps --metal-timestamps \
  --batches 4 --contexts 8192 --blocks 16 32 64 --layouts fp16 gather group factored \
  --warps 8 --output results/attention-tuning-w8-repeat.json
```

### Nsight Compute on an NVIDIA GPU

The available Apple M3 exposed only a timestamp counter through Metal's counter-set API. Hardware-level attribution to DRAM bandwidth, compute throughput or stalls remains open. The four layouts also compiled offline to SM80 PTX for a 2,048-token cache with a 32-token tile and four warps. CUDA execution and hardware counter collection require an NVIDIA GPU. The capture command below runs one warmed decode in an NVTX range for each layout. Cache creation, JIT compilation and correctness checks finish before the range begins. [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)

```bash
python validate_attention.py --device cuda
for layout in fp16 gather group factored; do
  ncu --nvtx --nvtx-include 'kvqt_decode/' --launch-count 1 --set full --cache-control none \
    -o "results/attention-${layout}" python profile_attention.py --device cuda --ncu \
    --batches 4 --contexts 8192 --blocks 32 --layouts "$layout"
done
```

Compare achieved DRAM throughput and bytes read in **Memory Workload Analysis** with compute utilization in **GPU Speed of Light Throughput**. If both are low, examine eligible warps and skipped issue slots in **Scheduler Statistics**, then use **Warp State Statistics** to identify stalls. At batch 4 this implementation launches just 48 programs, so limited parallelism is also a plausible explanation to test. [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

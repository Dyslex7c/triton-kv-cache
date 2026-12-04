#!/usr/bin/env bash
# Run from a Python environment with vLLM installed.
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash run_serving.sh LOCAL_FP16_MODEL NEW_RESULTS_DIR [auto|fp8]" >&2
  exit 2
fi
cache_dtype=${3:-auto}
case "$cache_dtype" in
  auto|fp8) ;;
  *) echo "Expected KV cache dtype auto or fp8" >&2; exit 2 ;;
esac
model=$(cd "$1" && pwd)
mkdir -p "$(dirname "$2")"
mkdir "$2"  # Keep prior bench JSON and logs intact.
out=$(cd "$2" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
report_phase() {
  if [[ -n ${KVQT_EVENT_FILE:-} ]]; then
    python "$here/run_events.py" "$1"
  fi
}
name=Qwen/Qwen2.5-1.5B-Instruct
port=${PORT:-8765}
input_len=${INPUT_LEN:-128}
output_len=${OUTPUT_LEN:-32}
max_model_len=${MAX_MODEL_LEN:-512}
max_seqs=${MAX_NUM_SEQS:-4}
max_batched=${MAX_NUM_BATCHED_TOKENS:-512}
concurrency=${BENCH_CONCURRENCY:-$max_seqs}
prompts=${NUM_PROMPTS:-8}
cache_bytes=${KV_CACHE_MEMORY_BYTES:-100663296}  # "auto" lets vLLM size its pool.
for n in "$input_len" "$output_len" "$max_model_len" "$max_seqs" "$max_batched" "$concurrency" "$prompts"; do
  [[ $n =~ ^[1-9][0-9]*$ ]] || { echo "Expected positive integer workload settings" >&2; exit 2; }
done
if (( input_len + output_len > max_model_len || concurrency > max_seqs || max_batched < max_seqs )); then
  echo "Requested workload exceeds the engine's context, sequence or scheduling-token limit" >&2
  exit 2
fi
url="http://127.0.0.1:$port"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
if curl -s --max-time 1 "$url/" >/dev/null; then
  echo "Port $port already has a server. Set PORT to an unused local port." >&2
  exit 1
fi

server=(vllm serve "$model" --served-model-name "$name" --host 127.0.0.1
  --port "$port" --dtype half --kv-cache-dtype "$cache_dtype" --no-enable-prefix-caching
  --max-model-len "$max_model_len" --max-num-seqs "$max_seqs" --max-num-batched-tokens "$max_batched"
  --seed 42)
if [[ $cache_bytes != auto ]]; then
  [[ $cache_bytes =~ ^[1-9][0-9]*$ ]] || { echo "KV_CACHE_MEMORY_BYTES requires bytes or auto" >&2; exit 2; }
  server+=(--kv-cache-memory-bytes "$cache_bytes")
fi
if [[ -n ${GPU_MEMORY_UTILIZATION:-} ]]; then
  [[ $cache_bytes == auto ]] || { echo "Use KV_CACHE_MEMORY_BYTES=auto with GPU_MEMORY_UTILIZATION" >&2; exit 2; }
  server+=(--gpu-memory-utilization "$GPU_MEMORY_UTILIZATION")
fi
printf '%q ' "${server[@]}" > "$out/server-command.txt"
printf '\n' >> "$out/server-command.txt"
report_phase "Starting native vLLM server"
"${server[@]}" > "$out/server.log" 2>&1 &
pid=$!
stop_server() {
  kill -TERM "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
ready=0
for ((i=0; i<240; i++)); do
  if ! kill -0 "$pid" 2>/dev/null; then
    tail -40 "$out/server.log" >&2
    exit 1
  fi
  if curl -fsS --max-time 1 "$url/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 1
done
if [[ $ready -ne 1 ]]; then
  tail -40 "$out/server.log" >&2
  exit 1
fi
report_phase "Checking chat completion"
python "$here/smoke.py" serve --model "$name" --base-url "$url" --output "$out/chat.json"
vllm bench serve --help > "$out/bench-serve-help.txt"
curl -fsS "$url/metrics" > "$out/metrics-before.prom"
for i in 1 2 3; do
  report_phase "Timing serving trial $i of 3"
  bench=(vllm bench serve --backend openai --base-url "$url" --model "$name"
    --tokenizer "$model" --dataset-name random --seed 42 --random-input-len "$input_len"
    --random-output-len "$output_len" --ignore-eos --num-warmups 4 --num-prompts "$prompts"
    --max-concurrency "$concurrency" --temperature 0 --percentile-metrics ttft,tpot,e2el
    --save-result --save-detailed --result-dir "$out" --result-filename "online-$i.json")
  printf '%q ' "${bench[@]}" > "$out/command-$i.txt"
  "${bench[@]}" 2>&1 | tee "$out/online-$i.log"
done
curl -fsS "$url/metrics" > "$out/metrics-after.prom"
python - "$out" "$prompts" "$output_len" <<'PY'
import json
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1])
prompts, output_len = map(int, sys.argv[2:])
runs = [json.loads((out / f"online-{i}.json").read_text()) for i in range(1, 4)]
for run in runs:
    if run["failed"] or run["completed"] != prompts or run["total_output_tokens"] != prompts * output_len:
        raise SystemExit("Incomplete serving benchmark. Inspect the raw results.")
summary = {}
for metric in ("output_throughput", "total_token_throughput", "mean_ttft_ms",
               "mean_tpot_ms", "mean_e2el_ms"):
    values = [run[metric] for run in runs]
    summary[metric] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY

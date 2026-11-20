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
name=Qwen/Qwen2.5-1.5B-Instruct
port=${PORT:-8765}
url="http://127.0.0.1:$port"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
if curl -s --max-time 1 "$url/" >/dev/null; then
  echo "Port $port already has a server. Set PORT to an unused local port." >&2
  exit 1
fi

server=(vllm serve "$model" --served-model-name "$name" --host 127.0.0.1
  --port "$port" --dtype half --kv-cache-dtype "$cache_dtype" --no-enable-prefix-caching
  --max-model-len 512 --max-num-seqs 4 --max-num-batched-tokens 512
  --kv-cache-memory-bytes 100663296 --seed 42)
printf '%q ' "${server[@]}" > "$out/server-command.txt"
printf '\n' >> "$out/server-command.txt"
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
python "$here/smoke.py" serve --model "$name" --base-url "$url" --output "$out/chat.json"
vllm bench serve --help > "$out/bench-serve-help.txt"
for i in 1 2 3; do
  bench=(vllm bench serve --backend openai --base-url "$url" --model "$name"
    --tokenizer "$model" --dataset-name random --seed 42 --random-input-len 128
    --random-output-len 32 --ignore-eos --num-warmups 4 --num-prompts 8
    --max-concurrency 4 --temperature 0 --percentile-metrics ttft,tpot,e2el
    --save-result --save-detailed --result-dir "$out" --result-filename "online-$i.json")
  printf '%q ' "${bench[@]}" > "$out/command-$i.txt"
  "${bench[@]}" 2>&1 | tee "$out/online-$i.log"
done
python - "$out" <<'PY'
import json
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1])
runs = [json.loads((out / f"online-{i}.json").read_text()) for i in range(1, 4)]
for run in runs:
    if run["failed"] or run["completed"] != 8 or run["total_output_tokens"] != 256:
        raise SystemExit("Incomplete serving benchmark. Inspect the raw results.")
summary = {}
for metric in ("output_throughput", "total_token_throughput", "mean_ttft_ms",
               "mean_tpot_ms", "mean_e2el_ms"):
    values = [run[metric] for run in runs]
    summary[metric] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY

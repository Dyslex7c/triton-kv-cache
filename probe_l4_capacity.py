"""Probe one native vLLM resident batch at a fixed total request length."""
from run_events import emit

import argparse
import json
import random

from vllm import LLM, SamplingParams

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dtype", choices=["auto", "fp8"])
parser.add_argument("context", type=int)
args = parser.parse_args()
model = ".models/qwen-fp16"
limit = json.load(open(model + "/config.json"))["max_position_embeddings"]
if args.context > limit:
    parser.error(f"Checkpoint context limit is {limit}")
emit("phase", "Allocating native KV cache", context=args.context, dtype=args.dtype)
llm = LLM(model=model, dtype="half", kv_cache_dtype=args.dtype,
          max_model_len=args.context, max_num_seqs=256, max_num_batched_tokens=2048,
          gpu_memory_utilization=0.9, enable_prefix_caching=False,
          disable_log_stats=False, seed=42)
cache = llm.llm_engine.vllm_config.cache_config
block = cache.block_size
pages = (args.context - 1 + block - 1) // block
batch = min(256, (cache.num_gpu_blocks - 1) // pages)
if batch < 1:
    raise RuntimeError("Insufficient resident pages for one sequence")
rng = random.Random(42)
requests = [{"prompt_token_ids": rng.choices(range(1000, 20000), k=args.context-2)}
            for _ in range(batch)]
emit("phase", "Exercising resident capacity", batch=batch, context=args.context)
result = llm.generate(requests, SamplingParams(temperature=0, max_tokens=2, ignore_eos=True))
if len(result) != batch or any(len(r.outputs[0].token_ids) != 2 for r in result):
    raise RuntimeError("Incomplete workload")
counts = [m.value for m in llm.get_metrics() if m.name == "vllm:num_preemptions"]
if not counts or sum(counts):
    raise RuntimeError(f"Preemption check failed: {counts}")
print(json.dumps(dict(dtype=args.dtype, context=args.context, completed_batch=batch,
                      scheduler_limit=256, pool_blocks=cache.num_gpu_blocks, block_size=block,
                      pages_per_sequence=pages, preemptions=sum(counts))))

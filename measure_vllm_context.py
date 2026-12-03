"""Exercise a native vLLM request at the single-sequence context ceiling it selects."""

import argparse
import json
import os
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path


def main():
    from vllm import LLM, SamplingParams, __version__
    from vllm.platforms import current_platform

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(".models/qwen-fp16"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model_config = json.loads((args.model / "config.json").read_text())
    # -1 lets the engine reduce the model limit to fit its available KV pool.
    # Chunking bounds the prefill workspace independently of the request length.
    llm = LLM(model=str(args.model.resolve()), dtype="half", kv_cache_dtype="auto",
              max_model_len=-1, max_num_seqs=1, max_num_batched_tokens=512,
              enable_prefix_caching=False, disable_log_stats=False, seed=42)
    config = llm.llm_engine.vllm_config
    cache = config.cache_config
    engine_limit = config.model_config.max_model_len
    # For this model vLLM uses one full-attention block group and reserves one null page.
    if model_config["model_type"] != "qwen2" or model_config.get("use_sliding_window"):
        raise ValueError("This probe requires Qwen2 full attention")
    usable_kv = (cache.num_gpu_blocks - 1) * cache.block_size
    # The last sampled token is returned, but never fed back into attention.
    total_tokens = min(engine_limit, usable_kv + 1)
    if total_tokens < 3:
        raise RuntimeError("Insufficient native KV capacity for a decode step")
    rng = random.Random(42)
    # Plain vocabulary IDs; avoid model special tokens or tokenizer truncation.
    prompt_ids = rng.choices(range(1000, 20000), k=total_tokens - 2)
    start = time.perf_counter()
    response, = llm.generate([{"prompt_token_ids": prompt_ids}],
                             SamplingParams(temperature=0, max_tokens=2, ignore_eos=True),
                             use_tqdm=False)
    elapsed = time.perf_counter() - start
    output, = response.outputs
    if (list(response.prompt_token_ids) != prompt_ids or len(output.token_ids) != 2
            or not response.finished or output.finish_reason != "length"):
        raise RuntimeError("Native request did not complete at its intended length")
    preemptions = [m.value for m in llm.get_metrics() if m.name == "vllm:num_preemptions"]
    if not preemptions or sum(preemptions) != 0:
        raise RuntimeError(f"Could not verify a preemption-free request: {preemptions}")
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "vllm": __version__, "platform": platform.platform(), "device": current_platform.get_device_name(),
        "weights_dtype": "float16", "kv_cache_dtype": "auto (float16)",
        "batch": 1, "model_limit": model_config["max_position_embeddings"],
        "max_model_len_setting": -1, "engine_context_limit": engine_limit,
        "kv_cache_memory_bytes_override": cache.kv_cache_memory_bytes,
        "memory_utilization_setting": cache.gpu_memory_utilization,
        "engine_reported_pool_tokens": cache.kv_cache_size_tokens,
        "num_blocks_including_null": cache.num_gpu_blocks, "block_tokens": cache.block_size,
        "usable_pool_tokens": usable_kv, "seed": 42, "prompt_tokens": len(prompt_ids),
        "output_token_ids": list(output.token_ids), "completed_request_tokens": total_tokens,
        "last_decode_visible_kv_tokens": total_tokens - 1, "preemptions": sum(preemptions),
        "finish_reason": output.finish_reason, "wall_seconds_including_prefill": elapsed,
        "boundary": "engine/model context ceiling" if total_tokens == engine_limit else "usable KV pool ceiling",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    main()

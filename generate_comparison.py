"""Greedy Qwen chat generation with per-layer growing FP16, FP8 and INT8 caches."""

from run_events import emit

import argparse
import json
import math
import time
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
import triton
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from evaluate_perplexity import file_digest
from growing_cache import GrowingKVCache


PROMPTS = (
    "What is the capital of France? Answer in one word.",
    "A recipe uses 3 cups of flour for 12 muffins. How many cups are needed for 8 muffins? Answer in one short sentence.",
    "Write a friendly one-sentence reminder to bring an umbrella tomorrow.",
)


class LiveStreamer(TextStreamer):
    def on_finalized_text(self, text, stream_end=False):
        super().on_finalized_text(text, stream_end)
        if text:
            emit("text", "Generated text", text=text)


class IncrementalAttention:
    """Append the newly projected K/V, then attend to precisely the visible prefix."""

    def __init__(self, caches, position):
        self.caches = caches
        self.position = position
        self.layers = []

    def __call__(self, module, query, key, value, attention_mask, **kwargs):
        cache = self.caches[module.layer_idx]
        if (cache.length != self.position or module.layer_idx != len(self.layers)
                or query.shape[2] != 1 or key.shape[2] != 1 or value.shape[2] != 1
                or module.sliding_window is not None):
            raise RuntimeError(f"Unexpected decode position, shape or layer at {module.layer_idx}")
        cache.append(key, value)
        if cache.length != self.position + 1:
            raise RuntimeError("Appending one token must advance the cache length by one")
        out = cache.decode(query[:, :, 0, :])
        self.layers.append(module.layer_idx)
        return out.unsqueeze(1), None


def top_token(logits):
    row = logits[0, -1].float().cpu()
    if not torch.isfinite(row).all():
        raise FloatingPointError("Nonfinite generation logits")
    probabilities = row.log_softmax(dim=0)
    top = torch.topk(probabilities, 2)
    # Use argmax to retain PyTorch's first-index rule for exact ties.
    token = int(row.argmax())
    return token, float(probabilities[token]), float(top.values[0] - top.values[1]), probabilities


def prefill_caches(model, prompt_ids, mode, scales):
    # The temporary stock cache falls out of scope here before single-token decoding.
    prefill = model.model(prompt_ids[:, :-1], use_cache=True).past_key_values
    caches = []
    for layer, kv in enumerate(prefill.layers):
        cache = GrowingKVCache(mode, group_size=32, scales=scales[layer] if mode == "fp8" else None)
        cache.prefill(kv.keys, kv.values)
        if cache.length != prompt_ids.shape[1] - 1:
            raise RuntimeError("Prefill cache length differs from the supplied prefix")
        caches.append(cache)
    return caches


def generate(model, tokenizer, prompt_ids, mode, scales, max_tokens, stop_ids, stream=False, timed=False):
    device = prompt_ids.device
    emit("phase", "Prefilling layer caches", mode=mode, prompt_tokens=prompt_ids.shape[1])
    caches = prefill_caches(model, prompt_ids, mode, scales)
    next_input = prompt_ids[:, -1:]
    hook = IncrementalAttention(caches, position=prompt_ids.shape[1] - 1)
    name = "kvqt_incremental_generation"
    ALL_ATTENTION_FUNCTIONS[name] = hook
    previous = model.config._attn_implementation
    token_ids, first_steps = [], []
    streamer = LiveStreamer(tokenizer, skip_special_tokens=True) if stream else None
    emit("phase", "Decoding tokens", mode=mode, max_tokens=max_tokens)
    decode_start = None
    decode_end = None
    try:
        model.config._attn_implementation = name
        for step in range(max_tokens):
            hook.layers.clear()
            position_ids = torch.tensor([[hook.position]], dtype=torch.long, device=device)
            result = model(next_input, position_ids=position_ids, attention_mask={"full_attention": None},
                           use_cache=False, logits_to_keep=1)
            if hook.layers != list(range(len(caches))):
                raise RuntimeError("Every model layer must advance once per emitted token")
            token, logprob, margin, _ = top_token(result.logits)
            if streamer is not None or timed:
                now = time.perf_counter()  # top_token has synchronized the logits to CPU.
                if decode_start is None:
                    decode_start = now
                interval_ms = (now - decode_end) * 1000 if step else None
                decode_end = now
                emit("token", "Token selected", index=step + 1, token_id=token,
                     visible=hook.position + 1, layers=len(hook.layers), interval_ms=interval_ms)
                if streamer is not None:
                    streamer.put(torch.tensor([token]))
            if step < 4 and mode == "fp16":
                first_steps.append({"token_id": token, "logprob": logprob, "top_two_margin": margin})
            token_ids.append(token)
            hook.position += 1
            if token in stop_ids:
                break
            next_input = torch.tensor([[token]], dtype=torch.long, device=device)
    finally:
        model.config._attn_implementation = previous
        del ALL_ATTENTION_FUNCTIONS[name]
    if streamer is not None:
        streamer.end()
        if len(token_ids) > 1:
            elapsed = decode_end - decode_start
            print(f"{(len(token_ids)-1)/elapsed:.2f} decode tokens/s  |  "
                  f"{len(token_ids)-1} token intervals in {elapsed:.2f} s", flush=True)
        else:
            print("One token emitted; no inter-token interval to measure.")
    return {
        "text": tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
        "generated_token_ids": token_ids,
        "decode_seconds": decode_end - decode_start if decode_start is not None else None,
        "stop_reason": "eos" if token_ids[-1] in stop_ids else "max_new_tokens",
        "final_visible_cache_tokens_per_layer": hook.position,
        "verified_layer_appends": len(caches) * len(token_ids),
    }, first_steps


def stock_parity(model, prompt_ids, standalone):
    # Recompute each identical input history with HF SDPA and no shared cache or hook.
    history = prompt_ids
    checks = []
    for generated in standalone:
        result = model(history, use_cache=False, logits_to_keep=1)
        token, best_logprob, margin, distribution = top_token(result.logits)
        selected = generated["token_id"]
        score = float(distribution[selected])
        checks.append({
            "input_tokens": history.shape[1], "stock_token_id": token,
            "standalone_token_id": selected, "same_top1": selected == token,
            "stock_top_two_margin": margin, "standalone_top_two_margin": generated["top_two_margin"],
            "stock_logprob_of_standalone_token": score, "standalone_logprob": generated["logprob"],
            "selected_logprob_abs_delta": abs(score - generated["logprob"]),
            "stock_best_minus_selected_logprob": best_logprob - score,
        })
        history = torch.cat((history, history.new_tensor([[selected]])), dim=1)
    return checks


def first_difference(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return None if len(left) == len(right) else min(len(left), len(right))


@torch.inference_mode()
def run(args):
    emit("phase", "Verifying checkpoint and calibration")
    reference = json.loads(args.calibration.read_text())
    model_sha = file_digest(args.model / "model.safetensors")
    tokenizer_sha = file_digest(args.model / "tokenizer.json")
    if model_sha != reference["weights_sha256"] or tokenizer_sha != reference["tokenizer_sha256"]:
        raise ValueError("The model or tokenizer differs from the calibration run")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    emit("phase", "Loading model weights", device=args.device)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa",
    ).eval().to(args.device)
    n_layers = len(model.model.layers)
    if model.config.model_type != "qwen2" or model.config.use_sliding_window or n_layers != 28:
        raise ValueError("Expected full-attention 28-layer Qwen2")
    layer_scales = reference["calibration"]["layer_kv_scales_fp32"]
    if len(layer_scales) != n_layers or any(len(pair) != 2 or any(
            not math.isfinite(x) or x <= 0 for x in pair) for pair in layer_scales):
        raise ValueError("Invalid calibrated K/V scales")
    scales = [tuple(torch.tensor(x, dtype=torch.float32, device=args.device) for x in pair)
              for pair in layer_scales]
    eos = model.generation_config.eos_token_id
    stop_ids = [eos] if isinstance(eos, int) else list(eos)
    if args.demo:
        prompt = args.prompt
        mode = getattr(args, "cache_format", "int8")
        label = {"fp16": "FP16", "fp8": "software FP8", "int8": "group-wise INT8"}[mode]
        print(f"Qwen2.5-1.5B-Instruct  |  {args.device.upper()}  |  {label} KV  |  batch 1")
        print(f"Prompt: {prompt}\n", flush=True)
        template = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                 tokenize=False, add_generation_prompt=True)
        ids = tokenizer(template, add_special_tokens=False, return_tensors="pt").input_ids.to(args.device)
        available = model.config.max_position_embeddings - ids.shape[1]
        if available < 1:
            raise ValueError("The prompt fills the model context.")
        limit = available if args.until_eos else min(args.max_new_tokens, available)
        if args.repeat_output:
            import statistics
            modes = ("fp16", "fp8", "int8")
            samples = {m: [] for m in modes}
            for trial in range(args.repeats + 1):
                for i in range(len(modes)):
                    fmt = modes[(trial+i) % len(modes)]
                    emit("phase", "Generation trial", mode=fmt, trial=trial)
                    result, _ = generate(model, tokenizer, ids, fmt, scales, limit, stop_ids, stream=True)
                    intervals = len(result["generated_token_ids"])-1
                    seconds = result["decode_seconds"]
                    if intervals < 1 or seconds <= 0:
                        raise ValueError("Prompt produced no measurable decode interval")
                    if trial:
                        samples[fmt].append(dict(intervals=intervals, seconds=seconds,
                                                 tokens_s=intervals/seconds, ms_token=1000*seconds/intervals))
            report = {fmt: {metric: dict(mean=statistics.mean(x[metric] for x in rows),
                                         sd=statistics.stdev(x[metric] for x in rows))
                            for metric in ("tokens_s","ms_token")} for fmt, rows in samples.items()}
            args.repeat_output.write_text(json.dumps(dict(samples=samples, summary=report, device=args.device,
                prompt=prompt, token_limit=limit, warmups=1), indent=2))
            return
        result, _ = generate(model, tokenizer, ids, mode, scales, limit, stop_ids, stream=True)
        reason = ("Response complete" if result["stop_reason"] == "eos" else
                  "Context limit reached" if limit == available else "Token limit reached")
        emit("phase", reason)
        print(reason, flush=True)
        return
    cases = []
    for prompt in PROMPTS:
        print(prompt, flush=True)
        template = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                  tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(template, add_special_tokens=False, return_tensors="pt").input_ids.to(args.device)
        entry = {"prompt": prompt, "rendered_chat_prompt": template, "prompt_token_ids": prompt_ids[0].tolist(),
                 "runs": {}}
        for mode in ("fp16", "fp8", "int8"):
            generation, steps = generate(model, tokenizer, prompt_ids, mode, scales,
                                         args.max_new_tokens, stop_ids)
            entry["runs"][mode] = generation
            print(f"  {mode}: {generation['text']!r}", flush=True)
            if mode == "fp16":
                entry["stock_fp16_parity"] = stock_parity(model, prompt_ids, steps)
            else:
                generation["first_different_token_index_vs_fp16"] = first_difference(
                    entry["runs"]["fp16"]["generated_token_ids"], generation["generated_token_ids"])
        cases.append(entry)
    checks = [step for case in cases for step in case["stock_fp16_parity"]]
    # Small score differences can change top-1 when the stock choices are close.
    limits = {"selected_logprob_abs_delta": 0.12, "stock_best_minus_selected_logprob": 0.10}
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "device": args.device,
        "platform": platform.platform(), "torch": str(torch.__version__),
        "transformers": transformers.__version__, "triton": triton.__version__,
        "model": "Qwen/Qwen2.5-1.5B-Instruct", "weights_sha256": model_sha,
        "tokenizer_sha256": tokenizer_sha, "generation_config_sha256": file_digest(args.model / "generation_config.json"),
        "calibration_report": args.calibration.name, "calibration_report_sha256": file_digest(args.calibration),
        "calibration_train_tokens_sha256": reference["calibration_ids_sha256"],
        "settings": {"layers": n_layers, "selection": "greedy argmax", "max_new_tokens": args.max_new_tokens,
                     "eos_ids": stop_ids, "int8_group_size": 32,
                     "prefill": "same stock FP16 causal SDPA per format; discard FP16 prefill buffers before decode",
                     "decode": "per-layer growing KV cache starting at the last prompt token"},
        "stock_parity": {
            "checked_steps": len(checks), "top1_matches": sum(step["same_top1"] for step in checks),
            "limits_nats": limits, "passed": all(step[k] <= limit for step in checks for k, limit in limits.items()),
        },
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(".models/qwen-fp16"))
    parser.add_argument("--calibration", type=Path, default=Path("results/perplexity.json"))
    parser.add_argument("--output", type=Path, default=Path("results/generation-comparison.json"))
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--repeat-output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--until-eos", action="store_true", help="Generate a demo response up to EOS or the model context limit")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--demo", action="store_true", help="Stream a single completion with its decode rate")
    parser.add_argument("--cache-format", choices=("fp16", "fp8", "int8"), default="int8",
                        help="KV format for a single demo completion")
    parser.add_argument("--prompt", default="Explain how a language model uses its KV cache in two sentences.")
    args = parser.parse_args()
    if args.repeat_output and (not args.demo or args.repeats < 2):
        parser.error("Repeated generation requires --demo and at least two measured runs")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    report = run(args)
    if args.demo:
        raise SystemExit(0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["stock_parity"]["passed"]:
        raise SystemExit(f"Stock FP16 incremental parity exceeded tolerance: {report['stock_parity']}")

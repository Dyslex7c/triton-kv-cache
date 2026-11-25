"""Check token losses from the production KV kernels against dense, causal CPU attention."""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from evaluate_perplexity import file_digest, read_windows, score_batch, token_digest


def int8_roundtrip(visible, group_size):
    """Recompute token-group scales from an already truncated CPU FP32 prefix."""
    decoded = []
    for group in visible.split(group_size, dim=2):
        absmax = group.abs().amax(dim=2, keepdim=True)
        scale = torch.where(absmax == 0, 1.0, absmax / 127.0)
        codes = (group / scale).round().clamp(-127, 127).to(torch.int8)
        decoded.append(codes.float() * scale)
    return torch.cat(decoded, dim=2)


class DenseReference:
    def __init__(self, mode, prefix, group_size, scales):
        self.mode, self.prefix, self.group_size = mode, prefix, group_size
        self.scales = scales
        self.layers = []

    def __call__(self, module, query, key, value, attention_mask, **kwargs):
        self.layers.append(module.layer_idx)
        first_query = self.prefix - 1
        outputs = []
        if first_query:
            prefix, _ = sdpa_attention_forward(
                module, query[:, :, :first_query], key[:, :, :first_query], value[:, :, :first_query],
                attention_mask=None, scaling=module.scaling, is_causal=True,
            )
            outputs.append(prefix)

        q, k, v = (tensor.cpu().float() for tensor in (query, key, value))
        if self.mode == "fp8":
            sk, sv = self.scales[module.layer_idx]
            k = (k / sk).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sk
            v = (v / sv).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sv
        group_heads = q.shape[1] // k.shape[1]
        decoded = []
        for pos in range(first_query, q.shape[2]):
            keys, values = k[:, :, :pos + 1], v[:, :, :pos + 1]
            if self.mode == "int8":
                keys = int8_roundtrip(keys, self.group_size)
                values = int8_roundtrip(values, self.group_size)
            keys = keys.repeat_interleave(group_heads, dim=1)
            values = values.repeat_interleave(group_heads, dim=1)
            logits = (q[:, :, pos:pos + 1] @ keys.transpose(-1, -2)) * module.scaling
            decoded.append((logits.softmax(dim=-1) @ values).squeeze(2))
        outputs.append(torch.stack(decoded, dim=1).to(query))
        return torch.cat(outputs, dim=1), None


def dense_losses(model, ids, backend, prefix):
    name = "kvqt_independent_dense"
    previous = model.config._attn_implementation
    ALL_ATTENTION_FUNCTIONS[name] = backend
    try:
        model.config._attn_implementation = name
        hidden = model.model(ids[:, :-1], attention_mask={"full_attention": None},
                             use_cache=False).last_hidden_state
    finally:
        model.config._attn_implementation = previous
        del ALL_ATTENTION_FUNCTIONS[name]
    if backend.layers != list(range(len(model.model.layers))):
        raise RuntimeError(f"Unexpected reference layer dispatch: {backend.layers}")

    # At every scored position j, the hidden state at j-1 predicts token j.
    chunks = []
    for j in range(prefix, ids.shape[1], 4):
        labels = ids[:, j:j + 4].cpu()
        logits = model.lm_head(hidden[:, j - 1:j - 1 + labels.shape[1]]).cpu().float()
        log_probs = torch.log_softmax(logits, dim=-1)
        chunks.append(-log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1).double())
    return torch.cat(chunks, dim=1)


@torch.inference_mode()
def validate(args):
    saved = json.loads(args.perplexity.read_text())
    for path, field in ((args.tokens, "token_fixture_sha256"),
                        (args.model / "model.safetensors", "weights_sha256"),
                        (args.model / "config.json", "config_sha256")):
        if file_digest(path) != saved[field]:
            raise ValueError(f"Input differs from the saved evaluation: {path}")
    settings = saved["settings"]
    prefix, score = settings["prefix_tokens"], settings["scored_tokens_per_window"]
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.float16,
                                                 attn_implementation="sdpa").eval().to(args.device)
    data = read_windows(args.tokens, prefix, score, model.config.vocab_size)
    rows = [row[:prefix + score] for row in data["test"][:2]]
    digests = [token_digest(row) for row in rows]
    if len(rows) != 2 or digests != saved["window_order_sha256"][:2]:
        raise ValueError("Held-out windows differ from the saved evaluation")
    ids = torch.tensor(rows, device=args.device)
    scales = torch.tensor(saved["calibration"]["layer_kv_scales_fp32"], dtype=torch.float32)
    if scales.shape != (len(model.model.layers), 2) or not torch.all(torch.isfinite(scales) & (scales > 0)):
        raise ValueError("Invalid saved per-layer FP8 scales")
    device_scales = [(k.to(args.device).clone(), v.to(args.device).clone()) for k, v in scales]
    # Compare the two arithmetic paths at identical batch size. FP16 math in later layers
    # can amplify small output differences or move a value across a quantization boundary.
    limits = {"abs_pooled_mean_delta": 0.02, "mean_abs_token_delta": 0.05, "max_abs_token_delta": 0.5}
    metrics = {}
    production = {}
    for mode in ("fp16", "fp8", "int8"):
        print(f"Scoring {mode} with production and independent dense attention", flush=True)
        actual = score_batch(model, ids, mode, prefix, settings["group_size"], device_scales)
        ref = dense_losses(model, ids, DenseReference(mode, prefix, settings["group_size"], scales), prefix)
        delta = actual - ref
        if not torch.isfinite(delta).all():
            raise FloatingPointError(f"Nonfinite {mode} loss")
        discrepancy = {"abs_pooled_mean_delta": abs(delta.mean().item()),
                       "mean_abs_token_delta": delta.abs().mean().item(),
                       "max_abs_token_delta": delta.abs().max().item()}
        production[mode] = actual
        metrics[mode] = {
            "passed": all(discrepancy[k] <= limit for k, limit in limits.items()), **discrepancy,
            "production_nll_nats": actual.tolist(), "reference_nll_nats": ref.tolist(),
            "production_window_nll_sums": actual.sum(1).tolist(), "reference_window_nll_sums": ref.sum(1).tolist(),
            "saved_original_batch_window_nll_sums": saved["results"][mode]["per_window_nll_sum_nats"][:2],
            "production_perplexity": math.exp(actual.mean().item()), "reference_perplexity": math.exp(ref.mean().item()),
        }
    # Change later inputs as well as labels. Earlier predictions see exactly the same visible prefix.
    cut = prefix + score // 2
    mutated = ids.clone()
    mutated[:, cut:] = (mutated[:, cut:] + 7919) % model.config.vocab_size
    mutated_loss = score_batch(model, mutated, "int8", prefix, settings["group_size"], device_scales)
    earlier_delta = (production["int8"][:, :cut - prefix] - mutated_loss[:, :cut - prefix]).abs().max().item()
    return {
        "passed": all(m["passed"] for m in metrics.values()) and earlier_delta <= 1e-5,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "device": args.device,
        "reference_attention_device": "cpu", "reference_attention_dtype": "float32",
        "perplexity_report_sha256": file_digest(args.perplexity), "test_window_indices": [0, 1],
        "test_window_sha256": digests, "batch_size": 2, "prefix_tokens": prefix,
        "scored_tokens": score * len(rows), "group_size": settings["group_size"],
        "limits_nats": limits, "modes": metrics,
        "fp8_minus_fp16_mean_nll_nats": {
            key: math.log(metrics["fp8"][f"{key}_perplexity"]) - math.log(metrics["fp16"][f"{key}_perplexity"])
            for key in ("production", "reference")
        },
        "int8_suffix_mutation": {"changed_from_position": cut, "unchanged_targets_per_window": cut - prefix,
                                 "max_abs_earlier_token_delta_nats": earlier_delta, "limit_nats": 1e-5},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(".models/qwen-fp16"))
    parser.add_argument("--tokens", type=Path, default=Path(".models/wikitext/windows.json"))
    parser.add_argument("--perplexity", type=Path, default=Path("results/perplexity.json"))
    parser.add_argument("--device", choices=["mps", "cuda"], default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = validate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(f"Validation exceeded its NLL limits. See {args.output}")
    print(f"Validated two held-out windows. See {args.output}")

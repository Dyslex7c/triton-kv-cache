"""Teacher-forced Qwen perplexity with the project's single-query cache kernels."""

from run_events import emit

import argparse
import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from fp8_cache import encode_fp8
from fused_attention import fp16_attention, fp8_attention, fused_attention
from quantize_kv import quantize_kv


def file_digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def token_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def read_windows(path, prefix, score, vocab_size):
    data = json.loads(path.read_text())
    for split in ("calibration", "test"):
        rows = data[split]
        if not rows or not all(isinstance(row, list) and row for row in rows):
            raise ValueError(f"{split} must be a nonempty list of nonempty token windows")
        if len({len(row) for row in rows}) != 1:
            raise ValueError(f"{split} must use equal window lengths")
        if any(type(t) is not int or not 0 <= t < vocab_size for row in rows for t in row):
            raise ValueError(f"Invalid token in {split}")
    if {tuple(row) for row in data["test"]} & {tuple(row) for row in data["calibration"]}:
        raise ValueError("A calibration window also appears in the held-out test set")
    if len(data["test"][0]) < prefix + score:
        raise ValueError("Each test window needs at least prefix + score tokens")
    return data


def calibrate(model, windows, batch_size, device):
    """Derive independent K and V absmax scales per layer from stock FP16 activations."""
    maxima = torch.zeros((len(model.model.layers), 2), dtype=torch.float32, device=device)
    for start in range(0, len(windows), batch_size):
        ids = torch.tensor(windows[start:start + batch_size], device=device)
        cache = model.model(ids, use_cache=True).past_key_values
        batch_max = torch.stack([
            torch.stack([layer.keys.abs().amax(), layer.values.abs().amax()])
            for layer in cache.layers
        ])
        maxima = torch.maximum(maxima, batch_max.float())
        del cache
    host_max = maxima.cpu()
    if not torch.isfinite(host_max).all():
        raise FloatingPointError("Nonfinite stock FP16 calibration activations")
    return torch.where(host_max > 0, host_max / 448.0, 1.0), host_max


def int8_prefixes(k, v, first, group_size):
    """Freeze completed groups and requantize only the growing group from its visible FP16s."""
    base = ((first - 1) // group_size) * group_size
    closed = quantize_kv(k[:, :, :base], v[:, :, :base], group_size) if base else None
    for end in range(first, k.shape[2] + 1):
        live = end - base
        # Absmax ignores zero padding; padding gives every live group one kernel specialization.
        padding = (0, 0, 0, group_size - live)
        tail = quantize_kv(F.pad(k[:, :, base:end], padding), F.pad(v[:, :, base:end], padding), group_size)
        latest = (tail[0][:, :, :live].contiguous(), tail[1][:, :, :live].contiguous(), tail[2], tail[3])
        packed = latest if closed is None else tuple(torch.cat((a, b), 2) for a, b in zip(closed, latest))
        if live == group_size:
            closed, base = packed, end
        yield packed


class DecodeAttention:
    """Transformers hook receiving Qwen's projected, rotary-embedded Q/K and projected V."""

    def __init__(self, mode, prefix, group_size, scales):
        self.mode = mode
        self.prefix = prefix
        self.group_size = group_size
        self.scales = scales
        self.layers_called = []

    def __call__(self, module, query, key, value, attention_mask, **kwargs):
        first, length = self.prefix, key.shape[2]
        self.layers_called.append(module.layer_idx)
        if query.shape[2] != length or module.sliding_window is not None:
            raise ValueError("Expected full-context Qwen self-attention over an unpadded window")
        prefix_outputs = []
        # Positions before the first scored query receive the same ordinary causal prefill.
        if first > 1:
            p = first - 1
            prefill, _ = sdpa_attention_forward(
                module, query[:, :, :p], key[:, :, :p], value[:, :, :p],
                attention_mask=None, scaling=module.scaling, is_causal=True,
            )
            prefix_outputs.append(prefill)
        if self.mode == "fp8":
            sk, sv = self.scales[module.layer_idx]
            # These scales come from training only; encoding each element independently
            # permits a batched encode. Only visible bytes enter each attention call.
            key, value = encode_fp8(key, sk), encode_fp8(value, sv)
        if self.mode == "int8":
            packed = int8_prefixes(key, value, first, self.group_size)
        decoded = []
        for end in range(first, length + 1):
            q = query[:, :, end - 1]
            if self.mode == "int8":
                out = fused_attention(q, *next(packed), group_size=self.group_size)
            else:
                k = key[:, :, :end].contiguous()
                v = value[:, :, :end].contiguous()
                out = fp8_attention(q, k, v, sk, sv) if self.mode == "fp8" else fp16_attention(q, k, v)
            decoded.append(out)
        return torch.cat([*prefix_outputs, torch.stack(decoded, dim=1)], dim=1), None


def score_batch(model, ids, mode, prefix, group_size, scales):
    """Compute identical shifted labels in every mode, applying each cache at every layer."""
    inputs, labels = ids[:, :-1], ids[:, prefix:]
    if mode == "stock":
        hidden = model.model(inputs, use_cache=False).last_hidden_state
    else:
        backend_name = "kvqt_perplexity"
        runner = DecodeAttention(mode, prefix, group_size, scales)
        ALL_ATTENTION_FUNCTIONS[backend_name] = runner
        previous_backend = model.config._attn_implementation
        try:
            model.config._attn_implementation = backend_name
            # The prefix uses causal SDPA and every decode sees only its visible keys.
            hidden = model.model(inputs, attention_mask={"full_attention": None},
                                 use_cache=False).last_hidden_state
        finally:
            model.config._attn_implementation = previous_backend
            del ALL_ATTENTION_FUNCTIONS[backend_name]
        if runner.layers_called != list(range(len(model.model.layers))):
            raise RuntimeError(f"Unexpected attention dispatch sequence: {runner.layers_called}")
    # Limit peak memory from the 152k-token vocabulary. Evaluate NLL in FP32 on CPU
    # and aggregate in FP64. Each label is shifted by exactly one input position.
    hidden = hidden[:, prefix - 1:]
    losses = []
    for start in range(0, labels.shape[1], 4):
        logits = model.lm_head(hidden[:, start:start + 4]).float().cpu()
        target = labels[:, start:start + 4].cpu()
        nll = F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="none")
        losses.append(nll.reshape_as(target).double())
    result = torch.cat(losses, dim=1)
    if not torch.isfinite(result).all():
        raise FloatingPointError(f"Nonfinite NLL for {mode}")
    return result


def summarize(losses):
    window_sums = losses.sum(1).tolist()
    nll_sum = math.fsum(window_sums)
    mean = nll_sum / losses.numel()
    return {
        "scored_tokens": losses.numel(), "nll_sum_nats": nll_sum, "mean_nll_nats": mean,
        "perplexity": math.exp(mean), "per_window_nll_sum_nats": window_sums,
        "per_window_scored_tokens": [losses.shape[1]] * losses.shape[0],
    }


@torch.inference_mode()
def evaluate(args):
    import transformers
    import triton

    emit("phase", "Loading evaluation checkpoint", device=args.device)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa",
    ).eval().to(args.device)
    if model.config.model_type != "qwen2" or model.config.use_sliding_window:
        raise ValueError("This evaluator supports Qwen2 with full causal attention")
    data = read_windows(args.tokens, args.prefix, args.score, model.config.vocab_size)
    print("Calibrating separate FP8 K/V scales for each layer on training windows.", flush=True)
    emit("phase", "Calibrating FP8 scales")
    scales, maxima = calibrate(model, data["calibration"], args.batch_size, args.device)
    # Separate 0-D allocations avoid implicit base-buffer offsets at the shader boundary.
    device_scales = [(k.to(args.device).clone(), v.to(args.device).clone()) for k, v in scales]
    windows = [row[:args.prefix + args.score] for row in data["test"]]
    all_losses = {}
    for mode in ("stock", "fp16", "fp8", "int8"):
        batches = []
        for start in range(0, len(windows), args.batch_size):
            ids = torch.tensor(windows[start:start + args.batch_size], device=args.device)
            print(f"{mode}: windows {start + 1}–{start + len(ids)} of {len(windows)}", flush=True)
            emit("phase", "Scoring held-out windows", mode=mode, first=start + 1, last=start + len(ids), total=len(windows))
            batches.append(score_batch(model, ids, mode, args.prefix, args.group_size, device_scales))
        all_losses[mode] = torch.cat(batches)
        print(f"{mode}: perplexity {summarize(all_losses[mode])['perplexity']:.6f}", flush=True)
    parity = all_losses["fp16"] - all_losses["stock"]
    parity_metrics = {
        "mean_delta_nll": parity.mean().item(), "mean_abs_delta_nll": parity.abs().mean().item(),
        "max_abs_delta_nll": parity.abs().max().item(),
    }
    # SDPA and Triton use different reduction orders. Check token-level and pooled
    # NLL agreement to catch label misalignment or incorrect layer integration.
    parity_limits = {"mean_delta_nll": 0.02, "mean_abs_delta_nll": 0.05, "max_abs_delta_nll": 0.5}
    parity_passed = all(abs(parity_metrics[k]) <= limit for k, limit in parity_limits.items())
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": args.device, "python": platform.python_version(), "platform": platform.platform(),
        "versions": {"torch": str(torch.__version__), "transformers": transformers.__version__,
                     "triton": triton.__version__},
        "weights_sha256": file_digest(args.model / "model.safetensors"),
        "tokenizer_sha256": file_digest(args.model / "tokenizer.json"),
        "config_sha256": file_digest(args.model / "config.json"),
        "token_fixture_sha256": file_digest(args.tokens), "dataset": data.get("dataset"),
        "calibration_ids_sha256": token_digest(data["calibration"]), "test_ids_sha256": token_digest(windows),
        "window_order_sha256": [token_digest(row) for row in windows],
        "calibration": {
            "method": "Separate absmax / 448 per layer for post-RoPE K and unrotated V, across training windows",
            "windows": len(data["calibration"]), "tokens": sum(map(len, data["calibration"])),
            "layer_kv_absmax": maxima.tolist(), "layer_kv_scales_fp32": scales.tolist(),
        },
        "settings": {
            "prefix_tokens": args.prefix, "scored_tokens_per_window": args.score,
            "windows": len(windows), "batch_size": args.batch_size, "group_size": args.group_size,
            "layers": len(model.model.layers), "weight_dtype": "float16", "stock_attention": "HF SDPA",
            "prefill": "stock causal FP16 for the first prefix_tokens - 1 input positions in every mode",
            "decode": "single-query causal kernels in every layer at every scored position",
            "int8": "visible incomplete group requantized from its FP16 values on each append",
            "fp8": "per-layer static-scale, saturated E4M3FN with uint8 storage",
            "block_t": 32, "num_warps": 4, "int8_scale_layout": "gather",
        },
        "stock_fp16_parity": {"passed": parity_passed, "limits_nats": parity_limits, **parity_metrics},
        "results": {name: summarize(loss) for name, loss in all_losses.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path(".models/qwen-fp16"))
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--prefix", type=int, default=64)
    parser.add_argument("--score", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--group-size", type=int, choices=range(1, 65), default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.prefix, args.score, args.batch_size) < 1:
        parser.error("--prefix, --score and --batch-size must be positive")
    report = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["stock_fp16_parity"]["passed"]:
        raise SystemExit(f"Stock HF FP16 parity failed: {report['stock_fp16_parity']}")

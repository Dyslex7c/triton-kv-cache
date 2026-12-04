"""Validate fused single-token attention against dense CPU PyTorch references."""

from run_events import emit

import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import torch

from validate_quantization import reference as quantize_reference


def expand_heads(x, query_heads):
    return x.repeat_interleave(query_heads // x.shape[1], dim=1)


def attention_reference(query, keys, values):
    """Compute dense GQA on CPU in FP64 with the supplied cache values."""
    keys = expand_heads(keys.double(), query.shape[1])
    values = expand_heads(values.double(), query.shape[1])
    logits = (query.double().unsqueeze(2) * keys).sum(-1) / math.sqrt(query.shape[-1])
    weights = logits.softmax(dim=-1)
    return {
        "logits": logits,
        "logsumexp": logits.logsumexp(dim=-1),
        "weights": weights,
        "output": (weights.unsqueeze(-1) * values).sum(2),
    }


def fixtures():
    query = torch.tensor([[[2, 0, 0, 0], [-2, 0, 0, 0]]], dtype=torch.float16)
    keys = torch.tensor([[[[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]]]], dtype=query.dtype)
    values = torch.tensor([[[[1, 0, 3, 0], [0, 2, 3, 0], [2, 0, 3, 0]]]], dtype=query.dtype)
    yield "three_tokens_by_hand", query, keys, values, 1

    rng = torch.Generator().manual_seed(417)
    for name, b, hq, hkv, t, d, g in (
        ("singleton", 1, 1, 1, 1, 7, 64),
        ("zero_query_uniform_weights", 1, 4, 2, 35, 9, 16),
        ("all_zero_cache", 2, 2, 2, 17, 8, 32),
        ("odd_group_token_channel_tails", 2, 6, 3, 31, 13, 3),
        ("max_shift_across_tiles", 1, 2, 2, 131, 4, 64),
        ("qwen_head_geometry", 1, 12, 2, 193, 128, 32),
    ):
        query = torch.randn(b, hq, d, generator=rng).half()
        keys = torch.randn(b, hkv, t, d, generator=rng).half()
        values = torch.randn(b, hkv, t, d, generator=rng).half()
        if name == "zero_query_uniform_weights":
            query.zero_()
        if name == "all_zero_cache":
            keys.zero_()
            values.zero_()
        if name == "max_shift_across_tiles":
            # First head has a late maximum. Second head has only large negative
            # logits and an early maximum. An unshifted FP32 exponential fails here.
            query.zero_()
            query[:, :, 0] = 2
            keys[:, 0, :, 0] = -140
            keys[:, 0, 70, 0] = 140
            keys[:, 0, -1, 0] = 139
            keys[:, 1, :, 0] = -160
            keys[:, 1, 0, 0] = -130
            keys[:, 1, -1, 0] = -130
        yield name, query, keys, values, g


def check_by_hand(ref):
    logits = torch.tensor([[[0, 1, 2], [0, -1, -2]]], dtype=torch.float64)
    torch.testing.assert_close(ref["logits"], logits, atol=0, rtol=0)
    e = math.e
    z = 1 + e + e**2
    weights = torch.tensor([[[1, e, e**2], [e**2, e, 1]]], dtype=torch.float64) / z
    output = torch.tensor([[[1 + 2 * e**2, 2 * e, 3 * z, 0],
                            [e**2 + 2, 2 * e, 3 * z, 0]]], dtype=torch.float64) / z
    torch.testing.assert_close(ref["weights"], weights, rtol=1e-14, atol=1e-14)
    torch.testing.assert_close(ref["output"], output, rtol=1e-14, atol=1e-14)


def max_errors(a, b):
    return {name: (a[name] - b[name]).abs().max().item() for name in b}


def check_bound(label, actual, expected, bound):
    if actual.shape != expected.shape:
        raise AssertionError(f"{label}: expected shape {expected.shape}, got {actual.shape}")
    error = (actual - expected).abs()
    if not torch.all(error <= bound):
        raise AssertionError(f"{label} exceeded tolerance, max error {error.max().item():.8g}, "
                             f"max excess {(error - bound).max().item():.8g}")


def error_budgets(query, keys, values, dk, dv, ref):
    """Numerical allowances and perturbation bounds derived before the kernel is run."""
    # Allow FP32 dot reductions, exponentials and summation; then allow half an FP16
    # output step. Scaling the output allowance by |V| handles near-zero cancellation.
    max_v = expand_heads(dv.double().abs().amax(dim=2), query.shape[1])
    math_budget = {
        "logits": 2e-5 + 3e-6 * ref["logits"].abs(),
        "logsumexp": 3e-5 + 3e-6 * ref["logsumexp"].abs(),
        "weights": 3e-5,
        "output": 5e-5 * max_v.clamp_min(1) + 0.5 * torch.finfo(torch.float16).eps
                  * ref["output"].abs() + 2.0**-25,
    }
    # |delta logit| <= sum(|q| * |delta k|)/sqrt(D). The softmax Jacobian has
    # infinity->infinity norm <= 1/2 and infinity->1 norm <= 1. The latter follows
    # from E_p |u - E_p u| <= sqrt(Var_p u) <= 1 for ||u||_infinity <= 1.
    key_error = expand_heads((dk.double() - keys.double()).abs(), query.shape[1])
    delta = (query.double().abs().unsqueeze(2) * key_error).sum(-1) / math.sqrt(query.shape[-1])
    worst = delta.amax(-1)
    v_range = expand_heads(values.double().amax(2) - values.double().amin(2), query.shape[1])
    v_error = expand_heads((dv.double() - values.double()).abs().amax(2), query.shape[1])
    quant_budget = {
        "logits": delta, "logsumexp": worst, "weights": (worst / 2).clamp(max=1).unsqueeze(-1),
        # Sum(delta weights) is zero, so center V at its midrange in each channel.
        "output": v_error + 0.5 * v_range * worst.clamp(max=2).unsqueeze(-1),
    }
    return math_budget, quant_budget


def variants(case):
    # Every profiled variant sees the same multi-tile, partial-tail GQA fixture.
    layouts = ("group", "gather", "factored")
    if case == "qwen_head_geometry":
        return [(layout, size) for layout in layouts for size in (16, 32, 64)]
    # Compare all scale paths on a group size which does not divide the tile.
    if case == "odd_group_token_channel_tails":
        return [(layout, 16) for layout in layouts]
    return [("group", 16), ("factored", 16)]


def validate_case(name, query, keys, values, group_size, device, num_warps=4):
    emit("phase", "Checking attention fixture", fixture=name)
    from fused_attention import fused_attention
    from quantize_kv import quantize_kv

    encoded = quantize_kv(keys.to(device), values.to(device), group_size=group_size)
    qk, qv, sk, sv = (x.cpu() for x in encoded)
    decoded = []
    for original, codes, scales in ((keys, qk, sk), (values, qv, sv)):
        expected_codes, expected_scales = quantize_reference(original, group_size)
        torch.testing.assert_close(codes, expected_codes, rtol=0, atol=0)
        torch.testing.assert_close(scales, expected_scales, rtol=2 * torch.finfo(torch.float32).eps, atol=0)
        expanded = scales.repeat_interleave(group_size, dim=2)[:, :, :original.shape[2]]
        decoded.append(codes.float() * expanded)
    original_ref = attention_reference(query, keys, values)
    decoded_ref = attention_reference(query, *decoded)
    if name == "three_tokens_by_hand":
        check_by_hand(original_ref)
    math_budget, quant_budget = error_budgets(query, keys, values, *decoded, decoded_ref)

    entry = {
        "case": name, "query_shape": list(query.shape), "kv_shape": list(keys.shape),
        "group_size": group_size,
        "quantization_only_max_abs_error": max_errors(decoded_ref, original_ref),
        "max_numerical_allowance": {
            metric: torch.as_tensor(limit, dtype=torch.float64).max().item()
            for metric, limit in math_budget.items()
        },
        "max_quantization_allowance": {metric: limit.max().item() for metric, limit in quant_budget.items()},
        "variants": [],
    }
    args = (query.to(device), *encoded, group_size)
    for layout, size in variants(name):
        options = {"block_t": size, "scale_layout": layout, "num_warps": num_warps}
        out, logits, lse = fused_attention(*args, **options, debug=True)
        production = fused_attention(*args, **options)
        for tensor, dtype in ((logits, torch.float32), (lse, torch.float32), (out, torch.float16),
                              (production, torch.float16)):
            if tensor.device.type != device or tensor.dtype != dtype:
                raise AssertionError(f"{name} {layout} {size}: unexpected dtype or device")
        logits, lse = logits.cpu().double(), lse.cpu().double()
        # Recover the probabilities from the kernel's own scores and online normalizer.
        weights = (logits - lse.unsqueeze(-1)).exp()
        observed = {"logits": logits, "logsumexp": lse, "weights": weights,
                    "output": production.cpu().double()}
        label = f"{name} {layout} block_t={size}"
        check_bound(label + " debug output", out.cpu().double(), decoded_ref["output"], math_budget["output"])
        mass_error = (weights.sum(-1) - 1).abs().max().item()
        if not mass_error <= 3e-5 or not torch.all((weights >= 0) & (weights <= 1 + 3e-5)):
            raise AssertionError(f"{label}: invalid probabilities, max mass error {mass_error}")
        for metric in observed:
            check_bound(f"{label} {metric} vs dequantized", observed[metric], decoded_ref[metric],
                        math_budget[metric])
            check_bound(f"{label} {metric} vs FP16 cache", observed[metric], original_ref[metric],
                        math_budget[metric] + quant_budget[metric])
        entry["variants"].append({
            **options, "fused_vs_dequantized_max_abs_error": max_errors(observed, decoded_ref),
            "fused_vs_fp16_max_abs_error": max_errors(observed, original_ref),
            "max_probability_sum_error": mass_error,
            "debug_vs_production_output_max_abs_error": (out.cpu().double() - observed["output"]).abs().max().item(),
        })
    return entry


def main():
    import triton

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=["mps", "cuda", "cpu"])
    parser.add_argument("--warps", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if interpret != (args.device == "cpu"):
        parser.error("Set TRITON_INTERPRET=1 only when using --device cpu.")
    cases = [validate_case(*case, args.device, args.warps) for case in fixtures()]
    report = {
        "passed": True, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": args.device, "triton_interpreter": interpret, "seed": 417, "num_warps": args.warps,
        "torch_version": str(torch.__version__), "triton_version": triton.__version__,
        "reference": "CPU FP64 attention over original FP16 and explicitly dequantized FP32 caches",
        "weights": "exp(debug logits - debug logsumexp), without renormalization",
        "cases": cases,
    }
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()

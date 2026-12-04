"""Verify byte-exact E4M3FN encoding and standalone decode attention."""

from run_events import emit

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from fp8_cache import decode_fp8, encode_fp8
from fused_attention import fp8_attention


def validate(device):
    one = torch.ones((), device=device)
    all_codes = torch.arange(256, dtype=torch.uint8)
    decoded = decode_fp8(all_codes.to(device), one).cpu()
    expected = all_codes.view(torch.float8_e4m3fn).float()
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(decoded[expected == 0].signbit(), expected[expected == 0].signbit())

    # Every finite FP16 bit pattern, both signed zeros, and all adjacent FP32
    # values immediately below/at/above each E4M3FN rounding boundary.
    all_half = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.float16)
    all_half = all_half[all_half.isfinite()]
    mids = (expected[:126] + expected[1:127]) / 2
    near = torch.cat((mids.nextafter(torch.zeros_like(mids)), mids,
                      mids.nextafter(torch.full_like(mids, float("inf")))))
    limits = torch.tensor([0.0, -0.0, 448, -448, 449, -449, float("inf"), -float("inf")])
    boundary_values = torch.cat((near, -near, limits))
    for values, scale in ((all_half, 1.0), (all_half, 0.375), (boundary_values, 1.0)):
        used = encode_fp8(values.to(device), torch.tensor(scale, device=device)).cpu()
        oracle = (values.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        torch.testing.assert_close(used, oracle, rtol=0, atol=0)

    generator = torch.Generator().manual_seed(813)
    cases = []
    for tokens, dim in ((1, 7), (99, 128)):
        emit("phase", "Checking FP8 cache", tokens=tokens, width=dim)
        q = torch.randn(2, 6, dim, generator=generator).half()
        k = torch.randn(2, 2, tokens, dim, generator=generator).half()
        v = torch.randn(k.shape, generator=generator).half()
        sk, sv = torch.tensor(0.0075, device=device), torch.tensor([0.00625], device=device)
        kc, vc = encode_fp8(k.to(device), sk), encode_fp8(v.to(device), sv)
        observed = fp8_attention(q.to(device), kc, vc, sk, sv).cpu()
        # CPU casts are independent of the software decoder used in the kernel.
        keys = (kc.cpu().view(torch.float8_e4m3fn).double() * sk.cpu().double()).repeat_interleave(3, 1)
        vals = (vc.cpu().view(torch.float8_e4m3fn).double() * sv.cpu().double()).repeat_interleave(3, 1)
        scores = (q.double().unsqueeze(2) * keys).sum(-1) * (dim ** -0.5)
        reference = (scores.softmax(-1).unsqueeze(-1) * vals).sum(2)
        torch.testing.assert_close(observed.double(), reference, rtol=1e-3, atol=5e-4)
        cases.append({"tokens": tokens, "head_dim": dim, "batch": 2, "query_heads": 6,
                      "kv_heads": 2, "output_max_abs_error": (observed.double() - reference).abs().max().item()})
    return {"passed": True, "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "device": device, "torch": str(torch.__version__), "decoded_byte_patterns": 256,
            "finite_fp16_values_per_scale": all_half.numel(), "fp16_scales_tested": [1, 0.375],
            "signed_fp32_boundaries_and_limits": boundary_values.numel(),
            "encoding_byte_mismatches": 0, "decoding_finite_mismatches": 0,
            "attention_reference": "FP64 CPU scaled dot-product on decoded E4M3FN K and V",
            "attention_cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cuda"), default="mps")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(validate(args.device), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")
    print(report)

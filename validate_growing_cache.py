"""Check every single-token cache update against a freshly encoded dense CPU prefix."""

from run_events import emit

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch

from growing_cache import GrowingKVCache
from quantize_kv import quantize_kv
from validate_attention import attention_reference
from validate_quantization import reference


def reference_prefix(mode, k, v, scales, group_size):
    if mode == "fp16":
        return (k, v), (k, v)
    if mode == "fp8":
        codes = tuple((x.float() / s).clamp(-448, 448).to(torch.float8_e4m3fn) for x, s in zip((k, v), scales))
        return tuple(c.view(torch.uint8) for c in codes), tuple(c.float() * s for c, s in zip(codes, scales))
    qk, sk = reference(k, group_size)
    qv, sv = reference(v, group_size)
    groups = torch.arange(k.shape[2]) // group_size
    return (qk, qv, sk, sv), (qk.float() * sk[:, :, groups], qv.float() * sv[:, :, groups])


@torch.inference_mode()
def run(mode, device, prefill_tokens):
    emit("phase", "Checking cache prefix", mode=mode, prefill=prefill_tokens)
    batch, kv_heads, query_heads, tokens, width, group_size = 2, 2, 4, 10, 7, 4
    rng = torch.Generator().manual_seed(771)
    k, v = (torch.randn(batch, kv_heads, tokens, width, generator=rng).half() for _ in range(2))
    k[:, :, 3::group_size] *= 6  # Change scales when a live group closes.
    v[:, :, :, 0] = 0          # Exercise the zero-group scale.
    queries = torch.randn(batch, query_heads, tokens, width, generator=rng).half()
    sk, sv = torch.tensor(0.03125), torch.tensor(0.015625)
    scales = (sk.to(device), sv.to(device)) if mode == "fp8" else None
    cache = GrowingKVCache(mode, group_size=group_size, scales=scales)
    inputs = (k.to(device).clone(), v.to(device).clone())
    max_error = 0.0
    max_tail_bytes = 0
    end = max(prefill_tokens, 1)
    checks = 0
    with patch("growing_cache.quantize_kv", wraps=quantize_kv) as quantizer:
        while end <= tokens:
            start = cache.length
            pair = tuple(x[:, :, start:end] for x in inputs)
            if start == 0 and prefill_tokens:
                cache.prefill(*pair)
            else:
                cache.append(*pair)
            for view in pair:
                view.zero_()  # Caller can reuse its input buffers after append.
            if cache.length != end:
                raise AssertionError("Incorrect visible cache length")

            packed, (dk, dv) = reference_prefix(mode, k[:, :, :end], v[:, :, :end], (sk, sv), group_size)
            for actual, expected in zip(cache._packed, packed, strict=True):
                torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
            q = queries[:, :, end - 1]
            actual = cache.decode(q.to(device)).cpu().double()
            expected = attention_reference(q, dk, dv)["output"]
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=5e-5)
            max_error = max(max_error, (actual - expected).abs().max().item())

            bytes_each_token = 2 * batch * kv_heads * width
            payload = bytes_each_token * end * (2 if mode == "fp16" else 1)
            scale_bytes = {"fp8": 8, "fp16": 0, "int8": bytes_each_token * ((end + group_size - 1) // group_size) * 4}[mode]
            tail_bytes = bytes_each_token * (end % group_size) * 2 if mode == "int8" else 0
            if cache.storage_bytes() != {"payload": payload, "scales": scale_bytes,
                                         "live_fp16_tail": tail_bytes, "total": payload + scale_bytes + tail_bytes}:
                raise AssertionError("Stored byte count differs from the independent formula")
            if sum(t.untyped_storage().nbytes() for t in cache._tail) != tail_bytes:
                raise AssertionError("An FP16 tail retains oversized input storage")
            max_tail_bytes = max(max_tail_bytes, tail_bytes)
            if mode == "int8":
                quantized_tokens = quantizer.call_args.args[0].shape[2]
                expected_tokens = end if start == 0 else (end - 1) % group_size + 1
                if quantized_tokens != expected_tokens:
                    raise AssertionError("Append passed completed groups to the quantizer")
            checks += 1
            end += 1
    return {"mode": mode, "prefill_tokens": prefill_tokens, "prefixes_checked": checks,
            "max_abs_output_error": max_error, "max_live_tail_bytes": max_tail_bytes,
            "final_storage_bytes": cache.storage_bytes()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.device == "cpu") != (os.environ.get("TRITON_INTERPRET") == "1"):
        parser.error("Use TRITON_INTERPRET=1 for CPU checks and unset it for GPU checks")
    results = [run(mode, args.device, start) for mode in ("fp16", "fp8", "int8") for start in (0, 6)]
    report = {"passed": True, "device": args.device, "interpreter": args.device == "cpu",
              "batch": 2, "kv_heads": 2, "query_heads": 4, "head_dim": 7, "tokens": 10,
              "group_size": 4, "cases": results}
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)

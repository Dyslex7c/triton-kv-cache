"""Compare token-group INT8 KV quantization with an independent PyTorch CPU reference."""

from run_events import emit

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import torch


def reference(x, group_size):
    """Reduce only the token dimension. Keep batch, head and channel independent."""
    x = x.detach().to(device="cpu", dtype=torch.float32)
    codes = []
    scales = []
    for group in x.split(group_size, dim=2):
        peak = group.abs().amax(dim=2, keepdim=True)
        scale = torch.where(peak == 0, 1.0, peak / 127.0)
        codes.append((group / scale).round().clamp(-127, 127).to(torch.int8))
        scales.append(scale)
    return torch.cat(codes, dim=2), torch.cat(scales, dim=2)


def matrix(rows, dtype=torch.float16):
    return torch.tensor(rows, dtype=dtype)[None, None, :, :]


def cases():
    k = matrix([[127, -254, 0.5, 1.5], [2.5, -3, 127, 127],
                [-1.5, 0, -127, 63.5], [127, 0, -2.5, -127]])
    v = matrix([[-8, 1, -0.75, -127], [-508, -254, 63.5, 0.5],
                [0, 381, 127, 127], [0, -4.5, -3.5, -4.5]])
    yield "hand_checked_4x4", k, v, 2

    yield "all_zero", torch.zeros((2, 2, 19, 5), dtype=torch.float16), torch.zeros(
        (2, 2, 19, 5), dtype=torch.float16), 16
    unit = 2.0 ** -24  # Smallest nonzero subnormal in IEEE binary16.
    k = matrix([[65504, unit, 0, 0], [-65504, -unit, 0, 4 * unit],
                [unit, 2 * unit, 0, -unit], [0, -3 * unit, 0, 0]])
    yield "extremes_and_subnormals", k, k.flip([2, 3]), 16

    # Qwen2.5-1.5B has two KV heads with 128 channels. The second tensor starts
    # at a nonzero offset in the same allocation, as in a packed K/V buffer.
    rng = torch.Generator().manual_seed(2029)
    packed = torch.randn((2, 1, 2, 64, 128), generator=rng).half()
    yield "synthetic_qwen_shape", packed[0], packed[1], 32

    for group_size, shape, seed in (
        (1, (1, 2, 5, 3), 2030),
        (3, (1, 2, 11, 7), 2031),
        (16, (2, 3, 35, 19), 2026),
        (32, (2, 2, 65, 37), 2027),
        (64, (1, 3, 129, 17), 2028),
    ):
        b, h, t, d = shape
        rng = torch.Generator().manual_seed(seed)
        # Transposition leaves valid non-contiguous inputs and both dimensions have tails.
        k = torch.randn(b, h, d, t, generator=rng).transpose(2, 3).half()
        v = torch.randn(b, h, d, t, generator=rng).transpose(2, 3).half()
        k[0, 0, :group_size, 0] = 0
        v[-1, -1, -1, -1] = -2048  # An isolated outlier in the partial final group.
        yield f"random_seed_{seed}", k, v, group_size


def check_hand_reference(k, v):
    # These include positive and negative half-integers, both even rounding directions,
    # differing K/V maxima and a zero-only channel group in each tensor.
    expected = (
        (k, [[127, -127, 0, 2], [2, -2, 127, 127],
             [-2, 0, -127, 64], [127, 0, -2, -127]], [[1, 2, 1, 1], [1, 1, 1, 1]]),
        (v, [[-2, 0, -2, -127], [-127, -127, 127, 0],
             [0, 127, 127, 127], [0, -2, -4, -4]], [[4, 2, 0.5, 1], [1, 3, 1, 1]]),
    )
    for x, expected_codes, expected_scales in expected:
        codes, scales = reference(x, 2)
        torch.testing.assert_close(codes, matrix(expected_codes, torch.int8), rtol=0, atol=0)
        torch.testing.assert_close(scales, matrix(expected_scales, torch.float32), rtol=0, atol=0)


def check_output(x, group_size, codes, scales):
    expected_codes, expected_scales = reference(x, group_size)
    codes, scales = codes.detach().cpu(), scales.detach().cpu()
    torch.testing.assert_close(codes, expected_codes, rtol=0, atol=0)
    eps = torch.finfo(torch.float32).eps
    torch.testing.assert_close(scales, expected_scales, rtol=2 * eps, atol=0)

    # Use FP64 to evaluate reconstruction. FP32 division before rounding may move a
    # quotient by a few ulps near a half-integer; its absolute magnitude is at most 127.
    expanded = scales.double().repeat_interleave(group_size, dim=2)[:, :, :x.shape[2]]
    error = (codes.double() * expanded - x.double()).abs()
    error_in_scale_units = (error / expanded).max().item()
    if not error_in_scale_units <= 0.5 + 2 * 127 * eps:
        raise AssertionError(f"Reconstruction error exceeded half a step: {error_in_scale_units}")
    return {
        "verified_codes": codes.numel(), "verified_scales": scales.numel(),
        "max_scale_abs_error": (scales - expected_scales).abs().max().item(),
        "max_reconstruction_abs_error": error.max().item(),
        "max_reconstruction_error_in_scale_units": error_in_scale_units,
    }


def validate(device):
    import triton
    from quantize_kv import quantize_kv

    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if interpret != (device == "cpu"):
        raise ValueError("Set TRITON_INTERPRET=1 only for --device cpu.")
    results = []
    for name, k, v, group_size in cases():
        emit("phase", "Checking quantization fixture", fixture=name, group=group_size)
        if name == "hand_checked_4x4":
            check_hand_reference(k, v)
        if name == "synthetic_qwen_shape":
            device_k, device_v = torch.stack((k, v)).to(device).unbind()
        else:
            device_k, device_v = k.to(device), v.to(device)
        qk, qv, sk, sv = quantize_kv(device_k, device_v, group_size=group_size)
        if any(output.device.type != device for output in (qk, qv, sk, sv)):
            raise AssertionError(f"{name}: output device differs from input device")
        entry = {"case": name, "shape_bhtd": list(k.shape), "group_size": group_size}
        for label, x, codes, scales in (("K", k, qk, sk), ("V", v, qv, sv)):
            try:
                entry[label] = check_output(x, group_size, codes, scales)
            except AssertionError as error:
                raise AssertionError(f"{name} {label}: {error}") from error
            if name == "hand_checked_4x4":
                entry[label].update(input=x[0, 0].tolist(), codes=codes[0, 0].tolist(),
                                    scales=scales[0, 0].tolist())
        results.append(entry)
    return {
        "passed": True, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": device, "triton_interpreter": interpret,
        "torch_version": str(torch.__version__), "triton_version": triton.__version__,
        "cases": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=["mps", "cuda", "cpu"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = validate(args.device)
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")

"""Encode and decode a saturated, per-tensor-scaled E4M3FN cache."""

import torch
import triton
import triton.language as tl

from triton_runner import launch


@triton.jit
def _from_e4m3fn(byte):
    bits = byte.to(tl.int32)
    exponent = (bits >> 3) & 15
    fraction = bits & 7
    # Every finite code is an exact integer multiple of 2^-9.
    units = tl.where(exponent == 0, fraction, 8 + fraction) << tl.maximum(0, exponent - 1)
    magnitude = (units.to(tl.float32) * (1.0 / 512)).to(tl.int32, bitcast=True)
    magnitude = tl.where((bits & 127) == 127, 0x7fc00000, magnitude)
    return (magnitude | ((bits & 128) << 24)).to(tl.float32, bitcast=True)


@triton.jit
def _to_e4m3fn(value):
    bits = value.to(tl.uint32, bitcast=True)
    sign = (bits >> 24) & 128
    raw = (bits & 0x7fffffff).to(tl.int32)
    magnitude = tl.minimum(raw, 0x43e00000)  # FP32 representation of 448.
    # Normal values retain the upper three fraction bits. Round using all
    # discarded bits, including the low bit of the retained significand at ties.
    high = (magnitude >> 20) - 120 * 8
    low = magnitude & 0xfffff
    normal = high + ((low > 0x80000) | ((low == 0x80000) & ((high & 1) != 0))).to(tl.int32)
    units = magnitude.to(tl.float32, bitcast=True) * 512.0
    lower = units.to(tl.int32)
    delta = units - lower.to(tl.float32)
    subnormal = lower + ((delta > 0.5) | ((delta == 0.5) & ((lower & 1) != 0))).to(tl.int32)
    code = tl.where(magnitude < 0x3c800000, subnormal, normal)  # 2^-6.
    code = tl.where(raw > 0x7f800000, 127, code)
    return (code.to(tl.uint32) | sign).to(tl.uint8)


@triton.jit
def _convert_fp8(X, Scale, Out, N: tl.constexpr, ENCODE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if N > 2**31 - 1:
        pid = pid.to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets, mask=offsets < N, other=0)
    scale = tl.load(Scale)
    if ENCODE:
        result = _to_e4m3fn(tl.div_rn(x.to(tl.float32), scale))
    else:
        result = _from_e4m3fn(x) * scale
    tl.store(Out + offsets, result, mask=offsets < N)


def check_scale(scale, device):
    if not isinstance(scale, torch.Tensor) or scale.shape not in ((), (1,)):
        raise ValueError("An E4M3FN scale must be a scalar or a tensor of shape [1]")
    if scale.dtype != torch.float32 or scale.device != device:
        raise ValueError("An E4M3FN scale must have dtype torch.float32 on the cache device")


def _convert(x, scale, encode):
    check_scale(scale, x.device)
    if x.device.type == "cpu":
        if not bool(torch.isfinite(scale) & (scale > 0)):
            raise ValueError("An E4M3FN scale must be positive and finite")
        if encode:
            normalized = (x.float() / scale.reshape(())).clamp(-448, 448)
            return normalized.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        return x.view(torch.float8_e4m3fn).float() * scale.reshape(())
    if x.device.type not in ("cuda", "mps"):
        raise ValueError("Use CPU, CUDA, or MPS for FP8 conversion")
    out = torch.empty(x.shape, device=x.device, dtype=torch.uint8 if encode else torch.float32)
    if x.numel():
        launch(_convert_fp8, (triton.cdiv(x.numel(), 256),), x.contiguous(), scale, out,
               N=x.numel(), ENCODE=encode, BLOCK=256)
    return out


def encode_fp8(x, scale):
    """Store FP16/FP32 x as contiguous E4M3FN bytes using a positive finite FP32 scale.

    Divide by scale, clip to [-448,448], and round to nearest with ties to even.
    The same scale must accompany the cache until it is discarded.
    """
    if x.dtype not in (torch.float16, torch.float32):
        raise TypeError("FP8 encoding requires FP16 or FP32 input")
    return _convert(x, scale, True)


def decode_fp8(codes, scale):
    """Expand stored E4M3FN bytes into FP32 using their positive finite scale."""
    if codes.dtype != torch.uint8:
        raise TypeError("E4M3FN codes must be stored as torch.uint8")
    return _convert(codes, scale, False)

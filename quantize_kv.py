"""Symmetric INT8 quantization over consecutive KV-cache tokens."""

import os

import torch
import triton
import triton.language as tl

from triton_runner import launch


@triton.jit
def _quantize_tile(x, q, scales, offsets, valid, scale_offsets, channel_valid):
    values = tl.load(x + offsets, mask=valid, other=0).to(tl.float32)
    amax = tl.max(tl.abs(values), axis=0)
    scale = tl.where(amax == 0, 1.0, tl.div_rn(amax, 127.0))
    normalized = tl.div_rn(values, scale[None, :])

    # Explicit ties-to-even rounding works for negative numbers as well.
    lower = tl.floor(normalized).to(tl.int32)
    fraction = normalized - lower.to(tl.float32)
    round_up = (fraction > 0.5) | ((fraction == 0.5) & ((lower & 1) != 0))
    codes = tl.minimum(127, tl.maximum(-127, lower + round_up.to(tl.int32)))
    tl.store(q + offsets, codes.to(tl.int8), mask=valid)
    tl.store(scales + scale_offsets, scale, mask=channel_valid)


@triton.jit
def _quantize_kv_kernel(
    K, V, QK, QV, SK, SV,
    TOKENS: tl.constexpr, CHANNELS: tl.constexpr, GROUP: tl.constexpr,
    BLOCK_D: tl.constexpr, WIDE_OFFSETS: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE_OFFSETS:
        pid = pid.to(tl.int64)
    groups = tl.cdiv(TOKENS, GROUP)
    tiles_d = tl.cdiv(CHANNELS, BLOCK_D)
    batch_head = pid // (groups * tiles_d)
    group = (pid // tiles_d) % groups
    channels = (pid % tiles_d) * BLOCK_D + tl.arange(0, BLOCK_D)
    group_lanes = tl.arange(0, triton.next_power_of_2(GROUP))
    tokens = group * GROUP + group_lanes
    offsets = (batch_head * TOKENS + tokens[:, None]) * CHANNELS + channels[None, :]
    channel_valid = channels < CHANNELS
    valid = ((group_lanes < GROUP) & (tokens < TOKENS))[:, None] & channel_valid[None, :]
    scale_offsets = (batch_head * groups + group) * CHANNELS + channels

    _quantize_tile(K, QK, SK, offsets, valid, scale_offsets, channel_valid)
    _quantize_tile(V, QV, SV, offsets, valid, scale_offsets, channel_valid)


def quantize_kv(k: torch.Tensor, v: torch.Tensor, group_size: int = 32):
    """Return (quantized K, quantized V, K scales, V scales).

    Inputs are finite FP16 tensors with shape [batch, kv_heads, tokens, head_dim]
    on the same device. Groups cover consecutive tokens independently for each
    batch, head and channel. The final group may contain fewer than group_size
    tokens. Supported group sizes range from 1 to 64. The INT8 outputs retain
    the input shape. Each FP32 scale tensor has
    shape [batch, kv_heads, ceil(tokens / group_size), head_dim]. The scale is
    max(abs(group)) / 127, or 1 for a zero group. Decode by multiplying each
    signed code by its group's scale.
    """
    if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
        raise TypeError("k and v must be PyTorch tensors")
    if k.dtype != torch.float16 or v.dtype != torch.float16:
        raise TypeError("k and v must have dtype torch.float16")
    if k.layout != torch.strided or v.layout != torch.strided:
        raise ValueError("k and v must use strided tensor layouts")
    if k.ndim != 4 or k.shape != v.shape:
        raise ValueError("k and v must have matching [batch, kv_heads, tokens, head_dim] shapes")
    if k.device != v.device:
        raise ValueError("k and v must be on the same device")
    if type(group_size) is not int or not 1 <= group_size <= 64:
        raise ValueError("group_size must be an integer from 1 to 64")
    if k.device.type not in ("cuda", "mps") and not (
        k.device.type == "cpu" and os.environ.get("TRITON_INTERPRET") == "1"
    ):
        raise ValueError("Use CUDA, MPS, or CPU with TRITON_INTERPRET=1")

    batch, heads, tokens, channels = k.shape
    groups = triton.cdiv(tokens, group_size)
    qk = torch.empty(k.shape, dtype=torch.int8, device=k.device)
    qv = torch.empty_like(qk)
    sk = torch.empty((batch, heads, groups, channels), dtype=torch.float32, device=k.device)
    sv = torch.empty_like(sk)
    if k.numel():
        block_d = min(32, triton.next_power_of_2(channels))
        grid = (batch * heads * groups * triton.cdiv(channels, block_d),)
        launch(
            _quantize_kv_kernel, grid, k.contiguous(), v.contiguous(), qk, qv, sk, sv,
            TOKENS=tokens, CHANNELS=channels, GROUP=group_size, BLOCK_D=block_d,
            WIDE_OFFSETS=k.numel() > 2**31 - 1, num_warps=4,
        )
    return qk, qv, sk, sv

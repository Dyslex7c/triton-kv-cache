"""Single-token scaled dot-product attention over a group-quantized KV cache."""

import os

import torch
import triton
import triton.language as tl

from triton_runner import launch
from fp8_cache import _from_e4m3fn, check_scale


@triton.jit
def _decode_kernel(
    Q, K, V, SK, SV, Out, Logits, LSE,
    H_Q: tl.constexpr, H_KV: tl.constexpr, T: tl.constexpr, D: tl.constexpr,
    G: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
    SM_SCALE: tl.constexpr, INT8: tl.constexpr, GROUP_TILE: tl.constexpr,
    FACTORED: tl.constexpr, DEBUG: tl.constexpr, WIDE: tl.constexpr, FP8: tl.constexpr = False,
):
    # Each program owns one query head and streams its KV head in token order.
    row = tl.program_id(0)
    if WIDE:
        row = row.to(tl.int64)
    kv_row = (row // H_Q) * H_KV + (row % H_Q) // (H_Q // H_KV)
    d = tl.arange(0, BLOCK_D)
    lanes = tl.arange(0, BLOCK_T)
    q = tl.load(Q + row * D + d, mask=d < D, other=0).to(tl.float32)
    if FP8:
        q = q * tl.load(SK)
        v_scale = tl.load(SV)
    m = tl.full((), -float("inf"), tl.float32)
    total = tl.full((), 0, tl.float32)
    acc = tl.full((BLOCK_D,), 0, tl.float32)

    if GROUP_TILE:
        # No tile straddles a scale boundary, including a partial final group.
        subtiles: tl.constexpr = ((G + BLOCK_T - 1) // BLOCK_T)
        num_tiles: tl.constexpr = (T // G) * subtiles + ((T % G + BLOCK_T - 1) // BLOCK_T)
    else:
        num_tiles: tl.constexpr = ((T + BLOCK_T - 1) // BLOCK_T)

    for tile in range(num_tiles):
        if WIDE:
            tile_index = tl.cast(tile, tl.int64)
        else:
            tile_index = tile
        if GROUP_TILE:
            group = tile_index // subtiles
            lane_in_group = (tile_index % subtiles) * BLOCK_T + lanes
            tokens = group * G + lane_in_group
            valid_t = (lane_in_group < G) & (tokens < T)
        else:
            tokens = tile_index * BLOCK_T + lanes
            valid_t = tokens < T

        offsets = kv_row * (T * D) + tokens[:, None] * D + d[None, :]
        valid = valid_t[:, None] & (d < D)[None, :]
        key_codes = tl.load(K + offsets, mask=valid, other=0)
        value_codes = tl.load(V + offsets, mask=valid, other=0)
        if FP8:
            keys = _from_e4m3fn(key_codes)
            values = _from_e4m3fn(value_codes)
        else:
            keys = key_codes.to(tl.float32)
            values = value_codes.to(tl.float32)
        if INT8:
            if GROUP_TILE:
                # One scale vector applies to every valid token in this tile.
                scale_d = (kv_row * ((T + G - 1) // G) + group) * D + d
                sk_d = tl.load(SK + scale_d, mask=d < D, other=0)
                sv_d = tl.load(SV + scale_d, mask=d < D, other=0)
                if not FACTORED:
                    keys = keys * sk_d[None, :]
                    values = values * sv_d[None, :]
            else:
                scale_base = kv_row * (((T + G - 1) // G) * D)
                scale_td = scale_base + (tokens // G)[:, None] * D + d[None, :]
                sk = tl.load(SK + scale_td, mask=valid, other=0)
                sv = tl.load(SV + scale_td, mask=valid, other=0)
                keys = keys * sk
                values = values * sv

        if FACTORED:
            scores = tl.sum(keys * (q * sk_d)[None, :], axis=1) * SM_SCALE
        else:
            scores = tl.sum(keys * q[None, :], axis=1) * SM_SCALE
        scores = tl.where(valid_t, scores, -float("inf"))
        if DEBUG:
            tl.store(Logits + row * T + tokens, scores, mask=valid_t)

        # Rescale all previous tiles when the running maximum changes.
        next_m = tl.maximum(m, tl.max(scores, axis=0))
        old_factor = tl.exp(m - next_m)
        p = tl.exp(scores - next_m)
        total = total * old_factor + tl.sum(p, axis=0)
        contribution = tl.sum(p[:, None] * values, axis=0)
        if FACTORED:
            contribution = contribution * sv_d
        acc = acc * old_factor + contribution
        m = next_m

    result = acc / total
    if FP8:
        result = result * v_scale
    tl.store(Out + row * D + d, result, mask=d < D)
    if DEBUG:
        tl.store(LSE + row, m + tl.log(total))


def _decode(q, k, v, sk, sv, group_size, block_t, scale_layout, debug, out, num_warps, fp8=False):
    int8_cache = sk is not None and not fp8
    tensors = (q, k, v, sk, sv) if int8_cache or fp8 else (q, k, v)
    if any(not isinstance(t, torch.Tensor) or t.layout != torch.strided for t in tensors):
        raise TypeError("Expected strided PyTorch tensors")
    if q.ndim != 3 or k.ndim != 4 or k.shape != v.shape:
        raise ValueError("Expected query [B,Hq,D] and matching K and V [B,Hkv,T,D]")
    batch, hq, d = q.shape
    bk, hkv, t, dk = k.shape
    if (bk, dk) != (batch, d) or min(hq, hkv, t, d) < 1 or hq % hkv:
        raise ValueError("Query and cache require matching B,D, positive Hq,Hkv,T,D and Hq divisible by Hkv")
    if type(group_size) is not int or not 1 <= group_size <= 64:
        raise ValueError("group_size must be an integer from 1 to 64")
    if scale_layout not in ("group", "gather", "factored"):
        raise ValueError("scale_layout must be 'group', 'gather', or 'factored'")
    if type(block_t) is not int or block_t not in (1, 2, 4, 8, 16, 32, 64, 128):
        raise ValueError("block_t must be a power of two between 1 and 128")
    if num_warps not in (1, 2, 4, 8) or type(num_warps) is not int:
        raise ValueError("num_warps must be one of 1, 2, 4, 8")
    if any(tensor.device != q.device for tensor in tensors):
        raise ValueError("All inputs must be on the same device")
    if q.device.type not in ("mps", "cuda") and not (
        q.device.type == "cpu" and os.environ.get("TRITON_INTERPRET") == "1"
    ):
        raise ValueError("Use MPS, CUDA, or CPU with TRITON_INTERPRET=1")
    if any(not tensor.is_contiguous() for tensor in tensors[1:]):
        raise ValueError("KV cache tensors and scales must be contiguous")
    dtype = torch.uint8 if fp8 else (torch.int8 if int8_cache else torch.float16)
    if q.dtype != torch.float16 or k.dtype != dtype or v.dtype != dtype:
        raise TypeError(f"Expected FP16 queries and {dtype} K and V")
    if int8_cache:
        scale_shape = (batch, hkv, triton.cdiv(t, group_size), d)
        if sk.shape != scale_shape or sv.shape != scale_shape:
            raise ValueError(f"Expected K and V scales of shape {scale_shape}")
        if sk.dtype != torch.float32 or sv.dtype != torch.float32:
            raise TypeError("K and V scales must have dtype torch.float32")
    if fp8:
        check_scale(sk, q.device)
        check_scale(sv, q.device)
    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    elif (out.shape != q.shape or out.dtype != q.dtype or out.device != q.device
          or not out.is_contiguous()):
        raise ValueError("out must be contiguous with the query's shape, dtype and device")

    # In production the diagnostic stores compile out. Reuse pointer arguments
    # so the normal call allocates only the returned [B,Hq,D] output.
    logits = torch.empty((batch, hq, t), device=q.device, dtype=torch.float32) if debug else out
    lse = torch.empty((batch, hq), device=q.device, dtype=torch.float32) if debug else out
    if batch:
        launch(
            _decode_kernel, (batch * hq,), q.contiguous(), k, v,
            sk if sk is not None else k, sv if sv is not None else v, out, logits, lse,
            H_Q=hq, H_KV=hkv, T=t, D=d, G=group_size, BLOCK_T=block_t,
            BLOCK_D=triton.next_power_of_2(d), SM_SCALE=d ** -0.5, INT8=int8_cache,
            GROUP_TILE=int8_cache and scale_layout != "gather",
            FACTORED=scale_layout == "factored", DEBUG=debug, FP8=fp8,
            WIDE=max(q.numel(), k.numel(), batch * hq * t) > 2**31 - 1,
            num_warps=num_warps,
        )
    return (out, logits, lse) if debug else out


def fused_attention(q, qk, qv, sk, sv, group_size=32, *, block_t=32,
                    scale_layout="gather", debug=False, out=None, num_warps=4):
    """Decode a single FP16 query [B,Hq,D] against a packed INT8 KV cache.

    Supply the four contiguous outputs of quantize_kv in order. The cache must
    include exactly the visible tokens, with Hq/Hkv adjacent queries sharing
    a KV head. All inputs must be finite. The query may be strided. The
    optional output buffer must be contiguous and independent of the cache.
    The gather layout indexes scales per token. The group layout broadcasts
    each group's scales across a tile. The factored layout scales the query
    before the dot product and scales the tile's weighted sum of value codes.
    With debug=True, also return FP32 scaled logits [B,Hq,T] and their natural
    log-sum-exp [B,Hq] for validating probabilities.
    """
    if sk is None or sv is None:
        raise TypeError("An INT8 cache requires both K and V scale tensors")
    return _decode(q, qk, qv, sk, sv, group_size, block_t, scale_layout, debug, out, num_warps)


def fp16_attention(q, k, v, *, block_t=32, out=None, num_warps=4):
    """Use the same online softmax and work distribution with contiguous FP16 K/V."""
    return _decode(q, k, v, None, None, 1, block_t, "gather", False, out, num_warps)


def fp8_attention(q, qk, qv, sk, sv, *, block_t=32, out=None, num_warps=4):
    """Single-token GQA over E4M3FN byte caches with per-layer static K and V scales.

    Supply separate positive finite FP32 scalars sk, sv, as used by encode_fp8.
    The decoder reads the contiguous uint8 caches directly and returns FP16.
    """
    return _decode(q, qk, qv, sk, sv, 1, block_t, "gather", False, out, num_warps, fp8=True)

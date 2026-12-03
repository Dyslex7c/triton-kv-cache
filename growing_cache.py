"""A single-layer, contiguous KV cache for standalone autoregressive decoding."""

import torch

from fp8_cache import check_scale, encode_fp8
from fused_attention import fp16_attention, fp8_attention, fused_attention
from quantize_kv import quantize_kv


class GrowingKVCache:
    """Store one layer of FP16, scalar-scaled E4M3FN FP8 or groupwise INT8 K/V.

    Prefill accepts [B,Hkv,T,D]. Append accepts one [B,Hkv,1,D] token pair.
    Each append creates contiguous tensors for the existing Triton kernels and
    copies the encoded prefix. INT8 re-encodes only the current token group.
    """

    def __init__(self, mode, *, group_size=32, scales=None):
        if mode not in ("fp16", "fp8", "int8"):
            raise ValueError("Choose fp16, fp8 or int8")
        if type(group_size) is not int or not 1 <= group_size <= 64:
            raise ValueError("group_size must be an integer from 1 to 64")
        if mode == "fp8":
            if scales is None or len(scales) != 2 or not all(isinstance(s, torch.Tensor) for s in scales):
                raise ValueError("FP8 requires two calibrated FP32 tensor scales")
            for scale in scales:
                check_scale(scale, scales[0].device)
            if not all(bool(torch.isfinite(s).all() & (s > 0).all()) for s in scales):
                raise ValueError("FP8 requires positive finite scales")
        elif scales is not None:
            raise ValueError("Supply static scales only for FP8")
        self.mode = mode
        self.group_size = group_size
        # Clone even scalar views so each scale owns its buffer for Metal dispatch.
        self._scales = tuple(s.detach().clone() for s in scales) if scales is not None else ()
        self._packed = ()
        self._tail = ()

    @property
    def length(self):
        return self._packed[0].shape[2] if self._packed else 0

    def _check_inputs(self, k, v):
        if not all(isinstance(x, torch.Tensor) and x.layout == torch.strided
                   and x.dtype == torch.float16 for x in (k, v)):
            raise TypeError("k and v must be strided FP16 tensors")
        if k.ndim != 4 or v.shape != k.shape or v.device != k.device or min(k.shape) < 1:
            raise ValueError("Expected matching, nonempty [B,Hkv,T,D] on one device")
        if self._scales and self._scales[0].device != k.device:
            raise ValueError("FP8 scales and cache must be on the same device")

    @torch.no_grad()
    def prefill(self, k, v):
        """Initialize an empty cache from a prompt, taking ownership of its stored values."""
        self._check_inputs(k, v)
        if self._packed:
            raise ValueError("Prefill requires an empty cache")
        tail = ()
        if self.mode == "int8":
            packed = quantize_kv(k, v, self.group_size)
            n = k.shape[2] % self.group_size
            if n:
                # A contiguous slice can still own the entire input storage. Clone the tail.
                tail = tuple(x[:, :, -n:].clone(memory_format=torch.contiguous_format) for x in (k, v))
        elif self.mode == "fp8":
            packed = tuple(encode_fp8(x, s) for x, s in zip((k, v), self._scales))
        else:
            packed = tuple(x.clone(memory_format=torch.contiguous_format) for x in (k, v))
        self._packed, self._tail = packed, tail

    @torch.no_grad()
    def append(self, k, v):
        """Append one token per sequence. Completed INT8 groups keep their original codes and scales."""
        self._check_inputs(k, v)
        if k.shape[2] != 1:
            raise ValueError("Append requires exactly one K/V token per sequence")
        if not self._packed:
            return self.prefill(k, v)
        first = self._packed[0]
        if first.shape[:2] != k.shape[:2] or first.shape[3] != k.shape[3] or first.device != k.device:
            raise ValueError("Batch, KV heads, width and device must match the existing cache")
        tail = ()
        if self.mode == "int8":
            if self._tail:
                live = tuple(torch.cat((old, new), 2) for old, new in zip(self._tail, (k, v)))
            else:
                live = tuple(x.clone(memory_format=torch.contiguous_format) for x in (k, v))
            codes = quantize_kv(*live, self.group_size)
            closed_groups = self.length // self.group_size
            closed_tokens = closed_groups * self.group_size
            cuts = (closed_tokens, closed_tokens, closed_groups, closed_groups)
            packed = tuple(torch.cat((old[:, :, :cut], new), 2) if cut else new
                           for old, new, cut in zip(self._packed, codes, cuts))
            if live[0].shape[2] < self.group_size:
                tail = live
        else:
            new = (k, v)
            if self.mode == "fp8":
                new = tuple(encode_fp8(x, s) for x, s in zip(new, self._scales))
            packed = tuple(torch.cat((old, x), 2) for old, x in zip(self._packed, new))
        self._packed, self._tail = packed, tail

    def decode(self, query):
        """Attend one [B,Hq,D] FP16 query to all visible tokens, including the latest append."""
        if not self._packed:
            raise ValueError("Decode requires at least one cached token")
        if self.mode == "int8":
            return fused_attention(query, *self._packed, group_size=self.group_size)
        if self.mode == "fp8":
            return fp8_attention(query, *self._packed, *self._scales)
        return fp16_attention(query, *self._packed)

    def storage_bytes(self):
        """Persistent tensor bytes after append, excluding allocator overhead and transient copies."""
        sizes = {
            "payload": sum(x.nbytes for x in self._packed[:2]),
            "scales": sum(x.nbytes for x in (*self._packed[2:], *self._scales)),
            "live_fp16_tail": sum(x.nbytes for x in self._tail),
        }
        return {**sizes, "total": sum(sizes.values())}

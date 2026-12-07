"""Launch Triton kernels using their normal runtime or the local MPS shader runtime."""

import hashlib
import os
import threading
from functools import lru_cache
from pathlib import Path

import torch
import triton


_POINTER_TYPES = {torch.float16: "*fp16", torch.float32: "*fp32",
                  torch.int8: "*i8", torch.uint8: "*u8"}
_compiler_lock = threading.Lock()


@lru_cache(maxsize=256)
def _metal_kernel(kernel, pointer_types, constants, num_warps):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    constexprs = dict(constants)
    signature = dict(zip(kernel.arg_names[:len(pointer_types)], pointer_types, strict=True))
    signature.update(dict.fromkeys(constexprs, "constexpr"))
    source = ASTSource(kernel, signature=signature, constexprs=constexprs)
    target = GPUTarget("mps", "apple_m", 32)

    # The plugin can emit MSL without Xcode's offline compiler. Isolate its
    # source-only artifacts from normal Triton launches that need a metallib.
    with _compiler_lock, triton.knobs.cache.scope():
        triton.knobs.cache.dir = str(Path(triton.knobs.cache.dir) / "kvqt-metal-source")
        previous = os.environ.get("TRITON_MSL_NO_COMPILE")
        os.environ["TRITON_MSL_NO_COMPILE"] = "1"
        try:
            compiled = triton.compile(source, target=target, options={"num_warps": num_warps})
        finally:
            if previous is None:
                del os.environ["TRITON_MSL_NO_COMPILE"]
            else:
                os.environ["TRITON_MSL_NO_COMPILE"] = previous
        shader = compiled.asm["msl"]
        entry = getattr(torch.mps.compile_shader(shader), compiled.name)
    return entry, compiled.metadata.num_warps * target.warp_size, {
        "kernel": compiled.name,
        "generated_msl_sha256": hashlib.sha256(shader.encode()).hexdigest(),
    }


def launch(kernel, grid, *tensors, num_warps=4, **constants):
    """Enqueue a 1-D grid. Tensor pointers precede scalar constexpr arguments."""
    if tensors[0].device.type != "mps":
        kernel[grid](*tensors, **constants, num_warps=num_warps)
        return
    (programs,) = grid
    types = tuple(_POINTER_TYPES[t.dtype] for t in tensors)
    entry, width, info = _metal_kernel(kernel, types, tuple(constants.items()), num_warps)
    entry(*tensors, threads=programs * width, group_size=width)
    return info.copy()

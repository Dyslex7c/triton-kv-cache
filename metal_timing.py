"""Time a single warmed dispatch using Metal command-buffer GPU timestamps."""

import ctypes
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


class MetalTimer:
    def __init__(self):
        package = Path(torch.__file__).resolve().parent
        with TemporaryDirectory() as build:
            library = Path(build) / "metal_timing.dylib"
            subprocess.run([
                "clang++", "-std=c++17", "-fobjc-arc", "-dynamiclib",
                str(Path(__file__).with_suffix(".mm")),
                "-I", str(package / "include/torch/csrc/api/include"),
                "-I", str(package / "include"), "-L", str(package / "lib"),
                f"-Wl,-rpath,{package / 'lib'}", "-ltorch_cpu", "-framework", "Metal",
                "-framework", "Foundation", "-o", str(library),
            ], check=True)
            self._lib = ctypes.CDLL(str(library))
        self._lib.retain_current_buffer.restype = ctypes.c_void_p
        self._lib.elapsed_us_and_release.argtypes = [ctypes.c_void_p]
        self._lib.elapsed_us_and_release.restype = ctypes.c_double

    def measure(self, fn):
        torch.mps.synchronize()
        before = self._lib.retain_current_buffer()
        try:
            fn()
            after = self._lib.retain_current_buffer()
            try:
                if after != before:
                    raise RuntimeError("Dispatch crossed Metal command buffers")
            finally:
                self._lib.elapsed_us_and_release(after)
        finally:
            torch.mps.synchronize()
            us = self._lib.elapsed_us_and_release(before)
        if us <= 0:
            raise RuntimeError("Metal returned no completed GPU interval")
        return us

"""Compile a Triton kernel to MSL and execute it with PyTorch on Apple Silicon."""

import argparse
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
import triton
import triton.language as tl

from triton_runner import launch


@triton.jit
def add_one(x, out, n: tl.constexpr, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    values = tl.load(x + offsets, mask=offsets < n, other=0)
    tl.store(out + offsets, values + 1, mask=offsets < n)


def run():
    if not torch.backends.mps.is_available():
        raise RuntimeError("The smoke check requires access to the Apple GPU.")
    n = 513  # Exercise a masked tail.
    block = 128
    values = torch.arange(n, dtype=torch.float16, device="mps")
    actual = torch.full_like(values, float("nan"))
    compiled = launch(add_one, (triton.cdiv(n, block),), values, actual, n=n, block=block)
    expected = torch.arange(1, n + 1, dtype=torch.float16)
    observed = actual.cpu()
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    return {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": torch.backends.mps.get_name(),
        "execution": "Triton AST to MSL via nbx-triton-apple, compiled and dispatched via torch.mps.compile_shader",
        "triton_interpreter": False,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "triton": version("triton"),
        "nbx_triton_apple": version("nbx-triton-apple"),
        **compiled,
        "dtype": str(actual.dtype),
        "verified_elements": n,
        "max_absolute_error": (observed - expected).abs().max().item(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/local-triton.json"))
    output = parser.parse_args().output
    report = run()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {report['verified_elements']} FP16 results on {report['device']} ({output})")

"""Small correctness exercises following Triton's first three official tutorials.

https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html
https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
"""

from run_events import emit

import argparse
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

from triton_runner import launch


@triton.jit
def vector_add_kernel(a, b, out, LENGTH: tl.constexpr, TILE: tl.constexpr):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = index < LENGTH
    left = tl.load(a + index, mask=valid, other=0)
    right = tl.load(b + index, mask=valid, other=0)
    tl.store(out + index, left + right, mask=valid)


@triton.jit
def softmax_kernel(x, out, WIDTH: tl.constexpr, TILE: tl.constexpr):
    row_start = tl.program_id(0) * WIDTH
    col = tl.arange(0, TILE)
    # Padding must contribute neither a row maximum nor probability mass.
    row = tl.load(x + row_start + col, mask=col < WIDTH, other=-float("inf"))
    weights = tl.exp(row - tl.max(row, axis=0))
    tl.store(out + row_start + col, weights / tl.sum(weights, axis=0), mask=col < WIDTH)


@triton.jit
def matmul_kernel(a, b, out, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr):
    tile_id = tl.program_id(0)
    tiles_across = tl.cdiv(N, TILE)
    row = (tile_id // tiles_across) * TILE + tl.arange(0, TILE)
    col = (tile_id % tiles_across) * TILE + tl.arange(0, TILE)
    accum = tl.full((TILE, TILE), 0.0, tl.float32)
    # Each program owns one output tile and reduces along the shared dimension.
    for k_block in range(tl.cdiv(K, TILE)):
        k = k_block * TILE + tl.arange(0, TILE)
        left = tl.load(a + row[:, None] * K + k[None, :],
                       mask=(row[:, None] < M) & (k[None, :] < K), other=0)
        right = tl.load(b + k[:, None] * N + col[None, :],
                        mask=(k[:, None] < K) & (col[None, :] < N), other=0)
        accum = tl.dot(left, right, accum)
    tl.store(out + row[:, None] * N + col[None, :], accum,
             mask=(row[:, None] < M) & (col[None, :] < N))


def compare(actual, expected, *, atol, rtol):
    observed = actual.cpu()
    torch.testing.assert_close(observed, expected, atol=atol, rtol=rtol)
    return {
        "output_shape": list(observed.shape),
        "output_dtype": str(observed.dtype),
        "max_abs_error": (observed.float() - expected.float()).abs().max().item(),
        "atol": atol,
        "rtol": rtol,
    }


def vector_add(device, rng):
    cases = []
    tile = 128
    for length in (128, 259):
        a = torch.randn(length, generator=rng).half()
        b = torch.randn(length, generator=rng).half()
        out = torch.full_like(a, float("nan"), device=device)
        launch(vector_add_kernel, (triton.cdiv(length, tile),), a.to(device), b.to(device),
               out, LENGTH=length, TILE=tile, num_warps=4)
        cases.append(compare(out, a + b, atol=0, rtol=0))
    return cases


def softmax(device, rng):
    cases = []
    for width in (32, 53):
        scores = torch.randn(3, width, generator=rng)
        scores[0] += 1000
        scores[1] -= 1000
        scores[2].fill_(5)  # A constant row has uniform probabilities.
        out = torch.full_like(scores, float("nan"), device=device)
        launch(softmax_kernel, (scores.shape[0],), scores.to(device), out,
               WIDTH=width, TILE=triton.next_power_of_2(width), num_warps=4)
        cases.append(compare(out, torch.softmax(scores, dim=1), atol=1e-6, rtol=1e-5))
    return cases


def matmul(device, rng):
    cases = []
    tile = 16
    for m, k, n in ((16, 16, 16), (19, 35, 23)):
        a = torch.randn(m, k, generator=rng).half()
        b = torch.randn(k, n, generator=rng).half()
        out = torch.full((m, n), float("nan"), dtype=torch.float32, device=device)
        grid = (triton.cdiv(m, tile) * triton.cdiv(n, tile),)
        launch(matmul_kernel, grid, a.to(device), b.to(device), out,
               M=m, K=k, N=n, TILE=tile, num_warps=4)
        case = compare(out, a.float() @ b.float(), atol=2e-3, rtol=1e-3)
        cases.append({"input_shapes": [list(a.shape), list(b.shape)], **case})
    return cases


def main():
    lessons = {"vector-add": vector_add, "softmax": softmax, "matmul": matmul}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lesson", nargs="?", choices=["all", *lessons], default="all")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--output", type=Path, help="Save the checked results as JSON")
    args = parser.parse_args()
    interpreting = os.environ.get("TRITON_INTERPRET") == "1"
    device = args.device
    if device is None:
        if interpreting:
            device = "cpu"
        elif torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            parser.error("No GPU is available. For CPU checks, set TRITON_INTERPRET=1.")
    if (device == "cpu") != interpreting:
        parser.error("CPU checks require TRITON_INTERPRET=1. GPU checks require it to be unset.")
    selected = lessons if args.lesson == "all" else {args.lesson: lessons[args.lesson]}
    report = {"device": device, "interpreter": interpreting, "seed": 42, "lessons": {}}
    for name, run in selected.items():
        emit("phase", "Checking Triton tutorial", lesson=name)
        report["lessons"][name] = run(device, torch.Generator().manual_seed(42))
    content = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()

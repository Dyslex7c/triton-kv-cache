"""Verify the CUDA stack and the vLLM HTTP server independently."""

import argparse
import json
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def gpu_report():
    import torch
    import triton
    from importlib.util import find_spec

    vllm_version = None
    if find_spec("vllm") is not None:
        import vllm
        vllm_version = vllm.__version__

    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("PyTorch requires an available NVIDIA CUDA device.")

    # The JIT resolves language operations through the kernel's module globals.
    global tl
    import triton.language as tl

    @triton.jit
    def add_one_kernel(x, y, n, block: tl.constexpr):
        offsets = tl.program_id(0) * block + tl.arange(0, block)
        values = tl.load(x + offsets, mask=offsets < n, other=0)
        tl.store(y + offsets, values + 1, mask=offsets < n)

    # An uneven size exercises both full blocks and a masked tail.
    values = torch.arange(513, device="cuda", dtype=torch.float16)
    expected = values + 1
    actual = torch.full_like(values, float("nan"))
    add_one_kernel[(triton.cdiv(values.numel(), 256),)](
        values, actual, values.numel(), block=256
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(expected.cpu(), torch.arange(1, 514, dtype=torch.float16),
                               rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    device = torch.cuda.get_device_properties(values.device)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "vllm": vllm_version,
        "torch_cuda_build": torch.version.cuda,
        "gpu": device.name,
        "compute_capability": [device.major, device.minor],
        "total_memory_bytes": device.total_memory,
        "visible_gpu_count": torch.cuda.device_count(),
        "kernel": "fp16_add_one",
        "verified_elements": values.numel(),
        "max_absolute_error": (actual - expected).abs().max().item(),
    }


def metal_report():
    import mlx.core as mx
    import torch
    from vllm.platforms import current_platform
    from vllm_metal.platform import MetalPlatform

    if not torch.backends.mps.is_available() or not isinstance(current_platform, MetalPlatform):
        raise RuntimeError("The local check requires both PyTorch MPS and vLLM Metal.")
    x = torch.tensor([[1, 2], [3, 4]], dtype=torch.float16, device="mps")
    result = (x @ x).cpu()
    torch.testing.assert_close(result, torch.tensor([[7, 10], [15, 22]], dtype=torch.float16))
    if mx.default_device() != mx.Device(mx.gpu):
        raise RuntimeError(f"Unexpected MLX device: {mx.default_device()}")
    device = mx.device_info()
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: version(name) for name in ("torch", "vllm", "vllm-metal", "mlx")},
        "pytorch_fp16_matmul_on_mps": result.tolist(),
        "vllm_platform": type(current_platform).__name__,
        "mlx_device": str(mx.default_device()), "device_name": device["device_name"],
        "unified_memory_bytes": device["memory_size"],
    }


def request_json(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)
    except HTTPError as exc:
        message = exc.read().decode(errors="replace")
        raise RuntimeError(f"{request.method if hasattr(request, 'method') else request.get_method()} {url} returned HTTP {exc.code}: {message}") from exc


def serve_report(base_url, model):
    api = base_url.rstrip("/") + "/v1"
    models = request_json(api + "/models")
    model_ids = [entry["id"] for entry in models["data"]]
    if model not in model_ids:
        raise RuntimeError(f"Expected model {model!r}, server listed {model_ids!r}")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "What is the capital of France? Answer with one word."}],
        "temperature": 0,
        "max_tokens": 16,
    }
    response = request_json(api + "/chat/completions", payload)
    answer = response["choices"][0]["message"]["content"]
    if (response["model"] != model or response["usage"]["completion_tokens"] < 1
            or not isinstance(answer, str) or not re.search(r"\bParis\b", answer, re.I)):
        raise RuntimeError(f"Unexpected completion from {model!r}: {response!r}")
    return {"api_url": api, "model_ids": model_ids, "request": payload, "response": response}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gpu = commands.add_parser("gpu", help="Execute and compare FP16 PyTorch and Triton CUDA operations")
    metal = commands.add_parser("metal", help="Check the local PyTorch and vLLM Metal stack")
    serve = commands.add_parser("serve", help="Exercise the served model over HTTP")
    for command in (gpu, metal, serve):
        command.add_argument("--output", type=Path, required=True, help="Destination JSON file")
    serve.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    serve.add_argument("--base-url", default="http://127.0.0.1:8000", help="Origin of the vLLM server")
    args = parser.parse_args()

    if args.command == "serve":
        report = serve_report(args.base_url, args.model)
    else:
        report = metal_report() if args.command == "metal" else gpu_report()
    report["verified_at_utc"] = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{args.command} smoke check passed ({args.output})")


if __name__ == "__main__":
    main()

"""Prepare an unquantized FP16 copy of the pinned Qwen checkpoint for vLLM."""

from run_events import emit

import hashlib
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file


ROOT = Path(__file__).resolve().parent
REPO = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SOURCE_SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
CACHE = ROOT / ".models" / "hub"
OUTPUT = ROOT / ".models" / "qwen-fp16"
FILES_TO_COPY = (
    "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json",
    "generation_config.json",
)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    snapshot = CACHE / "models--Qwen--Qwen2.5-1.5B-Instruct" / "snapshots" / REVISION
    required = ["config.json", "model.safetensors", *FILES_TO_COPY]
    if not all((snapshot / name).is_file() for name in required):
        emit("phase", "Downloading checkpoint snapshot")
        from huggingface_hub import snapshot_download

        snapshot = Path(snapshot_download(
            REPO, revision=REVISION, cache_dir=CACHE, allow_patterns=required,
        ))
    source = snapshot / "model.safetensors"
    emit("phase", "Verifying source weights")
    if sha256(source) != SOURCE_SHA256:
        raise ValueError("Source weights do not match the pinned checkpoint.")

    config = json.loads((snapshot / "config.json").read_text())
    if config.get("quantization_config") or config.get("torch_dtype") != "bfloat16":
        raise ValueError("Expected an unquantized BF16 source checkpoint.")
    config["torch_dtype"] = "float16"

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as temporary:
        staging = Path(temporary)
        weights = staging / "model.safetensors"
        shapes = {}
        converted = {}
        emit("phase", "Converting weights to FP16")
        with safe_open(source, framework="pt", device="cpu") as checkpoint:
            for name in checkpoint.keys():
                tensor = checkpoint.get_tensor(name)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(f"Unexpected source dtype for {name}: {tensor.dtype}")
                shapes[name] = list(tensor.shape)
                converted[name] = tensor.to(torch.float16)
            save_file(converted, weights, metadata={"format": "pt"})
        del converted, tensor

        with (
            safe_open(weights, framework="pt", device="cpu") as checkpoint,
            safe_open(source, framework="pt", device="cpu") as original,
        ):
            if set(checkpoint.keys()) != set(shapes):
                raise ValueError("Tensor names changed during conversion.")
            for name, shape in shapes.items():
                header = checkpoint.get_slice(name)
                if header.get_dtype() != "F16" or header.get_shape() != shape:
                    raise ValueError(f"Wrong output dtype or shape for {name}")
                if not torch.equal(checkpoint.get_tensor(name), original.get_tensor(name).half()):
                    raise ValueError(f"Saved values differ from the FP16 cast for {name}")

        for name in FILES_TO_COPY:
            shutil.copyfile(snapshot / name, staging / name)
        (staging / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        count = sum(math.prod(shape) for shape in shapes.values())
        report = {
            "source_model": REPO, "source_revision": REVISION,
            "source_weights_sha256": SOURCE_SHA256, "source_weight_dtype": "BF16",
            "weights_sha256": sha256(weights), "weight_dtype": "F16",
            "weight_element_count": count, "weight_payload_bytes": 2 * count,
            "verified_tensor_count": len(shapes), "quantized": False,
            "verified_values": "every saved tensor equals the source cast to torch.float16",
            "torch_version": str(torch.__version__),
            "copied_files_sha256": {name: sha256(staging / name) for name in FILES_TO_COPY},
        }
        # Publish config last so a new directory becomes usable only with complete weights.
        for name in ("model.safetensors", *FILES_TO_COPY, "config.json"):
            (staging / name).replace(OUTPUT / name)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "model.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

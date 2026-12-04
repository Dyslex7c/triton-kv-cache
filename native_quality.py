"""Prepare a Qwen FP16 checkpoint with calibrated native FP8 KV scales and evaluate it."""
import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

BASE = Path(".models/qwen-fp16")
FP8 = Path(".models/qwen-calibrated-kv")
REPORT = Path("results/perplexity.json")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(report):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    weights = BASE / "model.safetensors"
    if digest(weights) != report["weights_sha256"] or digest(BASE/"tokenizer.json") != report["tokenizer_sha256"]:
        raise ValueError("Calibration checkpoint mismatch")
    pairs = report["calibration"]["layer_kv_scales_fp32"]
    config = json.loads((BASE/"config.json").read_text())
    if len(pairs) != config["num_hidden_layers"]:
        raise ValueError("Missing scale pairs")
    scales = {}
    for i, pair in enumerate(pairs):
        if len(pair) != 2 or not all(math.isfinite(v) and v > 0 for v in pair):
            raise ValueError("Invalid scale")
        for name, value in zip(("k_scale","v_scale"), pair):
            scales[f"model.layers.{i}.self_attn.attn.{name}"] = torch.tensor([value], dtype=torch.float32)
    config["quantization_config"] = dict(quant_method="compressed-tensors", format="dense", config_groups={},
        kv_cache_scheme=dict(type="float", num_bits=8, symmetric=True, strategy="tensor", dynamic=False))
    with tempfile.TemporaryDirectory(dir=BASE.parent) as tmp:
        stage = Path(tmp)/"model"
        stage.mkdir()
        for file in BASE.iterdir():
            if file.is_file() and file.name not in ("config.json","model.safetensors.index.json"):
                (stage/file.name).symlink_to(os.path.relpath(file.resolve(), FP8.resolve()))
        with safe_open(weights, framework="pt") as tensors:
            mapping = dict.fromkeys(tensors.keys(), weights.name)
        save_file(scales, stage/"kv-scales.safetensors", metadata={"format":"pt"})
        mapping.update(dict.fromkeys(scales,"kv-scales.safetensors"))
        (stage/"model.safetensors.index.json").write_text(json.dumps({"metadata":{}, "weight_map":mapping}))
        (stage/"config.json").write_text(json.dumps(config))
        if FP8.exists():
            if any(not (FP8/f.name).is_file() or digest(f) != digest(FP8/f.name) for f in stage.iterdir()):
                raise ValueError("Existing calibrated checkpoint differs from this calibration report")
        else:
            stage.rename(FP8)


def loaded_scales(model):
    return [[layer.self_attn.attn._k_scale.item(), layer.self_attn.attn._v_scale.item()]
            for layer in model.model.layers]


def evaluate(dtype, report, output):
    from vllm import LLM, SamplingParams
    fixture = Path(".models/wikitext/windows.json")
    if digest(fixture) != report["token_fixture_sha256"]:
        raise ValueError("WikiText fixture differs from standalone evaluation")
    model = FP8 if dtype == "fp8" else BASE
    if digest(model/"model.safetensors") != report["weights_sha256"] or digest(model/"tokenizer.json") != report["tokenizer_sha256"]:
        raise ValueError("Evaluation checkpoint differs from calibration")
    rows = json.loads(fixture.read_text())["test"]
    prefix = report["settings"]["prefix_tokens"]
    score = report["settings"]["scored_tokens_per_window"]
    llm = LLM(model=str(model), dtype="half", kv_cache_dtype=dtype,
              enable_prefix_caching=False, enforce_eager=True, max_model_len=prefix+score+1,
              enable_chunked_prefill=True, max_num_seqs=1, max_num_batched_tokens=1)
    observed = llm.apply_model(loaded_scales)
    if dtype=="fp8" and observed != [report["calibration"]["layer_kv_scales_fp32"]]:
        raise ValueError("Native engine did not load the calibrated scales")
    losses = []
    for row in rows:
        ids = row[:prefix+score]
        result, = llm.generate([{"prompt_token_ids":ids}], SamplingParams(max_tokens=1, prompt_logprobs=1), use_tqdm=False)
        losses.append(-sum(result.prompt_logprobs[i][ids[i]].logprob for i in range(prefix,len(ids))))
    count = len(rows)*score
    ppl = math.exp(sum(losses)/count)
    output.write_text(json.dumps(dict(dtype=dtype, scales=observed, scored_tokens=count, perplexity=ppl,
        delta_vs_standalone_fp16=ppl-report["results"]["fp16"]["perplexity"], per_window_nll=losses, fixture_sha256=digest(fixture)), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare","auto","fp8"))
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if args.action=="prepare":
        prepare(report)
    elif args.output:
        evaluate(args.action,report,args.output)
    else:
        parser.error("Specify --output")

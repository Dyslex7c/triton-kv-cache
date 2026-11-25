"""Summarize the measured M3 decode sweep and paired held-out perplexities."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


FORMATS = {"fp16": "FP16", "fp8": "FP8 E4M3FN", "int8": "Group-wise INT8"}
COLORS = {"fp16": "#28547A", "fp8": "#A84D1A", "int8": "#08766A"}
MARKERS = {"fp16": "o", "fp8": "^", "int8": "s"}


def compare(perf, quality, batch, context):
    if not quality["stock_fp16_parity"]["passed"]:
        raise ValueError("Stock FP16 parity check failed")
    reference = quality["results"]["fp16"]
    counts = np.array(reference["per_window_scored_tokens"])
    fp16_losses = np.array(reference["per_window_nll_sum_nats"])
    indices = np.random.default_rng(42).integers(len(counts), size=(10000, len(counts)))
    totals = counts[indices].sum(axis=1)
    resampled_fp16 = np.exp(fp16_losses[indices].sum(axis=1) / totals)
    shape = next(s for s in perf["shapes"] if (s["batch"], s["context_tokens"]) == (batch, context))
    rows = {}
    for variant in shape["variants"]:
        fmt = variant["cache_format"]
        if fmt in rows:
            raise ValueError("Expected one measured specialization per cache format")
        result = quality["results"][fmt]
        if not np.array_equal(counts, result["per_window_scored_tokens"]):
            raise ValueError("Mismatched window lengths in paired perplexity comparison")
        losses = np.array(result["per_window_nll_sum_nats"])
        resampled = np.exp(losses[indices].sum(axis=1) / totals) - resampled_fp16
        rows[fmt] = {
            "kv_bytes_per_layer": variant["cache_tensor_bytes"],
            "gpu_decode_ms": variant["gpu_command_buffer_us"]["median"] / 1000,
            "gpu_decode_iqr_ms": (np.percentile(variant["gpu_command_buffer_us"]["samples"],
                                                [25, 75]) / 1000).tolist(),
            "queued_layer_tokens_per_s": variant["equivalent_tokens_per_s"],
            "perplexity": result["perplexity"],
            "delta_perplexity": result["perplexity"] - reference["perplexity"],
            "delta_paired_95pct_interval": np.percentile(resampled, [2.5, 97.5]).tolist(),
        }
    if set(rows) != FORMATS.keys():
        raise ValueError("Expected measurements for all three cache formats")
    return rows


def draw(perf, quality, rows, batch, context, output):
    batches = sorted({s["batch"] for s in perf["shapes"]})
    fig = plt.figure(figsize=(11, 6.9), facecolor="white")
    fig.subplots_adjust(left=.088, right=.962, bottom=.085, top=.77, wspace=.22, hspace=.39)
    grid = fig.add_gridspec(2, len(batches), height_ratios=[1.52, 1])
    fig.text(.085, .938, "KV-cache precision on Apple M3", fontsize=22, weight="bold", color="#183349")
    fig.text(.085, .89, "Qwen2.5-1.5B-Instruct  •  Single-layer decode throughput by context length",
             fontsize=12, color="#405A6B")
    handles = []
    for i, current in enumerate(batches):
        ax = fig.add_subplot(grid[0, i])
        shapes = sorted((s for s in perf["shapes"] if s["batch"] == current), key=lambda s: s["context_tokens"])
        xs = [s["context_tokens"] for s in shapes]
        for fmt, label in FORMATS.items():
            variants = [next(v for v in s["variants"] if v["cache_format"] == fmt) for s in shapes]
            medians = [v["equivalent_tokens_per_s"] for v in variants]
            spans = np.array([np.percentile(v["equivalent_tokens_per_s_samples"], [25, 75]) for v in variants])
            line, = ax.plot(xs, medians, color=COLORS[fmt], marker=MARKERS[fmt], ms=5, lw=2, label=label)
            ax.fill_between(xs, spans[:, 0], spans[:, 1], color=COLORS[fmt], alpha=.13)
            if i == 0:
                handles.append(line)
        ax.set(xscale="log", yscale="log", ylim=(400, 170000), xlabel="Context tokens")
        ax.set_title(f"Batch {current}", fontsize=11, weight="bold", loc="left")
        ax.set_xticks(xs, [f"{x:,}" for x in xs], fontsize=9)
        ax.set_yticks([500, 2000, 10000, 50000, 100000])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/1000:g}k" if value >= 1000 else str(int(value))))
        ax.tick_params(length=0, labelsize=9)
        ax.minorticks_off()
        if i == 0:
            ax.set_ylabel("Layer tokens/s")
        else:
            ax.tick_params(labelleft=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#B9C6CD")
        ax.grid(axis="y", color="#DAE2E5", lw=.7)
        ax.set_axisbelow(True)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.08,.871),
               frameon=False, ncol=3, columnspacing=2, fontsize=10)

    ax = fig.add_subplot(grid[1, :])
    ax.set_axis_off()
    ax.text(0, .94, f"Batch {batch}  ·  {context:,}-token cache", fontsize=13, weight="bold",
            color="#183349", transform=ax.transAxes)
    labels = ["Cache format", "KV / layer", "GPU decode", "Layer tokens/s", "Perplexity", "Δ vs FP16"]
    cells = []
    for fmt, label in FORMATS.items():
        r = rows[fmt]
        mib = (f"{(r['kv_bytes_per_layer'] - 8) / 2**20:g} MiB + 8 B" if fmt == "fp8"
               else f"{r['kv_bytes_per_layer']/2**20:g} MiB")
        cells.append([label, mib, f"{r['gpu_decode_ms']:.3f} ms", f"{r['queued_layer_tokens_per_s']:,.0f}",
                      f"{r['perplexity']:.5f}", f"{r['delta_perplexity']:+.5f}" if fmt != "fp16" else "—"])
    table = ax.table(cellText=cells, colLabels=labels, loc="center", cellLoc="left", colLoc="left",
                     colWidths=[.22, .19, .17, .18, .13, .11], bbox=(0,.04,1,.72))
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#E8F0F2" if r == 0 else ("#F4F7F8" if r % 2 else "white"))
        if r == 0:
            cell.set_text_props(weight="bold", color="#294759")
        if r and c == 0:
            cell.set_text_props(weight="bold", color=list(COLORS.values())[r-1])
    q = quality["results"]["fp16"]
    fig.text(.088, .058, f"Lines show median queued wall throughput across {perf['repeats']} rounds. "
             "Shading spans the middle 50%. GPU decode uses Metal timestamps.", fontsize=9, color="#405A6B")
    fig.text(.088, .032, f"Perplexity covers {q['scored_tokens']:,} WikiText-2 test targets across "
             f"{quality['settings']['windows']} articles. FP8 uses software-decoded E4M3FN.", fontsize=9, color="#405A6B")
    fig.savefig(output, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode", type=Path, default=Path("results/decode-comparison.json"))
    parser.add_argument("--quality", type=Path, default=Path("results/perplexity.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    perf = json.loads(args.decode.read_text())
    quality = json.loads(args.quality.read_text())
    batch, context = 4, 8192
    rows = compare(perf, quality, batch, context)
    result = {"hardware": perf["hardware"], "batch": batch, "context_tokens": context,
              "throughput": perf["equivalent_tokens_per_s_definition"],
              "quality_interval": "Paired article bootstrap of the PPL difference from FP16, "
                                  "10,000 samples with replacement, percentile 95% interval, seed 42.",
              "formats": rows}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "cache-comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    draw(perf, quality, rows, batch, context, args.output_dir / "cache-comparison.png")


if __name__ == "__main__":
    main()

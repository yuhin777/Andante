"""Render the E1 context-length comparison from the checked-in run data."""
import argparse
import json
from pathlib import Path
from statistics import median, quantiles

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "results" / "data"
COLORS = ("#A8C4D8", "#215875")
INK = "#182833"


def record(data_dir, batch, context, kind):
    return json.loads((data_dir / f"b{batch}-h{context}k-{kind}.json").read_text())


def axis_scale(bars_max, upper_max):
    ymax = max(bars_max / .80, upper_max / .86)
    steps = (.005, .01, .02, .05, .1, .2, .5, 1., 2., 5.)
    valid = [s for s in steps if 3.0 <= ymax / s <= 7.5] or list(steps)
    step = min(valid, key=lambda s: abs(ymax / s - 4.8))
    fmt = "%.1f" if step >= .1 else ("%.2f" if step >= .01 else "%.3f")
    return ymax, step, fmt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA,
                        help="Directory containing E1 validate/time/timeline JSON artifacts")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    whole_series, stage_series = [], []
    for context in (32, 128):
        times, low, high = [], [], []
        for batch in (1, 4):
            samples = [x / 1000 for x in record(args.data, batch, context, "time")["samples_us"]]
            assert len(samples) == 21
            value = median(samples)
            q1, _, q3 = quantiles(samples, n=4, method="inclusive")
            times.append(value)
            low.append(value - q1)
            high.append(q3 - value)
        whole_series.append((context, times, low, high))
        trace = record(args.data, 4, context, "timeline")["stages"]
        vals = [trace[k]["kernel_union_ns"] / 1e6 for k in ("index_qk_and_topk", "sparse_attention")]
        stage_series.append((context, vals))

    whole_ymax, whole_step, whole_fmt = axis_scale(
        max(t for _, times, _, _ in whole_series for t in times),
        max(t + h for _, times, _, high in whole_series for t, h in zip(times, high)),
    )
    stage_max = max(v for _, vals in stage_series for v in vals)
    stage_ymax, stage_step, stage_fmt = axis_scale(stage_max, stage_max)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.unicode_minus": False})
    fig, (whole, stages) = plt.subplots(1, 2, figsize=(7.15, 2.85))
    fig.subplots_adjust(left=.078, right=.99, bottom=.19, top=.78, wspace=.36)
    for ax, title, ymax, step, fmt in [
        (whole, "(a)  Complete operator", whole_ymax, whole_step, whole_fmt),
        (stages, "(b)  Sparse kernels at batch 4", stage_ymax, stage_step, stage_fmt),
    ]:
        ax.set_title(title, fontsize=10, loc="left", fontweight="semibold", pad=10)
        ax.set_ylabel("GPU time (ms)")
        ax.spines[["right", "top"]].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#80909A")
            ax.spines[side].set_linewidth(.6)
        ax.set_ylim(0, ymax)
        ax.set_xlim(-.53, 1.53)
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
        ax.grid(axis="y", color="#DFE5E8", linewidth=.55)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=4)
    for series, ((context, times, low, high), (_, vals)) in enumerate(zip(whole_series, stage_series)):
        delta = (-.19, .19)[series]
        pos = [x + delta for x in (0, 1)]
        bars = whole.bar(pos, times, width=.32, color=COLORS[series], label=f"{context}K tokens")
        whole.errorbar(pos, times, yerr=[low, high], fmt="none", color=INK,
                       elinewidth=.8, capsize=2.3, capthick=.8)
        whole.bar_label(bars, fmt="%.2f", padding=4, fontsize=8)
        bars = stages.bar(pos, vals, width=.32, color=COLORS[series])
        stages.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    whole.set_xticks([0, 1], ["Batch 1", "Batch 4"])
    stages.set_xticks([0, 1], ["Scoring + TopK", "Sparse attention"])
    fig.legend(*whole.get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.51, 1.01), ncol=2, frameon=False, handlelength=1.25)
    fig.savefig(args.output_dir / "csa-context-scaling.pdf", dpi=320, facecolor="white",
                metadata={"CreationDate": None})
    fig.savefig(args.output_dir / "csa-context-scaling.png", dpi=320, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

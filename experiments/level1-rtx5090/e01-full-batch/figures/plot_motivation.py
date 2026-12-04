"""Plot paired CUDA-event measurements from the RTX 5090 CSA context sweep."""

import argparse
import json
from pathlib import Path
from math import ceil
from statistics import median, quantiles

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator, PercentFormatter

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "data" / "context-sweep"
CONTEXTS = (4, 8, 16, 32, 64, 96, 128, 256)
BATCHES = (1, 32)
INDEX, ATTENTION, INK = "#A43E0A", "#16638C", "#26303A"
BATCH_STYLE = {
    1: dict(linestyle="-", marker="o"),
    32: dict(linestyle=(0, (4, 2)), marker="s", markerfacecolor="white"),
}


def measurements(data, batch, context):
    path = data / f"b{batch}-h{context}k.json"
    run = json.loads(path.read_text())
    if (run["status"], run["batch"], run["rows_per_request"], run["length"]) != (
        "ok", batch, 128, context * 1024
    ):
        raise ValueError(f"Unexpected run status or shape in {path}")
    marked = run["marked"]
    index, attention, complete = [
        marked[key]["samples_us"] for key in ("index", "attention", "complete")
    ]
    if not len(index) == len(attention) == len(complete) == 21:
        raise ValueError(f"Expected 21 paired marked replay samples in {path}")
    rows = batch * run["rows_per_request"]
    return ([i / rows for i in index], [a / rows for a in attention],
            [i / t for i, t in zip(index, complete)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA,
                        help="Directory containing the 16 context-sweep measurements")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
        "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#84909A", "axes.linewidth": 0.6,
        "savefig.facecolor": "white",
    })
    fig, (timing, fraction) = plt.subplots(1, 2, figsize=(7.35, 3.3))
    fig.subplots_adjust(left=.097, right=.984, top=.77, bottom=.27, wspace=.28)

    max_share = 0.
    min_timing, max_timing = float("inf"), 0.
    for batch in BATCHES:
        index, attention, share = zip(*(measurements(args.data, batch, c) for c in CONTEXTS))
        max_share = max(max_share, *(quantiles(s, method="inclusive")[2] for s in share))
        for ax, values, color in (
            (timing, index, INDEX), (timing, attention, ATTENTION), (fraction, share, INDEX)
        ):
            centers = [median(samples) for samples in values]
            quartiles = [quantiles(samples, method="inclusive") for samples in values]
            if ax is timing:
                min_timing = min(min_timing, *(q[0] for q in quartiles))
                max_timing = max(max_timing, *(q[2] for q in quartiles))
            lower = [c - q[0] for c, q in zip(centers, quartiles)]
            upper = [q[2] - c for c, q in zip(centers, quartiles)]
            ax.errorbar(CONTEXTS, centers, yerr=(lower, upper), color=color,
                        **BATCH_STYLE[batch], lw=1.6, markersize=4.4, markeredgewidth=1.05,
                        capsize=1.8, elinewidth=.75, capthick=.75, clip_on=False)

    for ax in (timing, fraction):
        ax.set_xscale("log", base=2)
        ax.set_xlim(3.7, 278)
        ax.set_xticks(CONTEXTS, [str(v) for v in CONTEXTS], fontsize=7.5)
        ax.set_xlabel("Final context per request (K tokens)", labelpad=5)
        ax.grid(axis="y", linewidth=.55, color="#DADEE1")
        ax.set_axisbelow(True)
        ax.tick_params(length=2.6, width=.6, pad=3)

    timing.set_title("(a)  Time per new query", loc="left", fontsize=10, weight="semibold")
    timing.set_ylabel("GPU time (µs/query)")
    timing.set_yscale("log")
    tick_candidates = (.005, .01, .02, .05, .1, .2, .5, 1, 2, 5, 10)
    lo_tick = max((t for t in (.005, .01, .02, .05) if t <= min_timing), default=.005)
    hi_tick = min((t for t in (1, 2, 5, 10) if t >= max_timing), default=10)
    timing.set_ylim(lo_tick * .88, hi_tick * 1.12)
    timing.set_yticks([t for t in tick_candidates if lo_tick <= t <= hi_tick])
    timing.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    timing.yaxis.set_minor_locator(NullLocator())
    fraction.set_title("(b)  Indexer share of operator time", loc="left", fontsize=10,
                       weight="semibold")
    fraction.set_ylabel("Share of GPU time")
    top_tick = min(10, ceil(max_share * 10 + .15))
    fraction.set_ylim(0, top_tick / 10)
    fraction.set_yticks([n / 10 for n in range(top_tick + 1)])
    fraction.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))

    handles = [Line2D([], [], color=color, lw=2.3, label=label) for color, label in
               ((INDEX, "Indexer (scoring + Top-512)"), (ATTENTION, "Sparse attention"))]
    handles.extend(Line2D([], [], color=INK, lw=1.5, markersize=4.5,
                          label=f"Batch {batch}", **BATCH_STYLE[batch]) for batch in BATCHES)
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(.51, .987), handlelength=1.8, handletextpad=.55, columnspacing=1.5)
    fig.text(.097, .06, "Indexer includes row setup. ID counting and page mapping enter only the "
             "whole-operator denominator.", fontsize=8)
    fig.text(.097, .012, "Points show medians and whiskers span the interquartile range of 21 replays.",
             fontsize=8)
    fig.savefig(args.output_dir / "motivation.pdf", metadata={"CreationDate": None})
    fig.savefig(args.output_dir / "motivation.png", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Draw one prepared-input batch scaling figure for each SM120 model."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

from sweep import BATCHES, MODELS, SIZES, native_time, require

LENGTHS = {
    131072: ("128 Ki", "#0768b3"),
    262144: ("256 Ki", "#c14d0d"),
    524288: ("512 Ki", "#00806c"),
    1048576: ("1 Mi", "#7945a5"),
}
INK, GRAY = "#192d3f", "#435a6b"


class Sweep(dict):
    """Keep the model version with the plotted ratios, including archived V6."""

    def __init__(self, values, version):
        super().__init__(values)
        self.version = version


def load(path):
    values, sources = {}, set()
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            p, n, b = row["profile"], int(row["length"]), int(row["batch"])
            k = p, n, b
            v = float(row["native_over_async"])
            sources.add(row["async_source"])
            require(p in MODELS and n in LENGTHS and b in SIZES and k not in values
                    and row["model"] == MODELS[p] and row["scenario"] == "nominal"
                    and row["native_arm"] == "serial"
                    and int(row["offsets"]) == 3 and int(row["rows_per_request"]) == 1024
                    and int(row["anchor_batch"]) == BATCHES[n]
                    and row["native_source"] == native_time(b, BATCHES[n], 1, BATCHES[n])[1]
                    and math.isfinite(v) and 0 < float(row["ratio_min"]) <= v <= float(row["ratio_max"]),
                    f"Invalid sweep value or provenance {k}")
            values[k] = v
    require(len(values) == len(MODELS) * len(LENGTHS) * len(SIZES), "Incomplete sweep")
    require(sources in ({"V6 model"}, {"V7 model"}), "Expected one V6 or V7 model per sweep")
    return Sweep(values, sources.pop().split()[0])


def figure(name, values):
    fig = plt.figure(figsize=(10.0, 6.0), facecolor="white")
    ax = fig.add_axes([.105, .242, .865, .580])
    fig.text(.035, .934, MODELS[name], fontsize=18, weight="bold", color=INK, va="center")
    fig.text(.975, .934, "SM120   /   Nominal memory", fontsize=11, color=GRAY,
             ha="right", va="center")
    lines = [Line2D([], [], lw=2.7, color=c, label=label) for label, c in LENGTHS.values()]
    fig.legend(handles=lines, ncol=4, loc="center", bbox_to_anchor=(.536, .876),
               handlelength=2, columnspacing=2.3, frameon=False, fontsize=11, labelcolor=INK)

    data = [v for (p, _, _), v in values.items() if p == name]
    lower = math.floor(min(.95, min(data) - .045) * 10) / 10
    upper = math.ceil(max(1.05, max(data) + .05) * 10) / 10
    ax.set(xlim=(.76, 16.24), ylim=(lower, upper), xticks=list(SIZES))
    ax.yaxis.set_major_locator(MultipleLocator(.1 if upper - lower < .95 else .2))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_xlabel("Batch Size", color=INK, fontsize=12, labelpad=7)
    ax.set_ylabel("Native Serial / Andante Async (×)", color=INK, fontsize=12, labelpad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9baab4")
    ax.tick_params(axis="both", labelsize=10.5, colors=GRAY, length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe5e9", lw=.8)
    ax.axhline(1, lw=1.25, color="#718390", zorder=1)
    for n, (_, c) in LENGTHS.items():
        target = BATCHES[n]
        y = [values[name, n, b] for b in SIZES]
        ax.plot(range(1, target+1), y[:target], lw=2.2, color=c)
        ax.plot(range(target, 17), y[target-1:], lw=1.95, ls=(0, (4, 2)), color=c)
        for xs, marker, size, fill in [([1, target], "o", 7.5, c),
                                        (range(2, target), "o", 5.7, "white"),
                                        (range(target+1, 17), "^", 6.0, "white")]:
            ax.plot(xs, [y[b-1] for b in xs], ls="none", color=c, marker=marker, ms=size, mfc=fill,
                    mew=1.5, mec=c, zorder=4 if fill == c else 3)
    markers = [
        Line2D([], [], color=GRAY, lw=0, marker="o", ms=7, label="RTX 5090 measurement"),
        Line2D([], [], color=GRAY, lw=1.6, marker="o", ms=6, mfc="white", mew=1.4,
               label="Interpolation"),
        Line2D([], [], color=GRAY, lw=1.6, ls="--", marker="^", ms=6, mfc="white", mew=1.4,
               label="Extrapolation"),
    ]
    fig.text(.035, .104, "Native Serial time", fontsize=10.5, weight="bold", va="center", color=INK)
    fig.legend(handles=markers, ncol=3, loc="center left", bbox_to_anchor=(.247, .104),
               handlelength=2.4, columnspacing=1.9, frameon=False, fontsize=10.3, labelcolor=INK)
    fig.text(.035, .043, f"Andante Async uses the {values.version} finite-batch model. "
             "Each point is the median of three paired ratios.",
             color=GRAY, va="center", fontsize=10.1)
    return fig


def render(table, output):
    values = load(table)
    output.mkdir(parents=True)
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "andante-sm120", "axes.unicode_minus": False}), \
            PdfPages(output / "sm120-batch-sweep.pdf",
                     metadata={"Title": f"SM120 prepared-input batch scaling · {values.version}",
                               "CreationDate": None}) as pdf:
        for p in MODELS:
            fig = figure(p, values)
            title = f"{MODELS[p]} · Native Serial / Andante Async · {values.version}"
            fig.savefig(output / f"{p}.pdf", metadata={"Title": title, "CreationDate": None})
            fig.savefig(output / f"{p}.svg", metadata={"Title": title, "Date": None})
            fig.savefig(output / f"{p}.png", dpi=210, metadata={"Title": title})
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="E5 nominal sweep summary.csv")
    parser.add_argument("output", type=Path, help="New figure directory")
    args = parser.parse_args()
    render(args.summary, args.output)

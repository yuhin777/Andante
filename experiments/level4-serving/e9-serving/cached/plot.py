"""Render the four cached-prefill panels using only the CSVs from run.py."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

import matplotlib as mpl
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

mpl.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


NAVY = "#14324D"
GRAY = "#4e6375"
TEAL = "#00796E"
AMBER = "#B64E09"
BLUE = "#305C9B"
GRID = "#d6dfe5"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "figure.dpi": 160,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.edgecolor": "#adbbc5",
        "axes.labelcolor": NAVY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.labelpad": 4,
        "axes.linewidth": 0.6,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "text.color": NAVY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.fontsize": 7.6,
        "legend.frameon": False,
        "legend.handlelength": 2,
        "legend.handletextpad": 0.48,
        "legend.columnspacing": 1.45,
        "axes.axisbelow": True,
        "savefig.facecolor": "white",
    }
)


def export(out, fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.045, dpi=300)
    plt.close(fig)


models = [("lite", 32), ("lite", 64), ("lite", 128), ("ax", 128), ("ax", 256)]
batches = (1, 2, 4, 8)


def speedup(out, data):
    inp = {(t["model"], int(t["n"]) // 1024, int(t["b"])): t for t in data}
    if len(inp) != 20:
        raise ValueError("Expected the full matrix")
    fig, axes = plt.subplots(1, 5, figsize=(7.12, 2.41), sharey=True)
    fig.subplots_adjust(left=0.09, bottom=0.175, right=0.994, top=0.745, wspace=0.16)
    series = [
        ("v7_x", "V7 Async", GRAY, "^", "--"),
        ("serial_x", "V11 Serial", AMBER, "s", "-"),
        ("sparse15_x", "V11 Async, sparse time ÷ 0.85", BLUE, "v", ":"),
        ("speedup", "V11 Async", TEAL, "o", "-"),
    ]
    fields = [r[0] for r in series]
    lo = min([1] + [float(r[f]) for r in inp.values() for f in fields])
    hi = max([1] + [float(r[f]) for r in inp.values() for f in fields])
    stride = 0.1 if hi - lo <= 0.8 else 0.2
    lo = math.floor((lo - 0.015) / stride) * stride
    hi = math.ceil((hi + 0.022) / stride) * stride
    for i, (ax, (m, n)) in enumerate(zip(axes, models)):
        ax.grid(axis="y", color=GRID, linewidth=0.46)
        ax.axhline(1, color=NAVY, lw=0.88, zorder=1)
        ax.set(xticks=range(4), xticklabels=batches, xlim=(-0.3, 3.3), ylim=(lo, hi))
        ax.set_yticks(np.arange(lo, hi + 0.001, stride))
        ax.tick_params(axis="y", length=0, pad=3)
        ax.spines["left"].set_visible(i == 0)
        ax.set_title(f"{n}K", pad=4, fontsize=8.5)
        for f, label, color, marker, ls in series:
            y = [float(inp[m, n, b][f]) for b in batches]
            ax.plot(
                range(4),
                y,
                lw=1.45 if f == "speedup" else 1,
                ls=ls,
                marker=marker,
                ms=4 if f == "speedup" else 3.45,
                mfc=color if f == "speedup" else "white",
                mec=color,
                mew=0.85,
                color=color,
                label=label,
            )
        for j, b in enumerate(batches):
            if m == "lite" and int(inp[m, n, b]["pp"]) > 1:
                ax.axvspan(j - 0.43, j + 0.43, color="#EBF2F6", zorder=-1, lw=0)
    axes[0].set_ylabel("Speedup over Native")
    fig.text(0.54, 0.009, "Batch size (requests)", ha="center", va="bottom")
    fig.text(0.344, 0.898, "DeepSeek-V2-Lite-DSA", ha="center", weight="bold", fontsize=8.8)
    fig.text(0.821, 0.898, "A.X-K2  ·  PP32", ha="center", weight="bold", fontsize=8.8)
    for left, right in [(0, 2), (3, 4)]:
        fig.add_artist(
            Line2D(
                [axes[left].get_position().x0, axes[right].get_position().x1],
                [0.865, 0.865],
                transform=fig.transFigure,
                color=NAVY,
                lw=0.68,
            )
        )
    h, t = axes[0].get_legend_handles_labels()
    order = [3, 1, 0, 2]
    fig.legend(
        [h[j] for j in order],
        [t[j] for j in order],
        loc="lower center",
        bbox_to_anchor=(0.534, 0.948),
        ncol=4,
    )
    export(out, fig, "speedup")


def verification(out, data):
    assert len(data) == 9
    data.sort(key=lambda r: (int(r["n"]), int(r["b"])))
    observed = np.array([float(r["full_ms"]) for r in data])
    estimated = np.array([float(r["replay_ms"]) for r in data])
    err = 100 * (estimated / observed - 1)
    y = np.arange(len(data))
    labels = [f"{int(r['n']) // 1024}K    {r['b']}" for r in data]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.12, 2.94), sharey=True, gridspec_kw={"width_ratios": [1.45, 1]}
    )
    fig.subplots_adjust(hspace=0, wspace=0.16, left=0.125, right=0.96, top=0.845, bottom=0.2)
    a.barh(y - 0.155, observed, height=0.285, color=NAVY, label="Full GPU graph")
    a.barh(y + 0.155, estimated, height=0.285, color=TEAL, label="Component replay")
    a.set_yticks(y, labels)
    a.invert_yaxis()
    a.set_xlabel("Cached batch latency (ms)")
    a.text(
        -0.045,
        1.03,
        "Length    B",
        transform=a.transAxes,
        ha="right",
        va="bottom",
        color=GRAY,
        fontsize=7.25,
    )
    a.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 1), borderaxespad=0)
    b.axvline(0, color=GRAY, lw=0.7)
    b.barh(y, err, height=0.48, color=[AMBER if v > 0 else BLUE for v in err])
    lim = math.ceil(max(1, max(abs(err))) * 1.62)
    b.set_xlim(-lim, lim)
    for j, value in enumerate(err):
        sign = 1 if value >= 0 else -1
        b.text(
            value + sign * 0.055 * lim,
            j,
            f"{value:+.2f}%",
            va="center",
            ha="left" if sign > 0 else "right",
            fontsize=7.3,
        )
    b.set_xlabel("Replay error (%)")
    b.set_title(f"MAPE   {mean(abs(err)):.2f}%", loc="center", fontsize=8.4, pad=7)
    for z in [a, b]:
        z.grid(axis="x", color=GRID, lw=0.5)
        z.tick_params(axis="y", length=0, pad=6)
        for boundary in (3.5, 6.5):
            z.axhline(boundary, color=GRID, lw=0.65)
    b.spines["left"].set_visible(False)
    export(out, fig, "validation")


def changes(out, data):
    fig, axes = plt.subplots(1, 2, figsize=(7.12, 2.39))
    fig.subplots_adjust(left=0.122, right=0.964, wspace=0.43, bottom=0.2, top=0.79)
    for ax, m, title in zip(axes, ["lite", "ax"], ["Lite-DSA", "A.X-K2"]):
        points = [r for r in data if r["model"] == m and int(r["b"]) in (4, 8)]
        names = [f"{int(r['n']) // 1024}K   B{r['b']}" for r in points]
        y = np.arange(len(points))
        x = np.array([float(q["frontend_ms"]) for q in points])
        d = np.array([float(q["memory_ms"]) for q in points])
        ax.axvline(0, color=GRAY, lw=0.75)
        ax.barh(y - 0.16, x, height=0.29, color=TEAL, label="Shared heap and scheduler")
        ax.barh(y + 0.16, d, height=0.29, color=AMBER, label="V11 memory model")
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_xlabel("Batch time saved (ms)")
        ax.set_title(title, fontsize=8.5, pad=4, weight="bold")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        for j in range(1, len(points), 2):
            ax.axhline(j - 0.5, color=GRID, lw=0.5)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.53, 0.895), ncol=2
    )
    export(out, fig, "ablation")


def parts(pairs, schedules):
    """Choose one observed seed/offset at the median Async ratio so each stack adds up."""
    for model in ("lite", "ax"):
        for b in ("4", "8"):
            group = [r for r in pairs if (r["model"], r["n"], r["b"]) == (model, "131072", b)]
            group.sort(key=lambda r: float(r["speedup"]))
            pair = group[len(group) // 2]
            for arm in ("native", "serial", "async"):
                times = [
                    r
                    for r in schedules
                    if r["schedule"] == arm
                    and all(r[k] == pair[k] for k in ("model", "n", "b", "offset"))
                ]
                scale = (61 if model == "ax" else 1) / 1000
                wait = sum(float(t["first"]) + float(t["gaps"]) for t in times) * scale
                busy = sum(float(t["service"]) for t in times) * scale
                extra = float(pair["pack_ms"]) + float(pair["dispatch_ms"])
                ref = float(pair["native_ms"])
                yield dict(
                    model=model,
                    arm=arm,
                    common=float(pair["common_ms"]),
                    links=float(pair["links_ms"]),
                    gpu_sparse=float(pair["native_sparse_ms"]) if arm == "native" else 0,
                    pack=0 if arm == "native" else extra,
                    wait=wait,
                    busy=busy,
                    reference=ref,
                    speedup=ref / float(pair[arm + "_ms"]),
                )


def breakdown(out, rows):
    series = [
        ("common", "Shared GPU work", "#344F6B"),
        ("links", "Handoffs", "#A7C2DC"),
        ("gpu_sparse", "Native sparse", "#79699D"),
        ("pack", "Layout + dispatch", "#D9A139"),
        ("wait", "Wait + gaps", "#CC6A33"),
        ("busy", "Attention", "#00796E"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.12, 2.65), sharex=True)
    fig.subplots_adjust(left=0.115, right=0.981, bottom=0.205, top=0.765, wspace=0.35)
    for ax, name, tag in zip(axes, ("lite", "ax"), ("Lite-DSA  ·  PP2", "A.X-K2  ·  PP32")):
        records = [t for t in rows if t["model"] == name]
        assert len(records) == 6
        y = np.array([0, 1, 2, 3.6, 4.6, 5.6])
        ax.set_yticks(y, ["Native", "Serial", "Async"] * 2)
        ax.tick_params(axis="y", length=0, pad=4)
        for k, yi in enumerate([1, 4.6]):
            ax.text(
                -0.252,
                yi,
                ["B4", "B8"][k],
                ha="center",
                va="center",
                weight="bold",
                transform=ax.get_yaxis_transform(),
                fontsize=7.7,
            )
        ax.axhline(2.8, color=GRID, lw=0.7)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 119)
        ax.set_ylim(6.25, -0.67)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", color=GRID, lw=0.48)
        ax.set_title(tag, pad=6, fontsize=8.6, weight="bold")
        for row, pos in zip(records, y):
            x = 0
            for field, _, color in series:
                part = 100 * float(row[field]) / float(row["reference"])
                if part:
                    ax.barh(pos, part, left=x, height=0.65, color=color, lw=0)
                x += part
            assert math.isclose(x, 100 / float(row["speedup"]))
            ax.text(
                x + 1.7,
                pos,
                f"{x:.1f}",
                ha="left",
                va="center",
                fontsize=7.1,
                color=NAVY if row["arm"] != "async" else TEAL,
                weight="bold" if row["arm"] == "async" else "normal",
            )
    fig.text(0.54, 0.012, "Latency relative to Native at 128K (%)", ha="center", va="bottom")
    fig.legend(
        [Patch(color=c, lw=0) for k, v, c in series],
        [v for k, v, c in series],
        loc="lower center",
        bbox_to_anchor=(0.524, 0.866),
        ncol=6,
        handlelength=0.9,
        columnspacing=1.0,
        fontsize=7.3,
    )
    export(out, fig, "breakdown")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path, help="output of run.py")
    parser.add_argument("output", type=Path, help="new figure directory")
    args = parser.parse_args()
    matrix = read(args.tables / "matrix.csv")
    args.output.mkdir(parents=True)
    speedup(args.output, matrix)
    verification(args.output, read(args.tables / "validation.csv"))
    changes(args.output, matrix)
    breakdown(
        args.output, list(parts(read(args.tables / "pairs.csv"), read(args.tables / "schedules-us.csv")))
    )

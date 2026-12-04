"""Plot paired full-operator timings and a measured real-ID pipeline trace."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median, quantiles

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path, help="Figure stem")
    args = parser.parse_args()
    points = [json.loads(p.read_text()) for p in args.results.glob("b*-q1024.json")]
    points.sort(key=lambda p: (p["batch"], p["length"]))
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                          "axes.spines.right": False, "axes.titleweight": "bold"})
    fig, (timing, timeline) = plt.subplots(2, 1, figsize=(7.3, 5.3),
                                         gridspec_kw={"height_ratios": [1.5, 1.2]}, layout="constrained")
    colors = ["#aaaab3", "#277472", "#dedce5", "#69aaa6"]
    modes = ("serial128", "overlap128", "serial512", "overlap512")
    labels = ("128 serial", "128 overlap", "512 serial", "512 overlap")
    width = .17
    for j, (mode, label, color) in enumerate(zip(modes, labels, colors)):
        xs, ys, lo, hi = [], [], [], []
        for i, point in enumerate(points):
            values = [r[mode]["full_us"] / r["whole"]["full_us"] for r in point["rounds"]]
            med = median(values)
            q1, _, q3 = quantiles(values, n=4, method="inclusive")
            xs.append(i + (j-1.5) * width)
            ys.append(med)
            lo.append(med-q1)
            hi.append(q3-med)
        timing.bar(xs, ys, width*.93, color=color, label=label, zorder=2)
        timing.errorbar(xs, ys, yerr=[lo, hi], color="#28282d", capsize=2, elinewidth=1, fmt="none", zorder=4)
    timing.axhline(1, color="#383841", linestyle="--", linewidth=1, label="Whole batch", zorder=3)
    timing.set_xticks(range(len(points)), [f'B{p["batch"]} · {p["length"]//1024}K' for p in points])
    timing.set_ylabel("Time / whole batch")
    timing.set_ylim(0, max(2.12, timing.get_ylim()[1]))
    timing.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    timing.legend(loc="upper left", ncol=5, fontsize=8, frameon=False, handlelength=1.4, columnspacing=.95)
    timing.grid(axis="y", linewidth=.45, alpha=.3)
    timing.set_title("a   Full operator latency, 1,024 new queries per request", loc="left", fontsize=10)

    path = args.results / "b1-h128k-q1024-trace.csv"
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "overlap128"]
    for r in rows:
        group = int(r["group"])
        for a, b, color, label in (("index_start_ns", "ids_ready_ns", "#277472", "Index and select"),
                                   ("count_start_ns", "output_ready_ns", "#626e85", "Count, map and attend")):
            start, end = int(r[a])/1e6, int(r[b])/1e6
            timeline.barh(group, end-start, left=start, height=.75, color=color,
                          linewidth=0, label=label if group == 0 else None)
    timeline.set_yticks(range(len(rows)), range(1, len(rows)+1))
    timeline.set_ylabel("Query group")
    timeline.set_ylim(len(rows)-.5, -.65)
    timeline.legend(loc="lower left", bbox_to_anchor=(0, -.015), frameon=False,
                    ncol=1, fontsize=8, handlelength=1.4, labelspacing=.25)
    timeline.set_xlim(0, int(rows[-1]["output_ready_ns"])/1e6 * 1.005)
    timeline.set_xlabel("Time from first indexer kernel start (ms)")
    timeline.grid(axis="x", linewidth=.45, alpha=.3)
    timeline.set_axisbelow(True)
    timeline.set_title("b   Eight 128-row groups on two streams, B1 · 128K", loc="left", fontsize=10)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(args.output.with_suffix(suffix), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()

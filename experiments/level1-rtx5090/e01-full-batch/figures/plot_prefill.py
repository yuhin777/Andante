"""Draw the measured stage cost of 1K and 2K cached-prefill chunks."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    with args.summary.open() as f:
        points = {(int(r["batch"]), int(r["new_tokens"]), int(r["final_tokens"])): r
                  for r in csv.DictReader(f)}
    stages = [("prepare", "Preparation and cache update", "#8395a8"),
              ("index", "Indexer", "#c76734"), ("count_and_map", "ID mapping", "#c8aa63"),
              ("attention", "Sparse attention", "#377d91")]
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True})
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.5), sharex=True, sharey=True)
    exceeded_mib = None
    for row, batch in enumerate((1, 32)):
        for col, chunk in enumerate((1024, 2048)):
            ax = axes[row, col]
            for x, context in enumerate((32, 64, 128, 256, 512, 1024)):
                point = points[batch, chunk, context * 1024]
                if point["e1_status"] != "ok":
                    ax.annotate("n/a", (x, 0), xytext=(0, 3), textcoords="offset points",
                                ha="center", fontsize=7)
                    continue
                budget_gib = float(point.get("board_memory_GiB") or (32607 / 1024))
                over_budget = float(point["timing_peak_reserved_GiB"]) > budget_gib
                if over_budget:
                    exceeded_mib = int(round(budget_gib * 1024))
                base = 0
                for key, _, color in stages:
                    value = float(point[f"{key}_us_per_query"])
                    ax.bar(x, value, width=.65, bottom=base, color=color)
                    base += value
                if over_budget:
                    ax.annotate("*", (x, base), ha="center", va="bottom", fontsize=10)
            ax.set_title(f"Batch {batch} · {chunk // 1024}K new tokens/request", loc="left")
            ax.grid(axis="y", color="#d8dcdf", linewidth=.5)
            ax.set_xticks(range(6), ("32K", "64K", "128K", "256K", "512K", "1M"))
            if col == 0:
                ax.set_ylabel("Time per new query (µs)")
            if row == 1:
                ax.set_xlabel("Final context per request")
    legend = [Patch(facecolor=color, label=label) for _, label, color in stages]
    fig.legend(handles=legend, loc="upper center", frameon=False, ncol=4, fontsize=8)
    if exceeded_mib is not None:
        fig.text(.01, .012, f"* Peak PyTorch reservation exceeds the {exceeded_mib:,} MiB board capacity.",
                 fontsize=7)
    fig.tight_layout(rect=(0, .055, 1, .92))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_dir / "prefill-matrix.pdf", metadata={"CreationDate": None})
    fig.savefig(args.output_dir / "prefill-matrix.png", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    main()

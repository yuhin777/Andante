"""Plot validated E1 measurements and export their machine-readable summary."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    points = sorted((json.loads(p.read_text()) for p in args.directory.glob("b*-h*k.json")),
                    key=lambda r: (r["batch"], r["length"]))
    if len(points) != 4:
        raise ValueError("Expected four measured shapes")
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.1), layout="constrained")
    x = np.arange(len(points))
    colors = ["#4c6679", "#006b75", "#c66018"]
    for j, (name, label) in enumerate([("unique_fetch", "Unique keys, fetch"),
                                       ("periodic_fetch", "Periodic keys, fetch"),
                                       ("periodic_on_chip", "Periodic keys, reuse")]):
        for ax, rate in zip(axes, (False, True), strict=True):
            p25, med, p75 = np.array([np.percentile(item["samples_us"][name], [25, 50, 75])
                                      for item in points]).T
            if rate:
                scores = np.array([r["visible_scores"] for r in points]) / 1000
                low, middle, high = scores / p75, scores / med, scores / p25
            else:
                nq = np.array([r["batch"] * r["rows_per_request"] for r in points])
                low, middle, high = p25 / nq, med / nq, p75 / nq
            ax.bar(x + (j - 1) * .25, middle, .22, color=colors[j], label=label,
                   yerr=np.array([middle - low, high - middle]), capsize=2,
                   error_kw={"elinewidth": .8})
        for record in points:
            rows.append(dict(batch=record["batch"], final_context=record["length"], variant=name,
                             visible_scores=record["visible_scores"], **record["summary"][name]))
    comparisons = []
    for item in points:
        delta = np.array(item["paired_fetch_minus_on_chip_us"])
        rng = np.random.default_rng(713)
        boot = np.median(rng.choice(delta, size=(20000, len(delta)), replace=True), axis=1)
        low, high = np.percentile(boot, [2.5, 97.5])
        comparisons.append(dict(batch=item["batch"], final_context=item["length"],
                                paired_median_us=np.median(delta), ci95_low_us=low,
                                ci95_high_us=high,
                                fraction_positive=float((delta > 0).mean())))
    with (args.directory / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparisons[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparisons)
    for ax, ylabel in zip(axes, ("Scoring time (µs/query)", "Final scores (thousands/µs)"), strict=True):
        ax.set_xticks(x, [f"B{r['batch']}\n{r['length'] // 1024}K" for r in points])
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
    fig.savefig(args.directory / "scoring.pdf")
    fig.savefig(args.directory / "scoring.png", dpi=180)
    with (args.directory / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

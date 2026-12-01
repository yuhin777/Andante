"""Verify E15 replays, collect their timestamps, and regenerate the latency figure."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from replay import FACTORS

LENGTHS = (4096, 16384, 131072)
PHASE_COLUMNS = ("steps", "prefill_tokens", "decode_tokens", "prefill_chunks_past_topk",
                 "component_ns", "dsa_ns", "removed_ns")


def collect(runs, result):
    requests, phases = [], []
    for length in LENGTHS:
        stock = runs / str(length) / "stock" / "sim.csv"
        baseline = runs / str(length) / "100" / "sim.csv"
        if stock.read_bytes() != baseline.read_bytes():
            raise ValueError(f"{length}: 1.00x diverged from the stock simulator")
        for factor in FACTORS:
            point = runs / str(length) / str(factor)
            key = dict(prompt_tokens=length, factor_pct=factor)
            with (point / "requests.csv").open() as f:
                requests.extend({**key, **row} for row in csv.DictReader(f))
            counts = json.loads((point / "phases.json").read_text())
            for column, expected in (("prefill_tokens", length * 256), ("decode_tokens", 127 * 256)):
                if sum(stats[column] for stats in counts.values()) != expected:
                    raise ValueError(f"{point}: incomplete accounting for {column}")
            for phase in ("prefill", "mixed", "decode"):
                row = {col: counts[phase].get(col, 0) for col in PHASE_COLUMNS}
                if not 0 < row["dsa_ns"] <= row["component_ns"] or row["steps"] <= 0:
                    raise ValueError(f"{point}: missing {phase} coverage")
                if phase == "prefill" and not row["prefill_chunks_past_topk"]:
                    raise ValueError(f"{point}: no long-history prefill")
                if factor == 100 or phase != "prefill":
                    if row["removed_ns"]:
                        raise ValueError(f"{point}: unexpected timing change in {phase}")
                else:
                    # Three rounded durations per layer and sixteen layers per step.
                    ideal = row["dsa_ns"] * (1 - 100 / factor)
                    if abs(row["removed_ns"] - ideal) > 24 * row["steps"]:
                        raise ValueError(f"{point}: inconsistent DSA scaling")
                phases.append({**key, "phase": phase, **row})
    pd.DataFrame(requests).to_csv(result / "requests.csv", index=False)
    pd.DataFrame(phases).to_csv(result / "phases.csv", index=False)


def report(result):
    req = pd.read_csv(result / "requests.csv")
    req["ttft_ms"] = (req.first_token_ns - req.arrival_ns) / 1e6
    req["tpot_ms"] = (req.end_ns - req.first_token_ns) / (req.output_tokens - 1) / 1e6
    rows = []
    for length in LENGTHS:
        inputs = Path(__file__).resolve().parent / "inputs" / f"{length}.jsonl"
        arrivals = [json.loads(line)["arrival_time_ns"] for line in inputs.read_text().splitlines()]
        for factor in FACTORS:
            group = req[(req.prompt_tokens == length) & (req.factor_pct == factor)].sort_values("request_id")
            if (len(group) != 256 or group.request_id.tolist() != list(range(256))
                    or group.arrival_ns.tolist() != arrivals or not group.output_tokens.eq(128).all()):
                raise ValueError(f"{length}/{factor}: request stream mismatch")
            rows.append(dict(prompt_tokens=length, factor_pct=factor,
                             mean_ttft_ms=group.ttft_ms.mean(),
                             p99_ttft_ms=group.ttft_ms.quantile(.99, interpolation="linear"),
                             mean_tpot_ms=group.tpot_ms.mean()))
    summary = pd.DataFrame(rows)
    metrics = {"mean_ttft_ms": "Mean TTFT", "p99_ttft_ms": "P99 TTFT", "mean_tpot_ms": "Mean TPOT"}
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, layout="constrained")
    for col, (metric, title) in enumerate(metrics.items()):
        for length, color in zip(LENGTHS, ("#21668a", "#ad5828", "#5a438d")):
            group = summary[summary.prompt_tokens == length]
            x = group.factor_pct / 100
            values = group[metric]
            delta = 100 * (values / values.iloc[0] - 1)
            summary.loc[group.index, metric.removesuffix("_ms") + "_change_pct"] = delta
            for ax, y in zip(axes[:, col], (values, delta)):
                ax.plot(x, y, marker="o", markersize=4, color=color, label=f"{length:,} tokens")
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(axis="y", alpha=.2)
                ax.ticklabel_format(style="plain", useOffset=False, axis="y")
        axes[0, col].set(title=title, ylabel="Latency (ms)")
        axes[1, col].set(ylabel="Change from baseline (%)", xlabel="Assumed speedup (×)",
                         xticks=[f / 100 for f in FACTORS])
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Scheduled DSA serving · identifiable prefill work", fontsize=15)
    summary.to_csv(result / "latency.csv", index=False, float_format="%.8f")
    fig.savefig(result / "latency.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--collect", type=Path, metavar="RUNS",
                        help="Check stock controls and collect fresh simulator outputs")
    args = parser.parse_args()
    args.result.mkdir(parents=True, exist_ok=True)
    if args.collect:
        collect(args.collect, args.result)
    report(args.result)

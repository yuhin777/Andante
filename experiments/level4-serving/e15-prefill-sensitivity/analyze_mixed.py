"""Collect and compare the 128K E15 mixed-iteration sensitivity replays."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from replay import FACTORS, HERE, TARGET

STREAMS = {"bursts": "131072.jsonl", "paws": "paws-128k.jsonl"}
METHODS = {"pure": "Pure prefill only", "marginal": "Mixed: marginal",
           "proportional": "Mixed: proportional"}
PHASES = ("prefill", "mixed", "decode")
COUNTERS = ("rows", "m_ns", "p_ns", "d_ns", "m_lt_d_rows", "m_lt_d_ns",
            "eligible_ns", "removed_ns")
METRICS = {"mean_ttft_ms": "Mean TTFT", "p99_ttft_ms": "P99 TTFT", "mean_tpot_ms": "Mean TPOT"}


def verify_times(phases, components, method, factor):
    for phase in PHASES:
        row = phases[phase]
        a, m, removed = row["eligible_ns"], row["dsa_ns"], row["removed_ns"]
        if not (row["steps"] > 0 and 0 <= removed <= a <= m <= row["component_ns"]):
            raise ValueError(f"Inconsistent timing in {phase}")
        if phase == "prefill" and a != m:
            raise ValueError("Incomplete pure-prefill scaling")
        if (phase == "decode" or (phase == "mixed" and method == "pure")) and a:
            raise ValueError(f"Unexpected eligible time in {phase}")
        if abs(removed - a * (1 - 100 / factor)) > 24 * row["steps"] or (factor == 100 and removed):
            raise ValueError("Reduction exceeds per-component rounding tolerance")
    if method != "pure":
        mixed = phases["mixed"]
        for field, total in (("m_ns", "dsa_ns"), ("eligible_ns", "eligible_ns"),
                             ("removed_ns", "removed_ns")):
            if sum(components[name][field] for name in TARGET) != mixed[total]:
                raise ValueError(f"Component totals disagree with {total}")
        if any(components[name]["rows"] != 16 * mixed["steps"] for name in TARGET):
            raise ValueError("Incomplete 16-layer audit")


def collect(runs, out):
    request_tables, phase_rows, component_rows = [], [], []
    for stream, filename in STREAMS.items():
        inputs = pd.read_json(HERE / "inputs" / filename, lines=True)
        stock = (runs / stream / "pure/stock/sim.csv").read_bytes()
        for method in METHODS:
            for factor in FACTORS:
                point = runs / stream / method / str(factor)
                key = dict(stream=stream, method=method, factor_pct=factor)
                if factor == 100 and (point / "sim.csv").read_bytes() != stock:
                    raise ValueError(f"{point}: stock output mismatch")
                req = pd.read_csv(point / "requests.csv")
                if (req.request_id.tolist() != list(inputs.index)
                        or req.arrival_ns.tolist() != inputs.arrival_time_ns.tolist()
                        or req.output_tokens.tolist() != inputs.output_toks.tolist()):
                    raise ValueError(f"{point}: request stream mismatch")
                request_tables.append(req.assign(**key))
                phases = json.loads((point / "phases.json").read_text())
                components = json.loads((point / "components.json").read_text())
                verify_times(phases, components, method, factor)
                for col, expected in (("prefill_tokens", inputs.input_toks.sum()),
                                      ("decode_tokens", (inputs.output_toks - 1).sum())):
                    if sum(row[col] for row in phases.values()) != expected:
                        raise ValueError(f"{point}: token conservation failed for {col}")
                for phase in PHASES:
                    phase_rows.append({**key, "phase": phase, **phases[phase]})
                if method != "pure":
                    for name in TARGET:
                        stats = components[name]
                        component_rows.append({**key, "component": name,
                                               **{col: stats.get(col, 0) for col in COUNTERS}})
    pd.concat(request_tables).to_csv(out / "requests.csv", index=False)
    pd.DataFrame(phase_rows).fillna(0).to_csv(out / "phases.csv", index=False)
    pd.DataFrame(component_rows).to_csv(out / "components.csv", index=False)


def report(out):
    phases = pd.read_csv(out / "phases.csv")
    base = phases[(phases.factor_pct == 100) & (phases.method == "marginal")].copy()
    base["gpu_time_share_pct"] = 100 * base.component_ns / base.groupby("stream").component_ns.transform("sum")
    base["dsa_within_phase_pct"] = 100 * base.dsa_ns / base.component_ns
    base["prompt_token_share_pct"] = 100 * base.prefill_tokens / base.groupby("stream").prefill_tokens.transform("sum")
    base.to_csv(out / "baseline.csv", index=False, float_format="%.8f")

    req = pd.read_csv(out / "requests.csv")
    req["ttft_ms"] = (req.first_token_ns - req.arrival_ns) / 1e6
    req["tpot_ms"] = (req.end_ns - req.first_token_ns) / (req.output_tokens - 1) / 1e6
    summary = req.groupby(["stream", "method", "factor_pct"], as_index=False).agg(
        mean_ttft_ms=("ttft_ms", "mean"),
        p99_ttft_ms=("ttft_ms", lambda g: g.quantile(.99, interpolation="linear")),
        mean_tpot_ms=("tpot_ms", "mean"))
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.5), sharex=True, layout="constrained")
    markers = ("o", "s", "x")
    styles = ("--", "-", ":")
    for i, (stream, title) in enumerate((("bursts", "256 requests in bursts"),
                                         ("paws", "10 requests at 1/s"))):
        for j, (metric, label) in enumerate(METRICS.items()):
            ax = axes[i, j]
            for k, (method, legend) in enumerate(METHODS.items()):
                g = summary[(summary.stream == stream) & (summary.method == method)]
                delta = 100 * (g[metric] / g.loc[g.factor_pct == 100, metric].item() - 1)
                summary.loc[g.index, metric.replace("_ms", "_change_pct")] = delta
                ax.plot(g.factor_pct / 100, delta, marker=markers[k], linestyle=styles[k],
                        markerfacecolor="none", label=legend)
            ax.set_title(f"{label} · {title}", fontsize=10)
            ax.grid(axis="y", alpha=.25)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("Change from baseline (%)")
            if i == 1:
                ax.set_xlabel("Assumed prefill speedup (×)")
            ax.set_xticks([f / 100 for f in FACTORS])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3,
               frameon=False)
    fig.savefig(out / "latency.png", dpi=160)
    plt.close(fig)
    summary.to_csv(out / "latency.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--collect", type=Path, metavar="RUNS")
    args = parser.parse_args()
    args.result.mkdir(exist_ok=True, parents=True)
    if args.collect:
        collect(args.collect, args.result)
    report(args.result)

"""Reduce paired samples and render the selection-control and producer-rate figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def median(x):
    return float(np.median(x))


def paired(left, right):
    d = left - right
    lo, mid, hi = np.quantile(d, [0.25, 0.5, 0.75])
    # Resample complete AB/BA rounds after summing matching round indices
    # across chunks. Both arms of a pair always receive the same bootstrap draw.
    rng = np.random.default_rng(713)
    draws = rng.choice(d, size=(20000, len(d)), replace=True)
    ci_lo, ci_hi = np.quantile(np.median(draws, axis=1), [0.025, 0.975])
    return dict(delta_q25=lo, delta_us=mid, delta_q75=hi, delta_ci_low=ci_lo, delta_ci_high=ci_hi)


def summarize(root, p1):
    summary, phases, sweep = [], [], []
    for path in sorted(root.glob("*-q1024.json")):
        data = json.loads(path.read_text())
        chunks = data["chunks"]
        long = data["route"] != "resident"
        raw = [c["intervals_us"] for c in chunks]
        active = "scan" if long else "resident"
        shape = path.stem.replace("-q1024", "")
        source = json.loads((p1 / f"{shape}.json").read_text())
        visible = sum(c["useful_scores"] for c in chunks)
        assert data["input_sha256"] == source["input_sha256"]
        assert sum(c["visible_sum_u64"] for c in chunks) == int(source["independent_unique_sum"])
        assert visible == source["visible_scores"]
        schedules = np.load(path.with_name(f"{path.stem}-schedule.npz"))
        valid_sampled = 0
        for c in chunks:
            if not long:
                continue
            start = c["first_row"]
            lengths = schedules[f"visible_{start}"]
            prefix = schedules[f"tile_prefix_{start}"]
            samples = schedules[f"sample_slots_{start}"]
            block_tiles = np.diff(np.r_[0, prefix]).repeat(2)
            assert np.all(block_tiles == ((lengths.reshape(-1, 2).max(1) + 127) // 128).repeat(2))
            # chunk_of on the stock schedule maps one 16-key packet per warp.
            for length, tiles, nsamples in set(zip(lengths, block_tiles, samples)):
                selected_blocks = np.count_nonzero((lengths == length) & (block_tiles == tiles) & (samples == nsamples))
                ns = nsamples // 128
                packet_base = np.arange(ns * 8) * int(tiles) // ns * 16
                valid_sampled += selected_blocks * int(np.clip(length - packet_base, 0, 16).sum())

        def series(stage, role):
            return np.sum([r[stage][role] for r in raw], axis=0)

        for stage in raw[0]:
            stock, sink, bypass = (series(stage, r) for r in ("stock", "stock_sink", "bypass"))
            phases.append(dict(shape=shape, stage=stage, stock_us=median(stock),
                               stock_sink_us=median(sink), bypass_us=median(bypass),
                               sink_perturbation_us=median(sink-stock), **paired(sink, bypass)))
        active_samples = {role: series(active, role) for role in raw[0][active]}
        stock, sink, bypass, replay, replay_sink, read = (active_samples[role] for role in (
            "stock", "stock_sink", "bypass", "replay", "replay_sink", "read"))
        # Selection-induced scoring includes actual rescans. An unexecuted
        # fallback launch contributes no scoring time.
        matched = bypass.copy()
        if long:
            matched += series("sample", "bypass")
            for c in chunks:
                if c["fallback_rows"]:
                    matched += np.array(c["intervals_us"]["exact"]["bypass"])
        single = median(source["samples_us"]["unique_fetch"])
        summary.append(dict(shape=shape, rows=data["rows"], unique_scores=visible,
                            sampled_visible_scores=valid_sampled,
                            sampled_tile_lanes=sum(c["sample_tile_lanes"] for c in chunks),
                            rescanned_visible_scores=sum(c["rescan_visible_scores"] for c in chunks),
                            fallback_rows=sum(c["fallback_rows"] for c in chunks),
                            boundary_tie_rows=sum(c["boundary_tie_rows"] for c in chunks),
                            stock_us=median(stock), stock_sink_us=median(sink), bypass_us=median(bypass),
                            **paired(sink,bypass), sink_perturbation_us=median(sink-stock),
                            replay_sink_us=median(replay_sink), read_us=median(read),
                            replay_delta_us=median(replay_sink-read), stock_scores_per_us=visible / median(stock),
                            replay_scores_per_us=visible / median(replay),
                            tail_us=median(chunks[-1]["last_score_to_last_ids_us"]),
                            schedule_bypass_us=median(matched), p1_unique_us=single,
                            schedule_minus_single_us=median(matched)-single))
        if "paced_replay_us" in chunks[0]:
            for interval, arms in chunks[0]["paced_replay_us"].items():
                accept, control = np.array(arms["replay_sink"]), np.array(arms["read"])
                sweep.append(dict(interval_ns=int(interval), accept_us=median(accept),
                                  read_us=median(control), accept_scores_per_us=visible/median(accept),
                                  read_scores_per_us=visible/median(control), **paired(accept,control)))
    write_csv(root / "summary.csv", summary)
    write_csv(root / "phases.csv", phases)
    write_csv(root / "rate-sweep-checksum.csv", sweep)
    pace = json.loads((root / "pace.json").read_text())
    assert pace["scan_score_sum"] == int(json.loads((p1 / "b1-h512k.json").read_text())["independent_unique_sum"])
    nsweep = []
    for interval, arms in pace["sweep"].items():
        accept, control = np.array(arms["paced_selector"]), np.array(arms["paced_read"])
        nsweep.append(dict(interval_ns=int(interval), accept_us=median(accept), read_us=median(control),
                           accept_scores_per_us=pace["scores"]/median(accept),
                           read_scores_per_us=pace["scores"]/median(control), **paired(accept,control)))
    write_csv(root / "rate-sweep.csv", nsweep)
    assert len(summary) == 4
    return summary, nsweep


def plot(root, rows, sweep):
    plt.rcParams.update({"font.size": 9, "axes.spines.right": False, "axes.spines.top": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    x = np.arange(len(rows))
    for i, (key, label, color) in enumerate((("stock_us", "Stock", "#44566d"),
                                             ("stock_sink_us", "Stock + checksum", "#16776e"),
                                             ("bypass_us", "Bypass + checksum", "#dfae57"))):
        left.bar(x + (i - 1) * .24, [r[key] / r["rows"] for r in rows], .23, color=color, label=label)
    left.set_xticks(x, [r["shape"].replace("-", "\n").upper().replace("H", "") for r in rows])
    left.set_ylabel("Scan or resident dispatch (µs/query)")
    left.set_title("Selection on the native score path", loc="left")
    left.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3,
                handlelength=1.0, columnspacing=.8)
    for key, label, marker, color in (("accept_scores_per_us", "Selector", "o", "#16776e"),
                                     ("read_scores_per_us", "Read only", "s", "#dfae57")):
        right.plot([r["interval_ns"]/1000 for r in sweep], [r[key]/1000 for r in sweep], marker=marker,
                   markersize=4, color=color, label=label)
    native = next(r["stock_scores_per_us"] for r in rows if r["shape"] == "b1-h512k")
    right.axhline(native / 1000, color="#44566d", ls="--", lw=1, label="Stock scan")
    right.set_xlabel("Minimum tile release interval per warp (µs)")
    right.set_ylabel("Visible scores/ns")
    right.set_title("Paced score replay · B1 / 512K", loc="left")
    right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.22)
    for ext in ("pdf","png"):
        fig.savefig(root / f"selection.{ext}", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--scoring-results", "--p1", dest="scoring_results", type=Path, default=Path(__file__).resolve().parents[1] / "e1-scoring/results")
    args = parser.parse_args()
    plot(args.results, *summarize(args.results, args.scoring_results))

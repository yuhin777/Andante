"""Read 5090 operator and panel controls plus the single-panel unicast proxy."""

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from statistics import median

from aws_schedule import HISTORY, KEYS, PERIOD, QUERY_COUNT, RING, ROWS

SMS, BATCH = 170, 32
QUERIES = BATCH * QUERY_COUNT
GROUPS = HISTORY // 4 // KEYS
CTAS = QUERIES * 2
SEGMENT = GROUPS // (2 * ROWS)
# Captured kernels include their original allocation overhead. The single-panel
# replay with a reservation is the control paired with the paced joint run.
PANEL_CONTROLS = {1: ("single_r8", 101000), 2: ("retained2", 97936)}


@dataclass(frozen=True)
class Anchor:
    native_ms: float
    fixed_ms: float
    consumer_ms: float
    mhz: float


def load(path):
    return json.loads(path.read_text())


def shape(case):
    assert (case["batch"], case["length"], case["rows_per_request"]) == (BATCH, HISTORY, QUERY_COUNT)
    env = case["environment"]
    assert env["sms"] == SMS and "5090" in env["gpu"]


def panel_ratio(panel, panels):
    """Within-round standalone consumer ratio. Neither kernel measures v1 overlap."""
    name, size = PANEL_CONTROLS[panels]
    attrs = panel["attrs"][name]
    assert attrs["max_ctas_per_sm"] == 1 and attrs["dynamic_bytes"] == size
    assert attrs["static_shared"] == 0 and 0 < attrs["registers"] * 384 <= 65536
    ratios = []
    for row in panel["rounds"]:
        measured, baseline = row[name]["post_ms"], row["original"]["post_ms"]
        assert all(isfinite(x) and x > 0 for x in (measured, baseline))
        ratios.append(measured / baseline)
    assert ratios
    return median(ratios)


def anchors(e1, panel, joint, e3_dir=None, *, panels=2):
    """Keep each native numerator paired with its own nonoverlapped work."""
    shape(e1)
    a, b = e1["marked"], e1["uninstrumented"]
    assert e1["status"] == "ok" and a["replay_hashes"] == b["replay_hashes"]
    for sample in (panel, joint):
        assert sample["verified"] and sample["matched"] == [BATCH] * 3
        assert sample["output_and_lse_hashes"][0] == b["replay_hashes"]["output_sha256"]
    assert panel["output_and_lse_hashes"] == joint["output_and_lse_hashes"]
    assert "5090" in panel["gpu"] and panel["sms"] == SMS
    ratio = panel_ratio(panel, panels)
    native = b["complete"]["samples_us"]
    full, index, post = (a[k]["samples_us"] for k in ("complete", "index", "count_map_attention"))
    assert len(native) == len(full) == len(index) == len(post) == len(b["sm_mhz_after_sample"]) > 0
    assert all(x > y > 0 for x, y in zip(full, index))
    remainder = median(x - y for x, y in zip(full, index))
    clock = median(b["sm_mhz_after_sample"])
    sources = {"E1": Anchor(median(native) / 1000, (remainder - median(post)) / 1000,
                            median(post) * ratio / 1000, clock)}
    if e3_dir:
        stem = "b32-h512k-q1024"
        case = load(e3_dir / (stem + ".json"))
        shape(case)
        assert case["fixture_sha256"] == e1["fixture_sha256"]
        assert case["expected_sha256"] == b["replay_hashes"]
        assert "whole" in case["checked_modes"]
        runs = [row["whole"] for row in case["rounds"]]
        assert runs and all(r["full_us"] > r["tail_us"] > 0 for r in runs)
        with (e3_dir / (stem + "-trace.csv")).open() as f:
            trace, = [row for row in csv.DictReader(f) if row["mode"] == "whole"]
        ready = int(trace["ids_ready_ns"])
        assert ready <= int(trace["attention_start_ns"]) < int(trace["output_ready_ns"])
        scan = (ready - int(trace["index_start_ns"])) / 1e6
        after = (int(trace["output_ready_ns"]) - ready) / 1e6
        whole = median(r["full_us"] for r in runs) / 1000
        prep = median(r["full_us"] - r["tail_us"] for r in runs) / 1000
        assert 0 < prep <= whole - scan - after and 0 < after < whole and scan > 0
        # A cross-replay control at the same design clock. Keep the unexplained
        # interval in a second case rather than silently assigning it to the scan.
        sources["E3"] = Anchor(whole, prep, after * ratio, clock)
        sources["E3_with_residual"] = Anchor(whole, whole - scan - after, after * ratio, clock)
    for source in sources.values():
        assert all(isfinite(x) and x > 0 for x in vars(source).values())
    return sources


def joint_cycles(joint):
    """Normalize the captured single-panel R8/D6 replay to eight queries per SM."""
    assert joint["sm"] == SMS and "5090" in joint["device"]
    by_gap = defaultdict(list)
    for row in joint["samples"]:
        if row["kind"] != "paced" or row["case"] == "idle":
            continue
        streams, gap = joint["cases"][row["case"]]
        if streams != BATCH:
            continue
        assert row["pair_same_sm"] == 0 and row["paired_overlap"] == CTAS // 2
        assert 0 <= row["misses"] <= min(row["retry"], CTAS * (SEGMENT - RING))
        assert row["skipped"] >= 0 and row["total_ms"] >= row["attn_ms"] > 0
        cycles = row["total_ms"] * row["mhz"] * 1000 * SMS * ROWS / QUERIES
        assert isfinite(cycles) and cycles > 0
        by_gap[gap].append((row["rep"], cycles))
    assert by_gap and joint["reps"] > 0
    for samples in by_gap.values():
        assert sorted(i for i, _ in samples) == list(range(joint["reps"]))
    return {g: median(c for _, c in samples) for g, samples in by_gap.items()}


def check_repeats(rows):
    """Reject missing or duplicated rounds within the captured grid."""
    assert rows
    n = max(len(series) for series in rows.values())
    for series in rows.values():
        assert sorted(rep for rep, _ in series) == list(range(n))


def long_cycles(path):
    """Slowest SM of each uninterrupted scan, then median over waves."""
    cycles = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            gap, mixed = int(r["skew"]), int(r["mixed"])
            if gap < -1:  # Exclude the small hot set. Retain disjoint streams at -1.
                continue
            assert int(r["requests"]) == (SMS if gap == -1 else BATCH)
            assert int(r["unique_sms"]) == int(r["validated_ctas"]) == SMS
            assert int(r["common_ns"]) > 0 and int(r["groups"]) == SMS * (GROUPS - RING)
            cost = float(r["cta_cycles_per_group_max"]) * GROUPS
            assert isfinite(cost) and cost >= GROUPS * PERIOD
            cycles[gap, mixed].append((int(r["rep"]), cost))
    check_repeats(cycles)
    return {k: median(c for _, c in v) for k, v in cycles.items()}


def backlog(paths):
    """Use only common distances. One failing round disqualifies that point."""
    grids = []
    for path in paths:
        rows = defaultdict(list)
        with path.open() as f:
            for r in csv.DictReader(f):
                gap = int(r["skew"])
                if gap >= 0 and int(r["mixed"]) == 1:
                    assert int(r["unique_sms"]) == int(r["validated_ctas"]) == SMS
                    assert int(r["requests"]) in (BATCH, SMS // 2) and int(r["common_ns"]) > 0
                    assert int(r["inner_groups"]) == SMS * (GROUPS - 2048)
                    rows[gap].append((int(r["rep"]), int(r["inner_slip_p99"])))
        check_repeats(rows)
        grids.append(rows)
    common = sorted(set.intersection(*(set(grid) for grid in grids)))
    assert common
    return {g: [all(t < PERIOD for _, t in grid[g]) for grid in grids] for g in common}

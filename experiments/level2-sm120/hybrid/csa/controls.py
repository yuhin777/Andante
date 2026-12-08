"""Reduce E1–E3 raw controls and validate independent native consumer repeats."""

from math import isfinite
from statistics import median

from replay import LOOP, inputs, read


def center(values, n):
    if len(values) != n or not all(isfinite(x) and x > 0 for x in values):
        raise ValueError(f"Expected {n} positive event samples")
    return median(values)


RUN = "results/20261204-pr25-39ce381"


def selection(archive, k):
    """Bind the E1/E2 controls to the frozen replay fixture."""
    base = archive / "level1-rtx5090"
    e1 = read(base / "e1-scoring" / RUN / f"data/b32-h{k}k.json")
    e2 = read(base / "e2-selection" / RUN / "captures/andante-p2-matched-5090-20261204T1135Z"
              / f"artifacts/andante-p2-sync/results/b32-h{k}k-q1024.json")
    fixture = read(archive / LOOP / f"fixture/artifacts/data/h{k}/manifest.json")
    identity = fixture["identity"]
    chunks = e2["chunks"]
    n = sum(c["useful_scores"] for c in chunks)
    if not (n == e1["visible_scores"] == fixture["causal_scores"]
            and e1["input_sha256"] == e2["input_sha256"]
            and e2["fixture"] == identity["fixture_sha256"]
            and e2["ids_sha256"] == fixture["tensors"]["ids"]["sha256"]
            and all(c["fallback_rows"] == 0 for c in chunks)
            and sum(c["visible_sum_u64"] for c in chunks) == int(e1["independent_unique_sum"])
            and e1["score_word_sums"]["unique_fetch"] == e1["independent_unique_sum"]):
        raise ValueError("Mismatched independent E1/E2 controls")
    stage = "resident" if k == 128 else "scan"
    samples = [c["intervals_us"][stage]["replay"] for c in chunks]
    if len(chunks) != (1 if k == 128 else 8):
        raise ValueError("Unexpected selection layout")
    # Replay reads the FP32 score array. Its read bandwidth is already included.
    selection_us = center([sum(xs) for xs in zip(*samples, strict=True)], 13)
    cost = dict(score_us=center(e1["samples_us"]["unique_fetch"], 21),
                select_us=selection_us, scores=n, stage=stage)
    return cost, sum(c["boundary_tie_rows"] for c in chunks)


def motivation(archive, k, functional):
    """Check the E3 grouping diagnostic separately from the matched ablations."""
    cost, ties = selection(archive, k)
    base = archive / "level1-rtx5090"
    e3 = read(base / "e3-pipeline" / RUN / f"data/b32-h{k}k-q1024.json")
    fixture = read(archive / LOOP / f"fixture/artifacts/data/h{k}/manifest.json")
    if not (cost["scores"] == functional["causal_scores"]
            and fixture["tensors"]["ids"]["sha256"] == functional["ids_sha256"]
            and e3["fixture_sha256"] == fixture["identity"]["fixture_sha256"]
            and e3["expected_sha256"] == fixture["identity"]["replay_hashes"]):
        raise ValueError("Mismatched E3 or functional controls")
    grouping = {m: center([r[m]["full_us"] for r in e3["rounds"]], 21)
                for m in e3["checked_modes"]}
    if set(grouping) != {"whole", "serial128", "serial512", "overlap128", "overlap512"}:
        raise ValueError("Missing E3 schedule")
    return dict(cost, grouping_us=grouping, tied_rows=ties)


def persistent(archive, k):
    """Use an independent rerun and a schedule-handoff arm to bound transfer."""
    _, trace, median_ms = inputs(archive, k)
    calibration = read(trace / "native.json")["results"]["consumer"]
    repeat = read(archive / LOOP / f"bench07/artifacts/data/h{k}/native.json")["results"]
    for arm in (calibration, repeat["consumer"], repeat["schedule"]):
        if not arm["bit_exact"] or center(arm["samples_ms"], 21) != arm["median_ms"]:
            raise ValueError("Incomplete or invalid persistent control")
    again = repeat["consumer"]["median_ms"]
    handoff = repeat["schedule"]["median_ms"]
    return dict(calibration_ms=median_ms, repeat_ms=again, schedule_ms=handoff,
                mad_ms=calibration["mad_ms"], repeat_error_pct=100 * (median_ms / again - 1),
                schedule_delta_ms=handoff - again,
                sm_mhz_median=median(calibration["sm_mhz"]))

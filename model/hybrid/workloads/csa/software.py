"""Predict the pinned CSA software arms from calibrated services and frozen-ID controls."""

from math import isfinite
from statistics import median

from model.hybrid.workloads.csa import baseline as csa

CLOCK = csa.MHz * 1000
OPT = "weights_pair_vec"
CONTEXTS = tuple(map(str, csa.CONTEXTS))
INDEX_GROUPS = {
    "rows": "setup", "empty_resident": "setup", "exact": "setup",
    "resident_2": "fused_score_select", "sample": "fused_score_select",
    "scan": "fused_score_select", "tau": "standalone_selection",
    "finalize": "standalone_selection",
}


def _arm(prediction, delta=0, *, replacement=None):
    """A terminal event can replace all of count, map and attention only once."""
    times = prediction["cycles"].copy()
    edges = prediction["estimated_edges"]
    tail = times["complete"] - edges["final_write"]
    offset = edges["first_qk"] - times["prepare"]
    if replacement is not None:
        if delta:
            raise ValueError("Cannot transfer a delta onto a replacement")
        times["attention"] = replacement - times["count_and_map"]
        tail = 0  # The replacement event itself proxies the final write.
    else:
        times["attention"] += delta
    if not 0 <= tail < times["attention"] or not 0 <= offset < times["index"]:
        raise ValueError("Invalid software timing boundaries")
    times["consumer"] = times["count_and_map"] + times["attention"]
    times["index_to_output"] = times["index"] + times["consumer"]
    times["complete"] = times["prepare"] + times["index_to_output"]
    times["final_write"] = times["complete"] - tail
    times["sparse"] = times["index_to_output"] - tail - offset
    return dict(times, first_qk_offset=offset, retirement_tail=tail)


def _transfer(k, p, controls, map_prediction=None):
    # A target's own consumer and its complete graph never set the main estimate.
    other = [controls[j] for j in CONTEXTS if j != k]
    delta = round(CLOCK * median(c["paired_delta_ms"] for c in other))
    b1 = _arm(p, delta)
    alternatives = {
        "paired_local": _arm(p, round(CLOCK * controls[k]["paired_delta_ms"])),
        "consumer_local": _arm(p, replacement=round(CLOCK * controls[k]["optimized_ms"])),
        "consumer_cross_context": _arm(p, replacement=round(
            CLOCK * median(c["optimized_ms"] for c in other))),
    }
    if map_prediction is not None:
        alternatives["independent_map"] = _arm(map_prediction, delta)
    return b1, alternatives


def group_index(launches, durations):
    groups = dict(setup=0, fused_score_select=0, standalone_selection=0)
    for grid, duration in zip(launches, durations, strict=True):
        if grid["phase"] == "index":
            groups[INDEX_GROUPS[grid["name"]]] += duration
    return groups


def predict(card, traces, controls, alternative_card=None):
    """Return B0, B1, sensitivity arms and the stock trajectory by context in Ki tokens.

    Each control supplies the paired tuned-minus-stock median and tuned
    consumer median in milliseconds. The alternate card is for the independent
    count-and-map sensitivity only. No full-operator timing enters prediction.
    """
    if set(traces) != set(CONTEXTS) or set(controls) != set(CONTEXTS):
        raise ValueError("Expected traces and frozen controls for all CSA contexts")
    if "map_control" in card:
        raise ValueError("Independent map controls are reserved for sensitivity")
    if alternative_card is not None:
        def fixed_rates(c):
            return {name: rate for name, rate in c["cycles_per_unit"].items()
                    if name not in ("count_ids", "map_batch")}

        if card["anchors"] != alternative_card["anchors"] or fixed_rates(card) != fixed_rates(alternative_card):
            raise ValueError("Independent map sensitivity can only change count and map rates")
    for k in CONTEXTS:
        if traces[k]["identity"]["length"] != int(k) * 1024:
            raise ValueError("Mismatched CSA trace")
        c = controls[k]
        if any(type(c[field]) not in (int, float) or not isfinite(c[field])
               for field in ("paired_delta_ms", "optimized_ms")) or c["optimized_ms"] <= 0:
            raise ValueError("Invalid frozen consumer timing")

    cases = {}
    for k in CONTEXTS:
        prediction = csa.predict(traces[k], card)
        alternate = csa.predict(traces[k], alternative_card) if alternative_card is not None else None
        b1, alternatives = _transfer(k, prediction, controls, alternate)
        launches = prediction["launches"]
        grouped = group_index(launches, [g["end"] - g["start"] for g in launches])
        cases[k] = dict(B0=_arm(prediction), B1=b1, alternatives=alternatives,
                        index_breakdown=grouped, prediction=prediction)
    return cases

#!/usr/bin/env python3
"""Score complete paired SM120 timing records against audit.py output.

Input is a JSON object keyed by b{1,32}-h{128,256}k-q1024. The shape record
carries fixture_sha256, verified_sources, a list of native runs, serial and
pipeline runs, and e2_cycles. Use the same measurement edge for all schedules.
e2_cycles carries A_last, A_A_span, B_last, B_B_span, AB_last, AB_A_span,
AB_B_span, BA_last, BA_A_span and BA_B_span, all whole-batch cycles. These
are the matched independent branch controls, never the dependent operator.

Each run carries name, kind="full-simulation", profile="sparse-5090", rows,
fixture_sha256, ids_sha256 and slots_sha256 as in the hardware audit, and
booleans dynamic_topk, all_outputs_finite, oracle_pass and includes_preparation.
A_cycles, B_cycles and C_cycles are measured wall intervals for the requested
boundaries, including launches and synchronization. The native run named
"whole" additionally records prepare_cycles, count_and_map_cycles and
attention_cycles. It replays the E1 kernels for calibration. The shortest
validated native C determines speedup, including dual-stream alternatives.

Serial and pipeline carry identical hardware_sha256, work_sha256, group_rows
and slots (simultaneous groups). Serial supplies pre_cycles, post_cycles,
producer_cycles and consumer_cycles. These vectors partition the measured
serial interval by group, including overhead. A slot is reusable when its
consumer finishes for ordered-whole-group. With ordered-packed-map,
mapper_cycles is the first part of consumer_cycles. A mapper releases its
bank before attention. Slots counts the number of alternating descriptor
banks used by the schedule. For fused=1 provide a matching unfused
pipeline as the shape's unfused record. Its schedule efficiency is
separate from the additional measured gain from mapper fusion.

Set both error limits explicitly before scoring. Limits apply to E1 durations
and E2 spans, last completion and slowdown (relative percent), and to E2
savings (percentage points). Failed or incomplete evidence never yields a
model speedup. This is a consistency check on counters and validation receipts.
The simulator logs and oracle inputs must be independently retained.
"""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import geometric_mean

from audit import read, require

SHAPES = {f"b{b}-h{h}k-q1024" for b in (1, 32) for h in (128, 256)}
CLOCK_MHZ = 2895


def positive(x):
    return type(x) is int and x > 0


def ideal(serial):
    p, c = serial["producer_cycles"], serial["consumer_cycles"]
    pre, post = serial["pre_cycles"], serial["post_cycles"]
    slots = serial["slots"]
    n = math.ceil(serial["rows"] / serial["group_rows"])
    plan = serial.get("group_plan")
    if plan is not None:
        require(isinstance(plan, list) and all(positive(w) and w <= serial["group_rows"] for w in plan)
                and sum(plan) == serial["rows"], "invalid group plan")
        n = len(plan)
    require(len(p) == len(c) == n and all(positive(v) for v in p + c)
            and positive(slots) and all(type(v) is int and v >= 0 for v in (pre, post))
            and pre + sum(p) + sum(c) + post == serial["C_cycles"], "serial accounting")
    packed = serial.get("delivery") == "ordered-packed-map"
    if packed:
        m = serial["mapper_cycles"]
        require(slots in (1, 2, 4) and len(m) == n and all(type(v) is int and 0 <= v < c[i]
                for i, v in enumerate(m)), "mapper accounting")
    done, releases = [], []
    producer = pre
    for g in range(n):
        release = releases[g - slots] if g >= slots else pre
        producer = max(producer, release) + p[g]
        consumer = max(producer, done[-1] if done else pre)
        done.append(consumer + c[g])
        releases.append(consumer + m[g] if packed else done[-1])
    return done[-1] + post


def validate(run, hw):
    require(run["kind"] == "full-simulation" and run["profile"] == "sparse-5090"
            and run["fixture_sha256"] == hw["fixture_sha256"] and run["rows"] == hw["queries"]
            and all(run[key] == hw["replay_hashes"][key] for key in ("ids_sha256", "slots_sha256"))
            and all(run[k] is True for k in ("dynamic_topk", "all_outputs_finite", "oracle_pass",
                                             "includes_preparation")), f"{run['name']}: unmatched work")
    a, b, c = (run[k + "_cycles"] for k in "ABC")
    require(all(positive(v) for v in (a, b, c)) and a <= b <= c, "invalid A/B/C intervals")


def calibration_errors(hw, whole, e2):
    q = hw["queries"]
    stages = dict(hw["marked_us_per_query"], full=hw["C_us_per_query"])
    errors = {}
    for key, us in stages.items():
        k = {"index": "A", "index_to_output": "B", "full": "C"}.get(key, key)
        cycles = whole[k + "_cycles"]
        require(positive(cycles), key)
        errors[key] = 100 * (cycles / CLOCK_MHZ / q / us - 1)
    require(whole["A_cycles"] + whole["count_and_map_cycles"] + whole["attention_cycles"]
            == whole["B_cycles"] and whole["prepare_cycles"] + whole["B_cycles"]
            == whole["C_cycles"], "whole-batch stage accounting")
    for key, us in hw["e2"].items():
        if key.endswith("_us"):
            cycles = e2[key.removesuffix("_us")]
            require(positive(cycles), key)
            errors[key] = 100 * (cycles / CLOCK_MHZ / us - 1)
    savings = {}
    for mode in ("A", "B", "AB", "BA"):
        for branch in mode:
            span = e2[f"{mode}_{branch}_span"]
            require(span <= e2[mode + "_last"], f"{mode}: branch outlives join")
            if len(mode) == 2:
                key = f"{mode}_{branch}_slowdown"
                slowdown = span / e2[f"{branch}_{branch}_span"]
                errors[key] = 100 * (slowdown / hw["e2"][key] - 1)
        if len(mode) == 2:
            saved = 100 * (1 - e2[mode + "_last"] / (e2["A_last"] + e2["B_last"]))
            savings[mode] = saved - hw["e2"][mode + "_saved_pct"]
    return errors, savings


def score(hw, data, limit, pp_limit):
    native, serial, pipe = data["native"], data["serial"], data["pipeline"]
    for run in [*native, serial, pipe]:
        validate(run, hw)
    by_name = {r["name"]: r for r in native}
    require(len(by_name) == len(native) and {"whole", "dual-stream"} <= by_name.keys(),
            "missing or duplicate Native schedules")
    for k in ("hardware_sha256", "work_sha256"):
        require(serial[k] == pipe[k] and re.fullmatch("[0-9a-f]{64}", serial[k]), k)
    for k in ("group_rows", "slots"):
        require(positive(serial[k]) and serial[k] == pipe[k], k)
    require(serial.get("group_plan") == pipe.get("group_plan"), "different group plans")
    require(serial["delivery"] == pipe["delivery"] and serial["delivery"] in
            ("ordered-whole-group", "ordered-packed-map"), "unsupported dependency")
    require(not serial.get("fused") and pipe.get("fused", 0) in (0, 1), "invalid fusion flag")
    control = data.get("unfused")
    require(bool(pipe.get("fused")) == (control is not None), "missing or extraneous unfused control")
    if control is not None:
        validate(control, hw)
        require(pipe["delivery"] == "ordered-packed-map" and not control.get("fused") and
                all(control[k] == pipe[k] for k in ("hardware_sha256", "work_sha256", "group_rows",
                                                     "slots", "delivery", "prep", "packing", "ptx_sha256"))
                and re.fullmatch("[0-9a-f]{64}", pipe["ptx_sha256"])
                and control.get("group_plan") == pipe.get("group_plan")
                and pipe["packing"] in (1, 2) and pipe["prep"] in (1, 2, 3)
                and len(serial["producer_cycles"]) > pipe["slots"], "unmatched unfused control")
    whole = by_name["whole"]
    errors, savings = calibration_errors(hw, whole, data["e2_cycles"])
    calibrated = max(map(abs, errors.values())) <= limit and max(map(abs, savings.values())) <= pp_limit
    result = dict(calibrated=calibrated, error_pct=errors, savings_error_pp=savings)
    ideal_a = ideal(serial)
    if not calibrated:
        return result
    best = min(native, key=lambda r: r["C_cycles"])
    tn, ts, tp = (r["C_cycles"] for r in (best, serial, pipe))
    # Do not subtract time already hidden by the fastest legal Native schedule twice.
    ideal_n = whole["C_cycles"] - min(whole["A_cycles"], whole["attention_cycles"])
    r = (tn - tp) / (tn - ideal_n) if tn > ideal_n else None
    eta = (ts - tp) / (ts - ideal_a) if ts > ideal_a else None
    result.update(native=best["name"], native_cycles=tn, serial_cycles=ts, pipeline_cycles=tp,
                  native_ideal_cycles=ideal_n, andante_ideal_cycles=ideal_a,
                  native_ideal_speedup=tn/ideal_n, S_total=tn/tp, S_hardware=tn/ts,
                  S_overlap=ts/tp, R=r, eta=eta, requires_ablation=tp < ideal_n or tp < ideal_a,
                  pipeline_full_us=tp/CLOCK_MHZ, pipeline_us_per_query=tp/CLOCK_MHZ/hw["queries"])
    if control is not None:
        tu = control["C_cycles"]
        result.update(eta=None, unfused_cycles=tu, S_schedule_only=ts/tu, S_refill=tu/tp,
                      eta_unfused=(ts-tu)/(ts-ideal_a) if ts > ideal_a else None,
                      requires_ablation=True)
        result["unfused_ideal_cycles"] = result.pop("andante_ideal_cycles")
    return result


def compare(audit, records, limit, pp_limit):
    require(all(math.isfinite(v) and v >= 0 for v in (limit, pp_limit)), "invalid calibration limit")
    require(set(records) <= SHAPES and records, "expected one or more target shapes")
    scores = {}
    for shape, record in records.items():
        require(record["verified_sources"] == audit["verified_sources"], "E1 kernel mismatch")
        scores[shape] = score(audit["shapes"][shape], record, limit, pp_limit)
    output = dict(shapes=scores, missing=sorted(SHAPES - set(records)),
                  max_error_pct=limit, max_savings_error_pp=pp_limit)
    if set(records) == SHAPES and all(s["calibrated"] for s in scores.values()):
        primary = [v for k, v in scores.items() if k.startswith("b1-")]
        require(len({r["pipeline"]["hardware_sha256"] for r in records.values()}) == 1,
                "hardware changed between target shapes")
        output["primary_geomean"] = geometric_mean(s["S_total"] for s in primary)
        output["primary_worst_R"] = (min(s["R"] for s in primary)
                                     if all(s["R"] is not None for s in primary) else None)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("--max-error-pct", required=True, type=float)
    parser.add_argument("--max-savings-error-pp", required=True, type=float)
    args = parser.parse_args()
    print(json.dumps(compare(read(args.audit), read(args.records), args.max_error_pct,
                             args.max_savings_error_pp), indent=2, allow_nan=False))

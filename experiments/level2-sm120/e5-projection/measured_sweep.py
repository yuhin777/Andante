"""Pair verified RTX 5090 Serial measurements with the frozen V7 model sweep."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
from statistics import median

from sweep import BATCHES, GRID, MODELS, OFFSETS, SHAPES, SIZES, check, close, identity, require, write
from confirmed import CASES, digest

REVISION = "8f7ee2b3ec1f9dd37da153352568c39141b46920"
FROZEN = {"by-offset.csv": "3d266796e9208eb027cdb6a7cd081416ebc0caeee9c2038cae219f482210d46b",
          "summary.csv": "6d5294acdf5e840c87a6468950518e64af180456959edf9e62274a188baab132"}
SUPPLEMENT = GRID - set(CASES)
HELD = {("mistral", 131072, 400000), ("glm", 262144, 400000)}
RATIOS = ("native_over_serial", "serial_over_async", "native_over_async")
CONTROLS = ("native_pipeline_us", "native_barrier_us", "native_batched_us", "best_native_us",
            "native_pipeline_over_async", "native_barrier_over_async", "native_batched_over_async",
            "best_native_over_async", "best_native_arm")
STATUSES = ("measured", "oom", "not_run", "missing")


def keyed(path, expected, key=identity):
    rows = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                f"Invalid CSV header in {path}")
        for row in reader:
            require(None not in row and None not in row.values(), f"Malformed row in {path}")
            k = key(row)
            require(k in expected and k not in rows, f"Unexpected or duplicate key {k} in {path}")
            rows[k] = row
    require(rows.keys() == expected, f"Incomplete input {path}")
    return rows


def origin(p, n, o, b):
    if b in (1, BATCHES[n]):
        return "anchor"
    return "heldout" if (p, n, o) in HELD else "supplemental"


def validate(key, old, capture):
    """Only the raw-data verifier may choose eligible measurements."""
    source = origin(*key)
    require(source != "anchor" and identity(capture) == key and capture["source"] == source
            and capture["anchor_sha256"] == old["native_sha256"], f"Unpaired capture {key}")
    status = capture["status"]
    require(status in STATUSES and (source != "heldout" or status == "measured"),
            f"Unexpected capture status {key}")
    duration = capture["native_serial_us"]
    if status == "measured":
        require(math.isfinite(float(duration)) and float(duration) > 0 and not capture["reason"]
                and re.fullmatch("[0-9a-f]{64}", capture["request_sha256"]),
                f"Invalid measured time or request source {key}")
    else:
        require(not duration and capture["reason"].strip(), f"Missing reason or fabricated time {key}")
    if status != "missing":
        require(capture["native_board"] == old["native_board"] == old["service_board"]
                and re.fullmatch("[0-9a-f]{64}", capture["native_sha256"]) and capture["raw"].strip(),
                f"Unverified measurement or failure {key}")
    else:
        require(not any(capture[k] for k in ("native_board", "native_sha256", "raw")),
                f"Unexpected raw data on missing row {key}")


def differences(row, old, time):
    """Difference of like-for-like medians in summary, individual pairs elsewhere."""
    row["original_native_source"] = old["native_source"]
    for field in (time, *RATIOS):
        row["original_" + field] = old[field]
        new = row[field]
        diff = float(new) - float(old[field]) if new != "" else ""
        row["delta_" + field] = diff
        row["change_pct_" + field] = 100 * diff / float(old[field]) if diff != "" else ""


def no_control(row):
    for field in CONTROLS:
        if field in row:
            row[field] = ""
    row["best_native_source"] = "unavailable"


def pair(old, capture):
    key = identity(old)
    p, n, _, b = key
    source = origin(*key)
    require(old["scenario"] == "nominal" and old["model_version"] == "V7"
            and old["async_source"] == "V7 model" and old["native_arm"] == "serial"
            and old["model"] == MODELS[p] and int(old["anchor_batch"]) == BATCHES[n]
            and (old["native_source"] == "measured") == (source == "anchor")
            and (capture is None) == (source == "anchor"), f"Wrong V7 point {key}")
    serial, elapsed = float(old["serial_us"]), float(old["async_us"])
    close(serial / elapsed, old["serial_over_async"], key)
    if b == 1:
        close(serial, elapsed, key)
    row = dict(old, native_origin=source, anchor_sha256=old["native_sha256"],
               request_sha256="", raw="", reason="")
    if capture is not None:
        validate(key, old, capture)
        row.update({k: capture[k] for k in ("request_sha256", "raw", "reason", "native_board", "native_sha256")})
        measured = capture["status"] == "measured"
        t = capture["native_serial_us"]
        row.update(native_status=capture["status"], native_source="measured" if measured else "unavailable",
                   native_us=t, native_over_serial=float(t) / serial if measured else "",
                   native_over_async=float(t) / elapsed if measured else "")
        no_control(row)
    else:
        close(old["native_us"], old["native_b1_us" if b == 1 else "native_target_us"], key)
        close(float(old["native_us"]) / serial, old["native_over_serial"], key)
    if row["native_status"] == "measured":
        close(float(row["native_over_serial"]) * float(row["serial_over_async"]), row["native_over_async"], key)
    differences(row, old, "native_us")
    return row


def coverage(statuses, sources):
    """Return source and status counts without pooling policies or dropping failures."""
    require(len(statuses) == len(sources) == len(OFFSETS) and all(s in STATUSES for s in statuses),
            "Invalid offset statuses")
    return dict(native_origin="+".join(sorted(set(sources))),
                **{s + "_offsets": statuses.count(s) for s in STATUSES},
                **{s + "_offsets": sources.count(s) for s in ("anchor", "heldout", "supplemental")})


def reduce_offsets(old, rows):
    p, n, b = old["profile"], int(old["length"]), int(old["batch"])
    require([identity(r) for r in rows] == [(p, n, o, b) for o in OFFSETS], "Offset mismatch")
    status = [r["native_status"] for r in rows]
    counts = coverage(status, [r["native_origin"] for r in rows])
    full = counts["measured_offsets"] == len(OFFSETS)
    anchor = b in (1, BATCHES[n])
    row = dict(old, **counts, native_status="measured" if full else "incomplete",
               **{f"status_{o}": s for o, s in zip(OFFSETS, status, strict=True)})
    for k in ("serial_over_async", "serial_us", "async_us"):
        close(median(float(r[k]) for r in rows), old["async_median_us" if k == "async_us" else k], k)
    if not anchor:
        no_control(row)
        row["native_source"] = "measured" if full else "unavailable"
        for k in ("native_us", "native_over_serial", "native_over_async"):
            field = "native_median_us" if k == "native_us" else k
            row[field] = median(float(r[k]) for r in rows) if full else ""
        for field, fn in (("ratio_min", min), ("ratio_max", max)):
            row[field] = fn(float(r["native_over_async"]) for r in rows) if full else ""
    else:
        require(full and counts["anchor_offsets"] == 3, "Incomplete measured anchor")
        for k in ("native_over_serial", "native_over_async", "best_native_over_async"):
            close(median(float(r[k]) for r in rows), old[k], k)
    differences(row, old, "native_median_us")
    return row


def deficit(row, metric):
    """Account for the denominator's excess time on one matched offset."""
    key = identity(row)
    numerator, denominator = metric.split("_over_")
    if numerator == "serial":
        source, arm = "V7 model", "andante_serial"
    else:
        require(row["native_source"] == row["native_status"] == "measured",
                f"Unmeasured reference {key}")
        if numerator == "best_native":
            require(key in CASES and row["native_origin"] == "anchor"
                    and row["best_native_source"] == "measured", f"Unavailable control {key}")
        source, arm = "measured", row[numerator + "_arm"]

    ref, total = float(row[numerator + "_us"]), float(row[denominator + "_us"])
    ratio = float(row[metric])
    require(0 < ref < total and 0 < ratio < 1, f"Expected a deficit {metric} {key}")
    close(ref / total, ratio, key)
    main, control = float(row["main_floor_us"]), float(row["dispatch_us"])
    wait = float(row["async_main_loss_us"]) if denominator == "async" else 0.
    core = float(row[denominator + "_core_us"])
    exposed = core - main - wait
    budget, delta = ref - main, total - ref
    require(main > 0 and min(wait, control, exposed) >= 0 and float(row["conversion_us"]) == 0,
            f"Invalid V7 service partition {key}")
    if denominator == "async":
        close(main + wait, row["async_main_busy_us"], key)
    close(core + control, total, key)
    close(exposed + wait + control - budget, delta, key)
    if numerator == "serial":
        # The same dispatch cost appears on both sides of S/A.
        close(core - float(row["serial_core_us"]), delta, key)

    if ref < main:
        reason = "The reference takes less time than isolated Main alone"
    elif denominator == "serial":
        reason = "Serial execution exposes the full scan and handoff"
    elif key[-1] == 1:
        reason = "The single request exposes the full scan and handoff"
    elif wait >= delta:
        reason = "Main's shared-port wait covers the deficit"
    else:
        reason = "Scan and join time remains exposed outside Main"
    if numerator == "serial":
        reason += ". Both arms pay the same dispatch charge, which cancels"
    elif control >= delta:
        reason += ". The deficit is within the dispatch charge"
    if numerator == "best_native":
        reason += f". The competing policy is {arm}"
    return dict(**{k: row[k] for k in ("profile", "length", "batch", "offset", "model_version",
                                      "native_source", "native_origin", "native_status")},
                metric=metric, ratio=ratio, reference=numerator, reference_source=source, arm=arm,
                denominator=denominator, reason=reason, deficit_us=delta, ref_us=ref, total_us=total,
                solo_main_us=main, ref_above_solo_main_us=budget, exposed_us=exposed,
                main_wait_us=wait, control_us=control, common_control_us=control if numerator == "serial" else 0.)


def shortfalls(rows, point):
    """A group can have individual losses even when its Native median is missing."""
    individual, middle = [], []
    for metric in (*RATIOS, "best_native_over_async"):
        available = [r for r in rows if r[metric] != ""]
        require((len(available) == len(OFFSETS)) == (point[metric] != ""),
                f"Inconsistent coverage for {metric}")
        individual.extend(deficit(r, metric) for r in available if float(r[metric]) < 1)
        if point[metric] != "" and float(point[metric]) < 1:
            row = sorted(available, key=lambda r: (float(r[metric]), int(r["offset"])))[1]
            close(row[metric], point[metric], identity(row))
            middle.append(deficit(row, metric))
    return individual, middle


def report(frozen, supplemental, out):
    for name, sha in FROZEN.items():
        check(frozen / name, sha)
    old = keyed(frozen / "by-offset.csv", GRID)
    shapes = {(p, n, b) for p, n in SHAPES for b in SIZES}
    summary = keyed(frozen / "summary.csv", shapes, lambda r: (r["profile"], int(r["length"]), int(r["batch"])))
    captures = keyed(supplemental, SUPPLEMENT)
    paired, reduced, losses, below = [], [], [], []
    for (p, n, b), base in summary.items():
        rows = []
        for offset in OFFSETS:
            key = p, n, offset, b
            rows.append(pair(old[key], captures.get(key)))
        paired.extend(rows)
        point = reduce_offsets(base, rows)
        reduced.append(point)
        individual, middle = shortfalls(rows, point)
        losses.extend(individual)
        below.extend(middle)
    out.mkdir(parents=True)
    write(out, "by-offset.csv", paired)
    write(out, "summary.csv", reduced)
    if losses:
        write(out, "losses.csv", losses)
    if below:
        write(out, "below-parity.csv", below)
    gaps = [r for r in paired if r["native_status"] != "measured"]
    if gaps:
        write(out, "gaps.csv", gaps)
    record = dict(revision=REVISION, frozen=FROZEN, supplemental_sha256=digest(supplemental),
                  offsets=Counter(r["native_status"] for r in paired),
                  sources=Counter(r["native_origin"] for r in paired),
                  losses=Counter(r["metric"] for r in losses),
                  below_parity=Counter(r["metric"] for r in below),
                  shapes=Counter(r["native_status"] for r in reduced))
    (out / "inputs.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path, help="V7 tables directory at 8f7ee2b")
    parser.add_argument("supplemental", type=Path, help="Validated E4 supplemental.csv")
    parser.add_argument("out", type=Path, help="New output directory")
    args = parser.parse_args()
    report(args.frozen, args.supplemental, args.out)

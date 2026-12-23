"""V7 prepared-input projection and versioned V6 differences for E5 and E9."""

import argparse
import json
from math import isfinite
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys

import sweep
import tile_audit
from audit_inputs import OLD_SHA, SCAN_SHA, read, verify_inputs
from confirmed import BATCHES, KEYS, OFFSETS, SHAPES, check, close, digest, identity, require, write
from finite import SCORE_SHA256

HERE = Path(__file__).resolve().parent
DESIGN = Path("e07-design-space/results")
AUDIT = "20261221-model-audit"
OLD = DESIGN / "20261221-batch-sweep/remote/jobs/sweep16/fetched/artifacts/evidence/study"
NATIVE = Path("e05-operator/results")
ARMS = ("serial", "pipeline", "barrier", "batched")
RATIOS = ("native_over_serial", "serial_over_async", "native_over_async", "best_native_over_async")
FIELDS = ("serial_us", "best_native_us", "native_pipeline_us", "native_barrier_us", "native_batched_us")


def stage(archive, out):
    sweep.prepare(archive, out)
    counters = archive / DESIGN / AUDIT / "calibration/counters.csv"
    verify_inputs(archive / NATIVE / AUDIT, counters, out)
    scan = archive / NATIVE / "20261212-cim-key-reuse/counters.csv"
    check(scan, SCAN_SHA)
    old = archive / OLD / "batches.csv"
    check(old, OLD_SHA)
    for source, name in ((scan, "scan.csv"), (old, "v6.csv"), (counters, "counters.csv")):
        shutil.copyfile(source, out / name)
    for name in ("grid.py", "audit_inputs.py", "tile_audit.py"):
        shutil.copyfile(HERE / name, out / name)
    root = HERE.parents[2]
    files = ("sm120/__init__.py", "sm120/model", "sm120/test/test_main.cpp",
             "experiments/level2-sm120/e07-design-space/sram-cim")
    for part in files:
        src = root / part
        for path in (src.rglob("*") if src.is_dir() else [src]):
            if (path.is_file() and (path.suffix in (".py", ".hpp", ".cpp") or path.name == "Makefile")
                    and "build" not in path.relative_to(root).parts):
                dest = out / "v7" / path.relative_to(root)
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(path, dest)
    manifest = {str(f.relative_to(out)): digest(f) for f in sorted(out.rglob("*")) if f.is_file()}
    (out / "v7-inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")


def verify(root):
    for path, sha in json.loads((root / "v7-inputs.json").read_bytes()).items():
        check(root / path, sha)
    check(root / "scan.csv", SCAN_SHA)
    check(root / "v6.csv", OLD_SHA)
    check(root / "scores.bin", SCORE_SHA256)
    return sweep.anchors(root)


def native(key, ref):
    p, n, offset, b = key
    one, full = [ref[p, n, offset, size] for size in (1, BATCHES[n])]
    times = {}
    for arm in ARMS:
        field = "native_us" if arm == "serial" else "native_" + arm + "_us"
        times[arm], kind = sweep.native_time(b, BATCHES[n], float(one[field]), float(full[field]))
    fastest = min(times, key=times.get)
    if kind == "measured":
        require(ref[key]["best_native_arm"] == fastest, f"Changed fastest arm at {key}")
        close(times[fastest], ref[key]["best_native_us"], key)
    return dict(profile=p, length=n, offset=offset, batch=b, scenario="nominal", model=sweep.MODELS[p],
                anchor_batch=BATCHES[n], native_b1_us=float(one["native_us"]),
                native_target_us=float(full["native_us"]), rows_per_request=1024,
                native_source=kind, native_status=kind, native_arm="serial", native_us=times["serial"],
                native_pipeline_us=times["pipeline"], native_barrier_us=times["barrier"],
                native_batched_us=times["batched"], best_native_arm=fastest, best_native_us=times[fastest],
                best_native_source="measured" if kind == "measured" else "estimated policy envelope",
                model_version="V7", async_source="V7 model", native_board=one["native_board"],
                **{k: one[k] for k in ("service_board", "trace_board", "native_sha256",
                                       "trace_sha256", "calibration_sha256")})


def audit_timeline(key, raw, events):
    for arm in ("serial", "async"):
        seq = [events[*key, "nominal", arm, i] for i in range(key[-1])]
        require(all(isfinite(v) and v >= 0 for t in seq for v in t.values()), "Invalid event time")
        close(min(t["scan_us"] for t in seq), 0, key)
        close(raw["prepare_us"], 0, key)
        close(raw[arm + "_stores"], raw["id_write_bytes"], key)
        close(raw[arm + "_first_us"], min(t["complete_us"] for t in seq), key)
        close(raw[arm + "_index_to_visible_us"], max(t["visible_us"] for t in seq), key)
        if arm == "serial" or key[-1] == 1:
            close(raw[arm + "_overlap_us"], 0, key)
        tile_audit.timeline(raw, seq, arm)
        busy = sum(t["complete_us"] - t["consume_us"] for t in seq)
        close(busy, raw[arm + "_main_busy_us"], key)
        require(all(0 <= float(raw[arm + "_peak_" + k]) <= 1 + 1e-9 for k in ("dram", "l2")),
                "Bandwidth exceeded")
        for link, column in (("l2", "bytes"), ("dram", "external_bytes")):
            close(raw[f"{arm}_main_{link}"], raw[f"main_{column}"], key)
            close(float(raw[f"{arm}_scan_{link}"]) + float(raw[arm + "_stores"]),
                  raw[f"index_{column}"], key)
    close(raw["conversion_us"], 0, key)
    close(raw["serial_main_loss_us"], 0, key)
    if key[-1] == 1:
        close(raw["serial_us"], raw["async_us"], key)
        close(raw["async_main_loss_us"], 0, key)


def compare(row, current, old, layout, control, probe):
    k = identity(row)
    for field, source in (("service_board", "board"), ("calibration_sha256", "sha256"),
                          ("trace_board", "trace_board"), ("trace_sha256", "trace_sha256")):
        require(row[field] == current[source] == old[source], f"Changed provenance {k}")
    require(current["model_version"] == "V7" and current["scenario"] == old["scenario"] == "nominal",
            "Unexpected model or traffic scenario")
    serial, elapsed = (float(current[x]) for x in ("serial_us", "async_us"))
    row.update(serial_us=serial, async_us=elapsed, native_over_serial=row["native_us"] / serial,
               serial_over_async=serial / elapsed, native_over_async=row["native_us"] / elapsed,
               best_native_over_async=row["best_native_us"] / elapsed)
    for arm in ARMS[1:]:
        row[f"native_{arm}_over_async"] = row[f"native_{arm}_us"] / elapsed
    for x in ("serial_us", "async_us", "serial_core_us", "async_core_us",
              "async_overlap_us", "async_main_loss_us", "async_scan_loss_us", "conversion_us",
              "dispatch_us", "index_floor_us", "main_floor_us", "main_external_bytes",
              "main_bytes", "index_external_bytes", "index_bytes"):
        row["v6_" + x] = float(old[x])
        row[x] = float(current[x])
    for x in ("async_index_to_visible_us", "async_main_busy_us", "async_scan_joint", "async_scan_alone",
              "async_main_joint", "async_l2_busy", "async_dram_busy", "async_peak_l2", "async_peak_dram",
              "async_peak_scans", "async_scan_utilization", "async_first_us", "main_logical_bytes",
              "l2_excess_bytes", "dram_excess_bytes", "join_cycles", "tile_launch_cycles", "stop_cycles"):
        row[x] = float(current[x])
    row.update(v6_native_over_async=row["native_us"] / row["v6_async_us"],
               fallback_us=elapsed + float(current["fallback_conversion_us"]),
               old_allowance_us=row["async_core_us"] + row["v6_dispatch_us"],
               submit_only_us=row["async_core_us"] + float(control["submit_us"]),
               control_p95_us=row["async_core_us"] + float(control["chain_p95_us"]),
               isolated_native_index_us=probe, layout_sha256=layout["layout_sha256"])
    close(row["dispatch_us"], control["chain_us"], k)
    close(row["main_floor_us"], row["v6_main_floor_us"], k)
    close(row["native_over_serial"] * row["serial_over_async"], row["native_over_async"], k)
    return row


def solo(row, layout):
    ref = row["main_floor_us"]
    return dict(**{k: row[k] for k in ("profile", "length", "offset", "calibration_sha256",
                                      "layout_sha256", "isolated_native_index_us")},
                calibrated_us=ref, v6_us=ref + row["v6_async_main_loss_us"],
                v6_error_pct=100 * row["v6_async_main_loss_us"] / ref,
                v7_us=row["async_main_busy_us"], v7_error_pct=100 * (row["async_main_busy_us"] / ref - 1),
                separate_probe_us=layout["native_main_us"],
                probe_delta_pct=100 * (float(layout["native_main_us"]) / ref - 1),
                proxy_dram_excess_bytes=row["dram_excess_bytes"],
                proxy_l2_excess_bytes=row["l2_excess_bytes"])


def losses(row):
    # Exact additive time partition. Main gaps contain any non-overlapped
    # scan, visibility, join and producer tail (including the initial fill).
    for label, ref in (("native", row["native_us"]), ("best_native", row["best_native_us"])):
        if ref < row["async_us"]:
            gaps = row["async_core_us"] - row["async_main_busy_us"]
            budget = ref - row["main_floor_us"]
            delta = row["async_us"] - ref
            close(gaps + row["async_main_loss_us"] + row["dispatch_us"] - budget, delta, identity(row))
            cause = "no cross-request overlap" if row["batch"] == 1 else "exposed scan and join gaps"
            if row["async_main_loss_us"] >= delta:
                cause = "shared-port Main stalls exceed the deficit"
            elif row["dispatch_us"] >= delta:
                cause = "sensitive to the control proxy"
            yield dict(**{k: row[k] for k in ("profile", "length", "batch", "offset", "native_source")},
                       reference=label, arm=row["native_arm"] if label == "native" else row["best_native_arm"],
                       speedup=ref / row["async_us"], deficit_us=delta, reason=cause,
                       reference_budget_above_solo_main_us=budget, exposed_gaps_us=gaps,
                       main_increment_us=row["async_main_loss_us"], control_us=row["dispatch_us"])


def deficits(group, point):
    """Explain every ratio below parity at the actual median offset."""
    for label in RATIOS:
        if point[label] >= 1:
            continue
        row = sorted(group, key=lambda r: r[label])[1]
        numerator, denominator = label.split("_over_")
        ref, total = row[numerator + "_us"], row[denominator + "_us"]
        close(ref / total, point[label], identity(row))
        main = row["main_floor_us"]
        lost = row["async_main_loss_us"] if denominator == "async" else 0.
        exposed = row[denominator + "_core_us"] - main - lost
        available = ref - main
        delta = total - ref
        control = row["dispatch_us"]
        close(exposed + lost + control - available, delta, identity(row))
        if denominator == "serial":
            reason = "The serial scan and handoff exceed Native's time above Main"
        elif row["batch"] == 1:
            reason = "The single request exposes the complete scan and handoff"
        elif lost >= delta:
            reason = "Main's shared-port wait exceeds the time deficit"
        else:
            reason = "Scan and join time remains exposed outside Main"
        if control >= delta and numerator != "serial":
            reason += ". The deficit is within the control charge"
        if numerator == "best_native":
            reason += f". The competing policy is {row['best_native_arm']}"
        yield dict(**{k: row[k] for k in ("profile", "length", "batch", "offset", "native_source")},
                   metric=label, ratio=point[label], reason=reason, deficit_us=delta,
                   ref_above_solo_main_us=available, exposed_us=exposed, main_wait_us=lost,
                   control_us=control, model_version="V7")


def report(root, study, out):
    services, ref = verify(root)
    batches, events = sweep.read_study(study)
    old = {identity(r): r for r in read(root / "v6.csv")}
    controls = {int(r["batch"]): r for r in read(root / "control.csv")}
    layouts = {(r["profile"], int(r["length"]), int(r["offset"])): r for r in read(root / "layout.csv")}
    require(set(layouts) == set(KEYS) and set(old) == sweep.GRID, "Incomplete layout or history")
    rows, summary, targets, isolated, negatives = [], [], [], [], []
    shortfalls = []
    for p, n in SHAPES:
        for b in sweep.SIZES:
            group = []
            for o in OFFSETS:
                k = p, n, o, b
                layout = layouts[k[:3]]
                raw = batches[k]
                audit_timeline(k, raw, events)
                close(raw["main_floor_us"], b * services[k[:3]]["consumer_us"], k)
                close(raw["serial_core_us"], b * float(batches[p, n, o, 1]["serial_core_us"]), k)
                if b == 1:
                    t = json.loads((root / f"e4/confirmed/{o}/{n}/{p}/run.json").read_bytes())
                    layout["index_probe"] = median(r["index_us"] for r in t["cases"][0]["samples"]
                                                    if r["arm"] == "serial")
                row = compare(native(k, ref), raw, old[k], layout, controls[b], layout["index_probe"])
                group.append(row)
                negatives.extend(losses(row))
                if b == 1:
                    isolated.append(solo(row, layout))
                if row["native_source"] == "measured":
                    anchor = dict(ref[k])
                    anchor.update(row)
                    for field in tuple(anchor):
                        if field.startswith("prior_native") and field.endswith("_over_async"):
                            anchor[field] = float(anchor[field.replace("_over_async", "_us")]) / row["async_us"]
                    targets.append(anchor)
            rows.extend(group)
            point = sweep.reduce_offsets(group)
            point["best_native_source"] = group[0]["best_native_source"]
            for field in (*RATIOS, *FIELDS, "v6_native_over_async", "v6_async_us", "dispatch_us",
                          "async_main_loss_us", "async_index_to_visible_us", "async_scan_utilization"):
                point[field] = median(x[field] for x in group)
            shortfalls.extend(deficits(group, point))
            summary.append(point)
    out.mkdir()
    (out / "anchors").mkdir()
    write(out, "by-offset.csv", rows)
    write(out, "summary.csv", summary)
    write(out, "solo.csv", isolated)
    if shortfalls:
        write(out, "below-parity.csv", shortfalls)
    if negatives:
        write(out, "losses.csv", negatives)
    write(out / "anchors", "by-offset.csv", targets)


def run(root, jobs):
    verify(root)
    source = root / "v7"
    module = source / "experiments/level2-sm120/e07-design-space/sram-cim"
    env = dict(os.environ, PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(["make", "-C", "sm120/model/runtime", "test"], cwd=source, env=env, check=True)
    subprocess.run([sys.executable, "-B", module / "grid_batch.py", root, root / "study",
                    "--jobs", str(jobs), "--sensitivity"], cwd=source, env=env, check=True)
    report(root, root / "study", root / "tables")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    s = actions.add_parser("stage")
    s.add_argument("archive", type=Path)
    s.add_argument("out", type=Path)
    r = actions.add_parser("run")
    r.add_argument("root", type=Path)
    r.add_argument("--jobs", type=int, default=1)
    a = actions.add_parser("report")
    for name in ("root", "study", "out"):
        a.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.action == "stage":
        stage(args.archive, args.out)
    elif args.action == "run":
        run(args.root.resolve(), args.jobs)
    else:
        report(args.root, args.study, args.out)

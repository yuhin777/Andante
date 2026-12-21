"""E5 nominal batch sweep. Measure two Native anchors and model every Async batch."""

import argparse
import csv
import math
from pathlib import Path
import shutil
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from confirmed import (BATCHES, CASES, KEYS, OFFSETS, SHAPES, check, close, identity, records,
                       require, write)
from finite import ARMS, point, run_engine, stage, verify

REFERENCE = Path("e07-design-space/results/20261221-request-serial")
E4_SHA = "ff4ab3cbadab89231b1bc4a2c5566e0fba7dc975a99c9c0c89d4995dbf07b10a"
E5_SHA = "580ee182230236072c8fa5474a3b8e20291f46fae0659f2fb4d21174514d3d03"
SIZES = range(1, 17)
GRID = {(*key, b) for key in KEYS for b in SIZES}
MODELS = {"csa": "DeepSeek-V4-Flash", "glm": "GLM-5.3-Flash", "ernie": "ERNIE-5.5-Flash-Preview",
          "kimi": "Kimi K3.1 Pro", "mistral": "Mistral Large 4", "ax": "A.X-K2", "dots_bf": "dots3-note-prev"}


def native_time(batch, target, one, full):
    """Estimate the incremental request cost only within one matched offset."""
    require(batch in SIZES and target in BATCHES.values() and math.isfinite(full)
            and 0 < one < full, "Invalid request-serial anchors or batch")
    if batch in (1, target):
        return (one if batch == 1 else full), "measured"
    estimate = one + (batch - 1) * (full - one) / (target - 1)
    return estimate, "interpolated" if batch < target else "extrapolated"


def prepare(archive, out):
    # Recheck the E4 table against both capture sets before staging the model.
    sys.path.insert(0, str(HERE.parent / "e4-operator"))
    from matched import validate
    ref = archive / REFERENCE
    check(ref / "e4/by-offset.csv", E4_SHA)
    check(ref / "e5/by-offset.csv", E5_SHA)
    validate(archive, ref / "e4")
    stage(archive, ref / "e4", out)
    shutil.copyfile(ref / "e5/by-offset.csv", out / "anchors.csv")
    shutil.copyfile(HERE.parent / "e07-design-space/sram-cim/prepared_batch.py", out / "prepared_batch.py")
    shutil.copyfile(__file__, out / "sweep.py")


def anchors(root):
    check(root / "e4/by-offset.csv", E4_SHA)
    check(root / "anchors.csv", E5_SHA)
    services, measured = verify(root, root / "e4")
    ref = records(root / "anchors.csv")
    require(set(ref) == set(CASES), "Missing E5 reference")
    for key, row in ref.items():
        e4 = measured[key]
        require(row["scenario"] == "nominal" and row["native_status"] == "measured"
                and row["native_arm"] == e4["native_arm"] == "serial"
                and all(row[k] == e4[k] for k in ("native_sha256", "calibration_sha256",
                                                   "trace_sha256", "native_board")), f"Wrong E5 source {key}")
        close(row["native_us"], e4["native_serial_us"], key)
    return services, ref


def read_study(study):
    batches, events = {}, {}
    for name in ("batches", "timelines"):
        with (study / (name + ".csv")).open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = identity(row)
                require(key in GRID and row["scenario"] == "nominal", f"Wrong sweep point {key}")
                if name == "batches":
                    require(key not in batches, f"Duplicate sweep point {key}")
                    batches[key] = row
                else:
                    arm, i = row["arm"], int(row["request"])
                    event = (*key, "nominal", arm, i)
                    require(arm in ARMS and 0 <= i < key[-1] and event not in events,
                            f"Invalid request event {event}")
                    events[event] = {k: float(v) for k, v in row.items() if k.endswith("_us")}
    require(set(batches) == GRID and len(events) == len(ARMS) * sum(k[-1] for k in GRID),
            "Incomplete nominal sweep")
    return batches, events


def compare(key, model, ref):
    p, n, offset, batch = key
    target = BATCHES[n]
    first, last = ref[p, n, offset, 1], ref[p, n, offset, target]
    one, full = float(first["native_us"]), float(last["native_us"])
    native, kind = native_time(batch, target, one, full)
    serial, elapsed = model["serial_us"], model["async_us"]
    close(serial, batch * float(first["serial_us"]), key)
    ratio = native / elapsed
    if kind == "measured":
        close(elapsed, ref[key]["async_us"], key)
        close(ratio, ref[key]["native_over_async"], key)
    return dict(profile=p, model=MODELS[p], length=n, batch=batch, offset=offset, scenario="nominal",
                rows_per_request=1024, native_arm="serial", native_source=kind, native_us=native,
                async_source="V6 model", async_us=elapsed, native_over_async=ratio,
                anchor_batch=target, native_b1_us=one, native_target_us=full,
                native_sha256=first["native_sha256"], calibration_sha256=first["calibration_sha256"],
                trace_sha256=first["trace_sha256"])


def reduce_offsets(rows):
    sample = rows[0]
    fields = ("profile", "model", "length", "batch", "scenario", "rows_per_request", "native_arm",
              "native_source", "async_source", "anchor_batch")
    require(sorted(r["offset"] for r in rows) == sorted(OFFSETS)
            and all(r[k] == sample[k] for r in rows for k in fields), "Mismatched offsets")
    ratios = [r["native_over_async"] for r in rows]
    return dict({f: sample[f] for f in fields}, offsets=len(rows),
                native_median_us=median(r["native_us"] for r in rows),
                async_median_us=median(r["async_us"] for r in rows),
                native_over_async=median(ratios), ratio_min=min(ratios), ratio_max=max(ratios))


def report(root, study, out):
    services, ref = anchors(root)
    batches, events = read_study(study)
    rows, summary = [], []
    for p, n in SHAPES:
        for batch in SIZES:
            group = []
            for offset in OFFSETS:
                key = p, n, offset, batch
                raw, service = batches[key], services[key[:3]]
                require(raw["trace_sha256"] == service["trace_sha256"]
                        and raw["trace_board"] == service["trace_board"], f"Wrong trace {key}")
                model = point(raw, events, service, key, "nominal")
                group.append(compare(key, model, ref))
            rows.extend(group)
            summary.append(reduce_offsets(group))
    out.mkdir(parents=True)
    write(out, "by-offset.csv", rows)
    write(out, "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    prepare_cmd = cmd.add_parser("stage", help="Verify the E4 and E5 inputs and stage a CPU replay")
    prepare_cmd.add_argument("archive", type=Path)
    prepare_cmd.add_argument("out", type=Path)
    run = cmd.add_parser("run", help="Replay all nominal batches on the CPU")
    run.add_argument("root", type=Path)
    run.add_argument("--jobs", type=int, default=1)
    audit = cmd.add_parser("report", help="Check the raw replay and recompute both tables")
    audit.add_argument("root", type=Path)
    audit.add_argument("study", type=Path)
    audit.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.action == "stage":
        prepare(args.archive, args.out)
    elif args.action == "run":
        root = args.root.resolve()
        anchors(root)
        run_engine(root, args.jobs, sweep_driver=root / "prepared_batch.py")
        report(root, root / "study", root / "sweep")
    else:
        report(args.root, args.study, args.out)

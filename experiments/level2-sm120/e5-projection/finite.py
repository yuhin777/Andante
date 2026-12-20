"""Check service identities, model timelines and whole-batch ratios before aggregation."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tarfile

from confirmed import (BATCHES, BATCH_STUDY, KEYS, OFFSETS, SHAPES, check, close, native_reference,
                       records, require, write)

MODEL = "2241b4131407bf8ce06325fee4ff76d6dea49722"
INPUTS = {
    "source.tar.gz": "fec7bc35a4ebac4b0f8f3e0ac52acdaf739e3de03c98ad54c1770d0c10aaec27",
    "fixture.json": "292d308a6a45c3bcc89eae39e083379e1dba986cceba0218e47a54101517334a",
}
OUTPUTS = {
    "batches.csv": "e6fbb1d2e6f3f11a3f50f998879ecfd8b4eeb6eda7dbe02f85c4593d7d4071ca",
    "timelines.csv": "0206b32993c207803fd9b06f07c21f30373e80cb8aa426d436a16cfddf756187",
}
SCORES = BATCH_STUDY.parent / "20261213-sm120-v4-only/verified/artifacts/out/scores.bin"
SCORE_SHA256 = "08917de26296f3206b1bb562514138896892d19e1a47f5c089c0aebc2a85f3d9"
SCENARIOS = ("nominal", "cold")
ARMS = ("serial", "async")
FIELDS = ("native_serial_us", "native_pipeline_us", "prepare_us", "index_us", "consumer_us",
          "conversion_us", "b1_complete_unmarked_us", "b1_complete_marked_us", "b1_sparse_us")


def identity(row):
    return row["profile"], int(row["length"]), int(row["offset"])


def verify(bundle, operator):
    require((bundle / "revision.txt").read_text().strip() == MODEL, "Different finite model revision")
    for name, digest in INPUTS.items():
        check(bundle / name, digest)
    data = json.loads((bundle / "fixture.json").read_bytes())
    require(json.loads((operator / "calibration.json").read_bytes())["board"] == data["board"],
            "Different E4 calibration")
    gpu = records(operator / "by-offset.csv")
    services = {identity(x): x for x in data["services"]}
    require(set(gpu) == set(services) == set(KEYS) and len(data["services"]) == len(KEYS),
            "Expected all paired E4 confirmations")
    for key, sample in services.items():
        row = gpu[key]
        require(all(row[k] == sample[k] for k in ("board", "sha256"))
                and sample["batch"] == BATCHES[key[1]], f"Wrong E4 input for {key}")
        for field in FIELDS:
            close(row[field], sample[field], (key, field))
        selected = native_reference(sample["native_serial_us"], sample["native_pipeline_us"])
        require(row["native_arm"] == selected["native_arm"], f"Wrong E4 policy for {key}")
        close(row["native_us"], selected["native_us"], key)
    return services


def read_timeline(path):
    timeline = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = identity(row)
            arm, scenario, request = row["arm"], row["scenario"], int(row["request"])
            k = (*key, scenario, arm, request)
            require(key in KEYS and scenario in SCENARIOS and arm in ARMS and k not in timeline
                    and int(row["batch"]) == BATCHES[key[1]] and 0 <= request < int(row["batch"]),
                    f"Invalid timeline entry {k}")
            t = {name: float(value) for name, value in row.items() if name.endswith("_us")}
            require(all(math.isfinite(x) and x >= 0 for x in t.values()) and
                    t["prepare_us"] < t["prepared_us"] <= t["scan_us"] < t["visible_us"] <
                    t["joined_us"] <= t["consume_us"] < t["complete_us"], f"Invalid handoff {k}")
            timeline[k] = t
    return timeline


def point(row, timeline, sample, key, scenario):
    batch = BATCHES[key[1]]
    native = native_reference(sample["native_serial_us"], sample["native_pipeline_us"])
    require(row["board"] == sample["board"] and row["sha256"] == sample["sha256"] and
            row["native_arm"] == native["native_arm"], f"Wrong source for {key}")
    for name in ("native_us", "native_serial_us", "native_pipeline_us"):
        close(row[name], native[name], key)
    for field in ("prepare_us", "conversion_us"):
        close(row[field], batch * sample[field], key)
    cost = sum(float(row[name]) for name in ("prepare_us", "conversion_us", "dispatch_us"))
    dispatch = float(row["dispatch_us"])
    close(dispatch, batch * 32, key)
    times = {}
    for arm in ARMS:
        requests = [timeline[*key, scenario, arm, i] for i in range(batch)]
        last_prepared = max(t["prepared_us"] for t in requests)
        first_scan = min(t["scan_us"] for t in requests)
        require(last_prepared <= first_scan, f"Index started before all preparations {key}")
        close(first_scan, cost - dispatch, key)
        for i, event in enumerate(requests):
            close(event["joined_us"] - event["visible_us"], 853 / 2730, key)
            close(event["prepare_us"], i * (cost - dispatch) / batch, key)
            close(event["prepared_us"], (i + 1) * (cost - dispatch) / batch, key)
            if arm == "serial" and i:
                require(requests[i-1]["complete_us"] <= event["scan_us"], f"Serial overlap {key}")
        duration = float(row[arm + "_us"])
        close(duration, cost + float(row[arm + "_sparse_us"]), key)
        close(duration, dispatch + max(t["complete_us"] for t in requests), key)
        close(row[arm + "_speedup"], native["native_us"] / duration, key)
        times[arm] = duration
    close(row["scheduling"], times["serial"] / times["async"], key)
    model = batch * sum(sample[field] for field in ("prepare_us", "index_us", "consumer_us"))
    close(row["native_model_us"], model, key)
    return dict(profile=key[0], length=key[1], batch=batch, offset=key[2], board=sample["board"],
                scenario=scenario, native_us=native["native_us"], serial_us=times["serial"],
                async_us=times["async"], serial_speedup=float(row["serial_speedup"]),
                async_speedup=float(row["async_speedup"]), scheduling=float(row["scheduling"]),
                native_model_us=model, native_time_error_pct=100 * (model / native["native_us"] - 1))


def report(study, services, out):
    batches = records(study / "batches.csv", scenarios=True)
    timeline = read_timeline(study / "timelines.csv")
    require(set(batches) == {(*k, s) for k in KEYS for s in SCENARIOS}, "Incomplete batch matrix")
    require(len(timeline) == sum(BATCHES[n] for _, n, _ in KEYS) * len(SCENARIOS) * len(ARMS),
            "Incomplete request timeline")
    for scenario in SCENARIOS:
        points = {k: point(batches[*k, scenario], timeline, services[k], k, scenario) for k in KEYS}
        summary = []
        for profile, length in SHAPES:
            group = [points[profile, length, offset] for offset in OFFSETS]
            board, = {r["board"] for r in group}
            row = dict(profile=profile, length=length, batch=BATCHES[length], board=board,
                       scenario=scenario)
            for field in group[0]:
                if field not in row and field != "offset":
                    row[field] = median(r[field] for r in group)
            row["max_abs_error_pct"] = max(abs(r["native_time_error_pct"]) for r in group)
            row["within_5pct"] = row["max_abs_error_pct"] <= 5
            summary.append(row)
        prefix = "" if scenario == "nominal" else "external-"
        write(out, prefix + "by-offset.csv", list(points.values()))
        write(out, prefix + "summary.csv", summary)


def stage_operator(operator, out):
    # E4 and E5 both produce by-offset.csv. Preserve the E4 reader's input.
    dest = out / "e4"
    dest.mkdir()
    for name in ("calibration.json", "by-offset.csv"):
        shutil.copyfile(operator / name, dest / name)


def stage(archive, operator, out):
    out.mkdir(parents=True)
    for name in (*INPUTS, "revision.txt"):
        shutil.copyfile(archive / BATCH_STUDY / "input" / name, out / name)
    stage_operator(operator, out)
    shutil.copyfile(archive / SCORES, out / "scores.bin")
    check(out / "scores.bin", SCORE_SHA256)
    verify(out, out / "e4")
    shutil.copyfile(__file__, out / "finite.py")
    shutil.copyfile(Path(__file__).resolve().parents[1] / "confirmed.py", out / "confirmed.py")
    print("Staged verified E4 records, model and score inputs in", out)


def launch(out, jobs):
    require(jobs >= 1 and __debug__ and not os.environ.get("PYTHONOPTIMIZE"),
            "Use positive worker count and enable assertions")
    check(out / "scores.bin", SCORE_SHA256)
    services = verify(out, out / "e4")
    source = out / "source"
    source.mkdir()
    with tarfile.open(out / "source.tar.gz") as bundle:
        bundle.extractall(source, filter="data")
    env = dict(os.environ, PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE="1")
    driver = source / "experiments/level2-sm120/e07-design-space/sram-cim/finite_batch.py"
    subprocess.run(["make", "-C", "sm120/model/runtime", "-j1", "test"],
                   cwd=source, env=env, check=True)
    subprocess.run([sys.executable, "-B", driver, out / "fixture.json", out / "scores.bin",
                    out / "study", "--jobs", str(jobs)], cwd=source, env=env, check=True)
    report(out / "study", services, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Execute the staged E5 finite-batch replay")
    parser.add_argument("staged", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    launch(args.staged.resolve(), args.jobs)

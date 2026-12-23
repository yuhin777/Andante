"""Check prepared-input batch identities, handoffs, finite timing and paired ratios."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
from statistics import geometric_mean, median
import subprocess
import sys
import tarfile

from confirmed import (BATCHES, CASES, GROUPS, KEYS, MODEL_STUDY, OFFSETS, PREPARED, STUDY, check, close,
                       digest, identity, native_reference, records, require, write)

FIXTURE_SHA = "292d308a6a45c3bcc89eae39e083379e1dba986cceba0218e47a54101517334a"
HISTORICAL = dict(
    directory=MODEL_STUDY,
    revision="8a892c641b878208459be63293d3e4f5de07ebeb",
    source="c093b4c92c892c08381be1f7b3a9db7421308813b81e2e04c2c4ea2362fe4ce5",
    batches="6f66ccaf2f94796ccb8457b9df7d380a00a81008b505f1dc8b393a88ff1d7dbe",
    timelines="da6b0decaa2ea64c5de9fbade32b28513c41e84c3cf0e7c247482859e5fd5f46",
)
CURRENT = dict(
    directory=MODEL_STUDY.with_name("model-current"),
    revision="4dc5b03093d0d92878f3b7efd96fbf322bcbde16",
    source="447d9f1c4fda112c7348d254492c7728133e31c91219e2f6b75370a6f86a1c7b",
    batches="ef3b7bd4a4bf654a7c928a00b29c8180ea91d89806f2e3b097876bd6b8cf58fb",
    timelines="57d60e8ca401d4a105fd577ffbc33ef076dda18aa1fac95896cadce03d32dd8f",
)
SCORES = STUDY.parent / "20261213-sm120-v4-only/verified/artifacts/out/scores.bin"
SCORE_SHA256 = "08917de26296f3206b1bb562514138896892d19e1a47f5c089c0aebc2a85f3d9"
SCENARIOS = ("nominal", "cold")
ARMS = ("serial", "async")
NATIVE_ARMS = ("serial", "pipeline", "barrier", "batched")
CONTROL_TIMES = ("native_pipeline", "native_barrier", "native_batched", "best_native",
                 "prior_native_serial", "prior_native_pipeline", "prior_native")


def calibration(row):
    # Only this acquisition supplied the original B=1 Main and adapter probes.
    source = "calibration" if "calibration_sha256" in row else "native"
    return row[source + "_board"], row[source + "_sha256"]


def references(measured, sample, key):
    """Validate primary and supplementary Native choices before division."""
    if "calibration_sha256" not in measured:
        legacy = native_reference(float(measured["native_serial_us"]), float(measured["native_pipeline_us"]))
        require(legacy["native_arm"] == measured["native_arm"], f"Wrong paired E4 policy {key}")
        return legacy["native_us"], {}
    require(measured["native_arm"] == "serial" and measured["native_board"] == sample["board"]
            and measured["native_sha256"] != measured["calibration_sha256"],
            f"Wrong single-stream E4 reference {key}")
    times = {a: float(measured[f"native_{a}_us"]) for a in NATIVE_ARMS}
    require(all(math.isfinite(t) and t > 0 for t in times.values()), f"Invalid Native time {key}")
    best = min(times, key=times.get)
    prior = native_reference(float(measured["prior_native_serial_us"]),
                             float(measured["prior_native_pipeline_us"]))
    require(measured["best_native_arm"] == best and measured["prior_native_arm"] == prior["native_arm"],
            f"Wrong Native control selection {key}")
    close(measured["best_native_us"], times[best], key)
    close(measured["prior_native_us"], prior["native_us"], key)
    return times["serial"], {name: float(measured[name + "_us"]) for name in CONTROL_TIMES}


def verify(bundle, operator):
    model = CURRENT if operator else HISTORICAL
    require((bundle / "revision.txt").read_text().strip() == model["revision"],
            "Different prepared model revision")
    check(bundle / "source.tar.gz", model["source"])
    check(bundle / "fixture.json", FIXTURE_SHA)
    data = json.loads((bundle / "fixture.json").read_bytes())
    services = {identity(x)[:3]: x for x in data["services"]}
    require(set(services) == set(KEYS) and len(data["services"]) == len(KEYS) and
            all(x["batch"] == BATCHES[x["length"]] for x in services.values()),
            "Expected the full service matrix")
    native = records(operator / "by-offset.csv") if operator else None
    if native is not None:
        require(set(native) == set(CASES), "Expected all prepared Native measurements")
        for key, sample in services.items():
            b1 = native[*key, 1]
            require(sample["board"] == b1["trace_board"] and sample["sha256"] == b1["trace_sha256"],
                    f"Different request source {key}")
            board, sha = calibration(b1)
            target = native[*key, BATCHES[key[1]]]
            require(calibration(target) == (board, sha) and target["native_sha256"] == b1["native_sha256"],
                    f"Unpaired B=1 and target batch {key}")
            sample.update(trace_board=sample["board"], trace_sha256=sample["sha256"],
                          board=board, sha256=sha,
                          consumer_us=float(b1["map_attention_us"]), conversion_us=float(b1["conversion_us"]))
    return services, native


def read_timeline(path):
    timeline = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = identity(row)
            arm, scenario, request = row["arm"], row["scenario"], int(row["request"])
            k = (*key, scenario, arm, request)
            require(key in CASES and scenario in SCENARIOS and arm in ARMS and k not in timeline
                    and 0 <= request < key[-1], f"Invalid timeline entry {k}")
            timeline[k] = {name: float(value) for name, value in row.items() if name.endswith("_us")}
    require(len(timeline) == sum(k[-1] for k in CASES) * len(SCENARIOS) * len(ARMS),
            "Incomplete request timeline")
    return timeline


def check_core(requests, arm, key):
    for i, t in enumerate(requests):
        require(all(math.isfinite(x) and x >= 0 for x in t.values()) and
                t["prepare_us"] == t["prepared_us"] == 0 and t["scan_us"] < t["visible_us"] <
                t["joined_us"] <= t["consume_us"] < t["complete_us"], f"Invalid handoff {key}")
        close(t["joined_us"] - t["visible_us"], 853 / 2730, key)
        if i:
            require(requests[i-1]["complete_us"] <= t["consume_us"], f"Consumer overlap {key}")
            if arm == "serial":
                require(requests[i-1]["complete_us"] <= t["scan_us"], f"Serial overlap {key}")
    close(requests[0]["scan_us"], 0, key)
    return requests[-1]["complete_us"]


def point(row, timeline, sample, key, scenario, measured=None):
    p, length, offset, batch = key
    require(row["board"] == sample["board"] and row["sha256"] == sample["sha256"],
            f"Wrong service source for {key}")
    close(row["prepare_us"], 0, key)
    close(row["conversion_us"], batch * sample["conversion_us"], key)
    close(row["dispatch_us"], batch * 32, key)
    close(row["main_floor_us"], batch * sample["consumer_us"], key)
    times = {}
    for arm in ARMS:
        events = [timeline[*key, scenario, arm, i] for i in range(batch)]
        core = check_core(events, arm, key)
        close(row[arm + "_core_us"], core, key)
        no_copy = core + float(row["dispatch_us"])
        close(row[arm + "_no_copy_us"], no_copy, key)
        close(row[arm + "_us"], no_copy + float(row["conversion_us"]), key)
        if arm == "serial" or batch == 1:
            close(row[arm + "_overlap_us"], 0, key)
        times[arm] = float(row[arm + "_us"])
    if batch == 1:
        close(times["serial"], times["async"], key)
    ratio = times["serial"] / times["async"]
    close(row["scheduling"], ratio, key)

    result = dict(profile=p, length=length, batch=batch, offset=offset, scenario=scenario,
                  service_board=sample["board"], trace_board=sample.get("trace_board", sample["board"]),
                  native_status="pending", native_board="",
                  native_us="", serial_us=times["serial"], async_us=times["async"],
                  native_over_serial="", serial_over_async=ratio, native_over_async="")
    if measured is not None:
        require(calibration(measured) == (sample["board"], sample["sha256"]) and
                all(measured[k] == row[k] == sample[k] for k in ("trace_board", "trace_sha256")),
                f"Wrong E4 pairing {key}")
        elapsed, controls = references(measured, sample, key)
        close(measured["native_us"], elapsed, key)
        result.update(native_status="measured", native_board=measured["native_board"], native_us=elapsed,
                      native_over_serial=elapsed / times["serial"], native_over_async=elapsed / times["async"])
        if controls:
            result.update({k: measured[k] for k in ("native_arm", "best_native_arm", "prior_native_arm",
                                                     "native_sha256", "calibration_sha256", "trace_sha256")})
            for name, value in controls.items():
                result[name + "_us"] = value
                result[name + "_over_async"] = value / times["async"]
    return result


def aggregate(summary):
    """Pool shape medians for target batches and B=1 separately."""
    rows = []
    for mode in ("target", "b1"):
        for n in ("all", *BATCHES):
            group = [r for r in summary if (r["batch"] == 1) == (mode == "b1")
                     and n in ("all", r["length"])]
            metrics = [k for k in group[0] if "_over_" in k or k.endswith("_us")]
            rows.append(dict(scenario=group[0]["scenario"], mode=mode, length=n, shapes=len(group),
                             **{k: geometric_mean(r[k] for r in group) for k in metrics},
                             wins=sum(r["native_over_async"] > 1 for r in group),
                             wins_vs_best=sum(r["best_native_over_async"] > 1 for r in group)))
    return rows


def report(study, services, native, out):
    batches = records(study / "batches.csv", scenarios=True)
    timeline = read_timeline(study / "timelines.csv")
    require(set(batches) == {(*k, s) for k in CASES for s in SCENARIOS}, "Incomplete batch matrix")
    for scenario in SCENARIOS:
        points = {k: point(batches[*k, scenario], timeline, services[k[:3]], k, scenario,
                           native[k] if native is not None else None) for k in CASES}
        summary = []
        for profile, length, batch in GROUPS:
            group = [points[profile, length, offset, batch] for offset in OFFSETS]
            for r in group:
                one = points[profile, length, r["offset"], 1]
                close(r["serial_us"], batch * one["serial_us"], (profile, length, r["offset"]))
            row = dict(profile=profile, length=length, batch=batch)
            for field, value in group[0].items():
                if field in row or field == "offset" or field.endswith("_sha256"):
                    continue
                if field in ("best_native_arm", "prior_native_arm"):
                    continue
                if isinstance(value, str):
                    require(all(r[field] == value for r in group), f"Mixed {field} for {row}")
                    row[field] = value
                else:
                    row[field] = median(r[field] for r in group)
            if "best_native_arm" in group[0]:
                row.update({a + "_selections": sum(r["best_native_arm"] == a for r in group)
                            for a in NATIVE_ARMS})
            summary.append(row)
        prefix = "" if scenario == "nominal" else "external-"
        write(out, prefix + "by-offset.csv", list(points.values()))
        write(out, prefix + "summary.csv", summary)
        if "best_native_us" in summary[0]:
            write(out, prefix + "geomean.csv", aggregate(summary))


def raw_files(r):
    # Keep the original --native-root layout under confirmed/. The new
    # comparison is stored separately and never calibrates the frozen model.
    if "calibration_sha256" in r:
        yield PREPARED, r["calibration_raw"], r["calibration_sha256"]
        yield PREPARED.with_name("20261221-native-batched"), r["raw"], r["native_sha256"]
    else:
        yield PREPARED, r["raw"], r["native_sha256"]


def stage_operator(root, operator, out):
    # E4 and E5 both produce by-offset.csv. Keep the verified input separate.
    stamp = "pending"
    if operator is not None:
        dest = out / "e4"
        dest.mkdir()
        shutil.copyfile(operator / "by-offset.csv", dest / "by-offset.csv")
        stamp = digest(dest / "by-offset.csv")
        for r in records(dest / "by-offset.csv").values():
            if int(r["batch"]) == 1:
                for source, raw, sha in raw_files(r):
                    path = dest / raw
                    path.parent.mkdir(parents=True)
                    origin = root if source == PREPARED else root.with_name(source.name)
                    shutil.copyfile(origin / raw, path)
                    check(path, sha)
    (out / "native.txt").write_text(stamp + "\n")


def stage(archive, operator, out):
    out.mkdir(parents=True)
    model = CURRENT if operator else HISTORICAL
    for name in ("source.tar.gz", "fixture.json", "revision.txt"):
        shutil.copyfile(archive / model["directory"] / "input" / name, out / name)
    stage_operator(archive / PREPARED, operator, out)
    shutil.copyfile(archive / SCORES, out / "scores.bin")
    check(out / "scores.bin", SCORE_SHA256)
    verify(out, out / "e4" if operator else None)
    shutil.copyfile(__file__, out / "finite.py")
    shutil.copyfile(Path(__file__).resolve().parents[1] / "confirmed.py", out / "confirmed.py")
    print("Staged verified replay inputs in", out)


def run_engine(out, jobs, *, sweep_driver=None):
    require(jobs >= 1 and __debug__ and not os.environ.get("PYTHONOPTIMIZE"),
            "Use positive worker count and enable assertions")
    check(out / "scores.bin", SCORE_SHA256)
    stamp = (out / "native.txt").read_text().strip()
    operator = out / "e4" if stamp != "pending" else None
    if operator:
        check(operator / "by-offset.csv", stamp)
    services, native = verify(out, operator)
    if native is not None:
        for key in KEYS:
            row = native[*key, 1]
            for _, raw, sha in raw_files(row):
                check(operator / raw, sha)
    source = out / "source"
    source.mkdir()
    with tarfile.open(out / "source.tar.gz") as bundle:
        bundle.extractall(source, filter="data")
    env = dict(os.environ, PYTHONPATH=str(source), PYTHONDONTWRITEBYTECODE="1")
    module = source / "experiments/level2-sm120/e07-design-space/sram-cim"
    driver = module / "prepared_batch.py"
    if sweep_driver is not None:
        # Only the experiment driver changes. Use the pinned engine and
        # service libraries from the archive for every batch size.
        driver = sweep_driver
        env["PYTHONPATH"] = os.pathsep.join((str(source), str(module)))
    subprocess.run(["make", "-C", "sm120/model/runtime", "-j1", "test"],
                   cwd=source, env=env, check=True)
    subprocess.run([sys.executable, "-B", driver, out / "fixture.json", out / "scores.bin",
                    out / "study", "--jobs", str(jobs),
                    *(["--native-root", operator] if operator else []),
                    *(["--batch-sweep"] if sweep_driver is not None else [])], cwd=source, env=env, check=True)
    return services, native


def launch(out, jobs):
    services, native = run_engine(out, jobs)
    report(out / "study", services, native, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Execute a staged E5 prepared-batch replay")
    parser.add_argument("staged", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    launch(args.staged.resolve(), args.jobs)

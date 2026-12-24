"""Compare every prepared B=8 offset to the immutable V10 and V11 studies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import isclose
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ..frontend.prefill import CONTINUOUS_PROFILES
from ..heap import tiles
from ..prefill import Board, Delivery, simulate
from ..replay import (BATCH, ENGINE, MHZ, MODELS, Study, aggregate, checked, key, label,
                      read, write_csv)

ORIGINAL = "20261224-v11"
TRIAL = ORIGINAL + "-contention"
NOMINAL = "jobs/v11-projection-1224-a/archive/artifacts/out/nominal"
PROJECTION = ("native_us", "dispatch_us", "predicted_us", "overlap_us", "i_delay_us",
              "a_delay_us", "l2", "dram", "residual")
BYTES = ("scan_l2", "scan_dram", "main_l2", "main_dram", "stores", "l2", "dram")
COUNTS = ("admissions", "joins", "completed_rows", "reused", "peak_slots", "peak_scans",
          "evicted", "dirty", "sampled_events", "blocked", "visits", "kv_logical",
          "kv_rounded", "id_bytes", "k_reads", "k_hits", "k_retries", "k_fills", "k_joined",
          "kv_reads", "kv_hits", "kv_retries", "kv_fills", "kv_joined")


def manifest(root, name, digest):
    lines = checked(root / name, digest).read_text().splitlines()
    return {path: sha for sha, path in (line.split("  ", 1) for line in lines)}


def build_oracle(root, out):
    staged = root / TRIAL / "build"
    ledger = manifest(staged, "inputs.sha256",
                      "a8cd206630cd6eb3e7762161da17a96f6d4d5aa26d344a243423007e6555f446")
    for path, sha in ledger.items():
        checked(staged / path, sha)
    subprocess.run(["make", "-C", ENGINE.parent.parent, "archived-ports",
                    f"OUT={out}", f"STAGED={staged}"], check=True)


def archived_ports(study, case, oracle, old):
    # The original CSV stores joint waits but omits request timelines.
    # Supply the precomputed trace size required by the old ABI only here.
    one = study.inputs[case, 1]
    board = Board(170, MHZ, 118, 1071, 136, 325, int(one["visibility_cycles_per_tile"]),
                  float(one["l2_gbps"]), float(one["dram_gbps"]))
    args = study.trace_args(case)
    main = old["kv_rounded"] + old["id_bytes"] + float(args[1]) + float(args[2])
    profile = CONTINUOUS_PROFILES[case[0]]
    records, grid = tiles(profile, case[1], board, main)
    delivery = Delivery(float(one["key_external_share"]),
                        float(one["proxy_dram_bytes"]) / float(one["proxy_l2_bytes"]),
                        int(one["join_cycles"]))
    return simulate(oracle, board, profile, records, float(one["main_floor_us"]),
                    batch=BATCH, overlap=True, warm=0, epochs=1, grid=grid,
                    delivery=delivery, batch_barrier=True, engine_args=args)


def fields(result):
    for k, v in result.items():
        if k == "seconds":  # Host simulation cost, outside the modeled timeline.
            continue
        if k == "timeline":
            for i, request in enumerate(v):
                for edge, cycles in request.items():
                    yield f"request_{i}_{edge}_us", cycles / MHZ
        elif k == "wall_cycles":
            for i, cycles in enumerate(v):
                yield f"pass_{i}_us", cycles / MHZ
        else:
            yield k, v


def compare(name, expected, actual):
    if name in COUNTS:
        ok = expected == actual
    else:
        absolute = .001 if name in BYTES else 1e-6 if name.endswith("_us") else 1e-10
        ok = isclose(expected, actual, rel_tol=1e-12, abs_tol=absolute)
    if not ok:
        raise ValueError(f"{name} expected {expected}, got {actual}")
    return abs(expected - actual)


def validate(study, oracle, out, workers):
    root = study.root / ORIGINAL
    ledger = manifest(root, "archive-v11.sha256",
                      "83286b97efbcb8fdb72d02cb4ab537c7a5eb059df4a880c5b94d1590cfd9e45c")
    project = checked(study.root / TRIAL / "projection.csv",
                      "8a06b7384e0ebc75d073cdbca46a6a53b6e867c5c4a4f2f8ef700d85fdbc4c8a")
    published = {(key(r), r["scenario"]): r for r in read(project) if int(r["batch"]) == BATCH}

    def check_case(case):
        name = label(case)
        source = f"{NOMINAL}/{name}-base-8-1.json"
        old = json.loads(checked(root / source, ledger[source]).read_text())
        original = (old["v10"], old["v11"], archived_ports(study, case, oracle, old["v11"]))
        outputs = {mode: study.run(case, mode) for mode in MODELS}
        (out / (name + ".json")).write_text(json.dumps(
            dict(ports_reference=original[-1], **outputs), allow_nan=False) + "\n")
        rows, differences = [], []
        for mode, prior in zip(MODELS, original):
            current = outputs[mode]
            identity = dict(profile=case[0], length=case[1], offset=case[2], model=mode)
            before, after = study.summary(case, prior), study.summary(case, current)
            if mode == "v11-ports":
                before["correction_us"] = (prior["cycles"] - old["v11"]["cycles"]) / MHZ
                after["correction_us"] = (current["cycles"] - outputs["v11-base"]["cycles"]) / MHZ
            else:
                before["correction_us"] = after["correction_us"] = 0.
            row = dict(identity, **after)
            for k, value in before.items():
                row["old_" + k] = value
            rows.append(row)

            def check(field, expected, value, reference):
                try:
                    error = compare(field, expected, value)
                except ValueError as exc:
                    raise ValueError(f"{name} {mode} {reference} {exc}") from exc
                differences.append(dict(identity, reference=reference, field=field,
                                        expected=expected, actual=value, abs_error=error))

            values = dict(fields(current))
            for k, value in fields(prior):
                check(k, value, values[k], "json" if mode != "v11-ports" else "oracle")
            for k, value in before.items():
                check(k, value, after[k], "summary")
            if mode == "v10":
                check("predicted_us", float(published[case, "base"]["v10_us"]),
                      after["predicted_us"], "projection")
                continue
            if current["dirty"] > current["evicted_all"]:
                raise ValueError(f"{name} {mode} dirty eviction accounting")
            ref = published[case, mode.removeprefix("v11-")]
            projection = dict(after, overlap_us=current["mixed_cycles"] / MHZ,
                              i_delay_us=after["scan_joint_us"], a_delay_us=after["main_joint_us"],
                              residual=current["relative_change"])
            for k in PROJECTION:
                check(k, float(ref[k]), projection[k], "projection")
            check("speedup", float(ref["native_us"]) / float(ref["predicted_us"]),
                  after["speedup"], "projection")
        return rows, differences

    cases = sorted(study.native, key=lambda c: (-c[1], c[0], c[2]))
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(check_case, cases))
    rows = [row for group, _ in results for row in group]
    errors = [row for _, group in results for row in group]
    write_csv(out / "cases.csv", rows)
    write_csv(out / "comparisons.csv", errors)
    for mode in MODELS:
        panel = [r for r in rows if r["model"] == mode]
        old = aggregate([dict(r, speedup=r["old_speedup"]) for r in panel])
        speedup = aggregate(panel)
        compare("speedup", old, speedup)
        stats = {k: max(r["abs_error"] for r in errors if r["model"] == mode and r["field"] == k)
                 for k in ("predicted_us", "index_us", "attention_us", "scan_joint_us",
                           "main_joint_us", "correction_us", "l2", "dram", "speedup")}
        print(mode, len(panel), f"{old:.12f} -> {speedup:.12f}", stats)
    print(len(errors), "comparisons passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    study = Study(args.archive)
    args.output.mkdir(parents=True)
    subprocess.run(["make", "-C", ENGINE.parent.parent, "test"], check=True)
    with TemporaryDirectory() as temp:
        build_oracle(study.root, Path(temp))
        validate(study, Path(temp) / "oracle", args.output, args.workers)


if __name__ == "__main__":
    main()

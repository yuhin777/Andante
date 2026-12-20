"""Recover finite whole-batch Native CUDA times from the RTX 5090 confirmations."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

LEVEL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LEVEL), str(LEVEL / "e05-operator/prefill"), str(LEVEL / "e05-operator/prefill/native")]
from confirmed import (BATCHES, KEYS, MATRIX, OFFSETS, PRIOR, REVISION, SHAPES, SOURCES,
                       check, close, native_reference, records, require, write)
from board import board as calibration, write as write_calibration
from evaluate import norm, summarize


def measure(root, key, row):
    profile, length, offset = key
    batch = BATCHES[length]
    path = (root / row["raw"]).resolve()
    check(path, row["sha256"])
    log = json.loads(path.read_bytes())
    gpu = log["device"]
    require((log["workload"], log["context"], log["seed_offset"]) == key and
            log["tier"] == "confirm" and log["rows"] == 1024 and not log.get("capacity_stop") and
            gpu["gpu"] == "NVIDIA GeForce RTX 5090" and gpu["sms"] == 170 and
            norm(gpu["uuid"]) == norm(row["board"]), f"Invalid confirmation {path}")
    single, full = log["cases"]
    require(log["counts"] == [1, batch] and [single["batch"], full["batch"]] == [1, batch] and
            single["pool"] == 2 and log["spare"] == "one" and
            len(log["requests"]) == full["pool"] == batch + 1, f"Wrong request pool {path}")
    first = summarize(single, "confirm")["serial"]
    arms = summarize(full, "confirm")
    for arm in ("serial", "pipeline"):
        close(arms[arm]["rows_s"], row[arm + "_rows_s"], key)
    # Each unmarked sample brackets B complete requests, including fill and drain.
    # first_qk_us in the full batch marks request zero only.
    native = native_reference(arms["serial"]["unmarked_us"], arms["pipeline"]["unmarked_us"])
    return dict(profile=profile, length=length, batch=batch, offset=offset, board=row["board"], **native,
                b1_complete_unmarked_us=first["unmarked_us"], b1_complete_marked_us=first["final_us"],
                b1_sparse_us=first["index_to_output_us"], prepare_us=first["first_qk_us"],
                index_us=first["index_us"], consumer_us=first["map_attention_us"],
                conversion_us=median(log["conversion"]["samples_us"]),
                source=root.name, raw=row["raw"], sha256=row["sha256"])


def report(archive, output):
    require((archive / MATRIX / "revision.txt").read_text().strip() == REVISION,
            "Use the four-length confirmation archive")
    require((archive / PRIOR / "revision.txt").read_text().strip() == "b712753a95bbb570ffb83b3f6f6bcbca3cc77ee4",
            "Use the original 17-shape archive")
    params, inputs = calibration(archive / "e04-validation/results/20261210-stage1-calibration")
    rows = {}
    for origin, sha in SOURCES.items():
        index = archive / origin / "measurements.csv"
        check(index, sha)
        for key, record in records(index).items():
            require(key not in rows, f"Duplicate confirmation {key}")
            rows[key] = measure(index.parent, key, record)
    require(set(rows) == set(KEYS), "Expected all 84 confirmations")
    summary = []
    for profile, length in SHAPES:
        group = [rows[profile, length, offset] for offset in OFFSETS]
        board, = {r["board"] for r in group}
        row = dict(profile=profile, length=length, batch=BATCHES[length], board=board,
                   native_us=median(r["native_us"] for r in group),
                   serial_selections=sum(r["native_arm"] == "serial" for r in group),
                   pipeline_selections=sum(r["native_arm"] == "pipeline" for r in group))
        summary.append(row)
    output.mkdir(parents=True)
    write_calibration(output / "calibration.json", dict(board=params, sources=inputs))
    write(output, "by-offset.csv", [rows[key] for key in KEYS])
    write(output, "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Main checkout's experiments/level2-sm120 directory")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    report(args.archive, args.output)

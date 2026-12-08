"""Prepare a copy request or score a saved prediction against the separate holdout."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from model.hybrid import Hardware, predict, request

MIB = 1 << 20
CALIBRATION = [256 * MIB, 768 * MIB]
HOLDOUT = 512 * MIB


def capture(data):
    device = data["device"]
    if (data["schema"] != "sm120-copy-v1" or data["validated"] is not True or
            (device["name"], device["compute_capability"], device["sm_count"], device["l2_bytes"]) !=
            ("NVIDIA GeForce RTX 5090", "12.0", 170, 96 * MIB)
            or data["samples"] != 21 or data["warmups"] != 5):
        raise ValueError("Unverified copy capture")
    cases = {}
    for point in data["cases"]:
        size = point["size_bytes"]
        role = "calibration" if size in CALIBRATION else "holdout"
        if (type(size) is not int or size in cases or point["role"] != role
                or point["traffic_bytes"] != 2 * size):
            raise ValueError("Wrong role, duplicate size or invalid byte count")
        cases[size] = point
    if set(cases) != {*CALIBRATION, HOLDOUT}:
        raise ValueError("Missing or unexpected copy cases")
    return cases


def milliseconds(point):
    samples = point["elapsed_ms"]
    if len(samples) != 21 or any(type(v) not in (int, float) or not isfinite(v) or v <= 0 for v in samples):
        raise ValueError("Expected 21 positive CUDA event times")
    return median(samples)


def prepare(data):
    cases = capture(data)
    rates = [2 * size / (1e6 * milliseconds(cases[size])) for size in CALIBRATION]
    return request("copy", Hardware.load("rtx5090"),
                   dict(logical_gbs=median(rates), calibration_bytes=CALIBRATION),
                   dict(sizes_bytes=[HOLDOUT]))


def score(data, result):
    job = prepare(data)
    if result != predict(job):
        raise ValueError("Prediction does not reproduce the calibrated request")
    row, = result["results"]
    actual = milliseconds(capture(data)[HOLDOUT])
    predicted = row["ms"]["complete"]
    return dict(size_bytes=HOLDOUT, measured_ms=actual, predicted_ms=predicted,
                signed_error_pct=100 * (predicted / actual - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--score", type=Path, metavar="PREDICTION")
    args = parser.parse_args()
    data = json.loads(args.capture.read_text())
    result = score(data, json.loads(args.score.read_text())) if args.score else prepare(data)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()

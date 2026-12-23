"""Workload identities and finite Native reference shared by E4 and E5."""

import csv
import hashlib
import math
from pathlib import Path

REVISION = "9ac480bb1e986eeb2ea243186012bb54b1e4faa3"
PROFILES = ("csa", "glm", "ernie", "kimi", "mistral", "ax", "dots_bf")
BATCHES = {131072: 4, 262144: 8, 524288: 8, 1048576: 8}
OFFSETS = (200000, 300000, 400000)
SHAPES = [(profile, length) for profile in PROFILES for length in BATCHES]
KEYS = [(*shape, offset) for shape in SHAPES for offset in OFFSETS]
STUDY = Path("e07-design-space/results/20261219-sm120-1mi-5090")
MATRIX = Path("e05-operator/results/20261219-sm120-1mi-5090")
PRIOR = Path("e07-design-space/results/20261214-sm120-expanded")
PREPARED = MATRIX.parent / "20261221-prepared-batch"
MODEL_STUDY = STUDY.parent / "20261221-prepared-batch/model"
CASES = [(*key, b) for key in KEYS for b in (1, BATCHES[key[1]])]
GROUPS = [(*shape, b) for shape in SHAPES for b in (1, BATCHES[shape[1]])]

SOURCES = {
    PRIOR: "54e45528c6999a1e3fb31debf3d08b688fb28e5948d7f710727a922e01e84b05",
    MATRIX: "a8a005d4d45dc7ee4fd19159469346bd04d0f875f0e9e82a3b1a8cddb50f083e",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    require(digest(path) == expected, f"Input digest mismatch at {path}")


def close(x, y, key):
    a, b = float(x), float(y)
    require(math.isfinite(a) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-9),
            f"Unmatched value for {key}: {x} vs {y}")


def native_reference(serial, pipeline):
    """Choose one measured policy per finite batch before aggregating offsets."""
    require(all(math.isfinite(x) and x > 0 for x in (serial, pipeline)), "Invalid Native batch time")
    return dict(native_us=min(serial, pipeline), native_arm="serial" if serial <= pipeline else "pipeline",
                native_serial_us=serial, native_pipeline_us=pipeline)


def identity(row):
    return row["profile"], int(row["length"]), int(row["offset"]), int(row["batch"])


def records(path, scenarios=False):
    rows = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = identity(row)
            require(key in CASES, f"Unexpected case {key}")
            if scenarios:
                key += (row["scenario"],)
            require(key not in rows, f"Duplicate {key} in {path}")
            rows[key] = row
    return rows


def write(output, name, data):
    with (output / name).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    print(output / name, len(data), "rows")

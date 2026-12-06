"""Estimate ideal CSA savings over a sequence of growing B1 prefill chunks."""
import argparse
import csv
import json
import math
from pathlib import Path

CHUNK = 1024
ANCHORS = (32, 64, 128, 256)


def read_matrix(path):
    # Each tuple contains Indexer, Attention and the remaining serial work in
    # microseconds per query. The unmarked graph supplies the total.
    points = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            h, rem = divmod(int(row["final_tokens"]), CHUNK)
            if rem or h not in ANCHORS or row["batch"] != "1" or int(row["new_tokens"]) != CHUNK:
                continue
            if h in points or row["e1_status"] != "ok":
                raise ValueError(f"duplicate or failed point at {h}K")
            i, a = (float(row[k + "_us_per_query"]) for k in ("index", "attention"))
            p = float(row["full_ms"]) * 1000 / CHUNK - i - a
            if not all(0 < x < math.inf for x in (i, a, p)):
                raise ValueError(f"invalid decomposition at {h}K")
            points[h] = i, a, p
    if set(points) != set(ANCHORS):
        raise ValueError("missing B1 Q1024 timing anchors")
    return points


def project(points, chunks, *, flat_prefix=False, proportional_scan=False):
    if not 1 <= chunks <= max(ANCHORS):
        raise ValueError("prompt outside sensitivity sweep")
    total = saved = 0.
    for h in range(1, chunks + 1):
        hi = next(k for k in ANCHORS if h <= k)
        lo = max((k for k in ANCHORS if k < hi), default=0)
        end = points[hi]
        start = points[lo] if lo else (end if flat_prefix else (0., *end[1:]))
        i, a, p = (x + (y - x) * (h - lo) / (hi - lo) for x, y in zip(start, end))
        if proportional_scan and h > 128:
            i = points[256][0] * h / 256
        total += (i + a + p) * CHUNK / 1000
        saved += min(i, a) * CHUNK / 1000
    return dict(serial_ms=total, ideal_ms=total - saved, savings_fraction=saved / total,
                speedup=total / (total - saved))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    points = read_matrix(parser.parse_args().matrix)
    print(json.dumps({h: dict(linear=project(points, h),
                              flat_prefix=project(points, h, flat_prefix=True),
                              proportional_scan=project(points, h, proportional_scan=True))
                      for h in (128, 256)}, indent=2))

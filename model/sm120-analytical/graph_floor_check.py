"""Compare CUDA graph increments with CUPTI activity on independent short grids."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import median

import hardware
from engine import run
from schema import Node, Traffic

SHAPES = tuple(product((32, 128, 256, 512), (1, 85, 169, 170, 171, 340, 341)))
LENGTHS = (1, 8, 32, 64)
REPS = range(9)


def read(root):
    meta = json.loads((root / "run.json").read_text())
    env = meta["environment"]
    source = Path(__file__).parent / "probes/graph_floor.py"
    if (meta["source_sha256"] != sha256(source.read_bytes()).hexdigest()
            or (env["gpu"], env["sms"], env["sm"], env["l2_bytes"]) !=
            ("NVIDIA GeForce RTX 5090", 170, [12, 0], 96 << 20)
            or not env["uuid"].startswith("GPU-")):
        raise ValueError("unexpected marker source or hardware")
    for (t, b), check in zip(SHAPES, meta["checks"], strict=True):
        if ((check["threads"], check["ctas"]) != (t, b)
                or check["validated_elements_per_chain"] != t * b
                or "graph_floor_marker" not in check["symbol"]
                or not 0 < check["sm_mhz_after_events"] < float("inf")):
            raise ValueError("missing output check or unexpected geometry")

    def rows(name, fields):
        path = root / name
        if meta["sha256"][name] != sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"changed {name}")
        with path.open() as f:
            stream = csv.reader(f)
            if next(stream) != fields.split():
                raise ValueError(f"unexpected {name} schema")
            yield from stream

    totals, intervals = {}, {}
    for *key, us in rows("events.csv", "threads ctas length rep total_us"):
        k = tuple(map(int, key))
        if k in totals or not isfinite(float(us)) or float(us) <= 0:
            raise ValueError("duplicate or invalid event measurement")
        totals[k] = float(us)
    records = rows("activity.csv", "threads ctas length rep node start_ns end_ns")
    expected = ((*shape, n, r, i) for shape, n, r in product(SHAPES, LENGTHS, REPS) for i in range(n))
    for k, record in zip(expected, records, strict=True):
        *idx, start, end = map(int, record)
        if k[-3:] == (1, 0, 0):
            previous = 0
            if start != 0:
                raise ValueError("invalid activity time origin")
        if tuple(idx) != k or start < previous or end <= start:
            raise ValueError("bad activity key, order or duration")
        previous = start
        intervals.setdefault(k[:-1], []).append((start, end))
    if totals.keys() != intervals.keys():
        raise ValueError("incomplete or extra replay measurements")
    return meta, totals, intervals


def summary(samples):
    center = median(samples)
    mad = median(abs(x - center) for x in samples)
    return dict(median=center, mad=mad, low=center - 3 * mad, high=center + 3 * mad)


def account(series):
    """Union and uncovered time within one replay. Preserve any reported overlap."""
    left = right = series[0][0]
    union = total = 0
    for start, end in series:
        total += end - start
        union += max(0, end - max(start, right))
        right = max(right, end)
    span = right - left
    result = dict(span=span / 1000, union=union / 1000, sum_kernel=total / 1000,
                  gap=(span - union) / 1000, overlap=(total - union) / 1000,
                  mean_kernel=total / (1000 * len(series)))
    if len(series) > 1:
        result["mean_gap"] = result["gap"] / (len(series) - 1)
    return result


def marker(threads, ctas, h):
    size = threads * ctas * 4
    # Warm load, integer update and store. The instruction count is a floor.
    node = Node("marker", "prepare", ctas=ctas, threads=threads, regs=32,
                work={"other": 5 * threads * ctas // 32},
                traffic=(Traffic("state", size, size), Traffic("state", size, size, write=True)))
    return run([node], h, warm=1)["graph_us"]


def analyze(shape, totals, intervals, h):
    lengths = {}
    for n in LENGTHS:
        keys = [(*shape, n, r) for r in REPS]
        rows = [account(intervals[k]) for k in keys]
        lengths[n] = {name: summary([row[name] for row in rows]) for name in rows[0]}
        lengths[n]["event"] = summary([totals[k] for k in keys])
        # Match the position-wise kernel estimator used for native activity labels.
        positions = [median((intervals[k][i][1] - intervals[k][i][0]) / 1000 for k in keys)
                     for i in range(n)]
        lengths[n]["position_medians"] = positions
    long = lengths[64]
    slopes = {n: summary([(totals[(*shape, 64, r)] - totals[(*shape, n, r)]) / (64 - n)
                          for r in REPS]) for n in LENGTHS[:-1]}
    if min(x["median"] for x in slopes.values()) <= 0:
        raise ValueError("nonpositive marker increment")
    service, gap = long["mean_kernel"], long["mean_gap"]
    # The event and CUPTI passes are independent. Subtract their intervals
    # conservatively and retain disagreement with the direct gap.
    low = min(gap["low"], min(x["low"] for x in slopes.values()) - service["high"])
    high = max(gap["high"], max(x["high"] for x in slopes.values()) - service["low"])
    increment = slopes[8]["median"]
    launch = h["launch"] / h["mhz"]
    graph = marker(*shape, h)
    observed = median(long["position_medians"])
    return dict(threads=shape[0], ctas=shape[1], lengths=lengths, event_slopes_to_64=slopes,
                event_increment=increment, cupti_service=service["median"], cupti_gap=gap["median"],
                effective_gap=increment - service["median"],
                closure_error=increment - service["median"] - gap["median"],
                gap_envelope=[low, high], launch_inside_envelope=low <= launch <= high,
                launch_minus_gap=[launch - high, launch - low],
                overlap_replays=sum(account(intervals[(*shape, n, r)])["overlap"] > 0
                                    for n, r in product(LENGTHS, REPS)),
                engine_grid=graph, engine_absolute_error=abs(graph - increment),
                kernel_after_launch_subtraction=graph - launch, cupti_position_median=observed,
                former_kernel_absolute_error=abs(graph - launch - observed),
                kernel_absolute_error=abs(graph - observed))


def study(root, h):
    meta, totals, intervals = read(root)
    cases = [analyze(shape, totals, intervals, h) for shape in SHAPES]
    stats = {k: summary([c[k] for c in cases]) for k in
             ("event_increment", "cupti_service", "cupti_gap", "effective_gap", "closure_error",
              "engine_absolute_error", "former_kernel_absolute_error", "kernel_absolute_error")}
    return dict(unit="us", environment=meta["environment"], source_sha256=meta["source_sha256"],
                input_sha256=meta["sha256"], hardware_mhz=h["mhz"], launch=h["launch"] / h["mhz"],
                geometries=len(cases), overlap_replays=sum(c["overlap_replays"] for c in cases),
                compatible_geometries=sum(c["launch_inside_envelope"] for c in cases),
                summary=stats, cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("hardware", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = study(args.root, hardware.load(args.hardware))
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))

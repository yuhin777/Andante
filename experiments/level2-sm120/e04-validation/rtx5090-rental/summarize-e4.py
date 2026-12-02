"""Validate the two native query-zero captures and summarize their GPU measurements."""

import csv
from pathlib import Path
import re
from statistics import median
import sys


def validate_output(log):
    data = log.read_text()
    matches = re.findall(
        r"^First query BF16 elements=(\d+) unequal_bits=(\d+) max_abs=\S+ relative_rms=\S+ outside_tolerance=(\d+)$",
        data, re.M,
    )
    if (not matches or len(set(matches)) != 1 or "PASS L2 sweep checksums" not in data
            or "PASS all 64 heads of the first query" not in data):
        raise ValueError(f"Incomplete or inconsistent correctness checks in {log}")
    elements, unequal, outside = map(int, matches[0])
    if elements != 32768 or outside != 0:
        raise ValueError(f"Numerical validation failed in {log}")
    return elements, unequal, outside


def summarize(folder, seed):
    path = folder / f"seed-{seed}"
    checks = [validate_output(path / name) for name in ("events.log", "profile.log", "ncu.log")]
    if len(set(checks)) != 1:
        raise ValueError(f"BF16 checks disagree across profiler runs in {path}")
    with (path / "activity.csv").open() as f:
        events = list(csv.DictReader(f))
    if [int(row["sample"]) for row in events] != list(range(1, 22)):
        raise ValueError(f"Expected 21 timed sweep-attention pairs in {path}")
    durations = [int(row["attention_duration_ns"]) for row in events]

    with (path / "ncu.csv").open() as f:
        rows = csv.DictReader(f)
        units = next(rows)
        samples = list(rows)
    counter = "sm__cycles_elapsed.avg"
    elapsed = "gpu__time_duration.avg"
    if units[counter] != "cycle" or units[elapsed] != "ns" or len(samples) != 3:
        raise ValueError(f"Expected three NCU samples in base units in {path}")
    for row in samples:
        if ("sparse_mla_prefill_mg_dual_kernel<" not in row["Kernel Name"]
                or row["Grid Size"].replace(" ", "") != "(2,1,1)"
                or row["Block Size"].replace(" ", "") != "(384,1,1)"):
            raise ValueError(f"Unexpected NCU kernel or launch dimensions in {path}")
    cycles = [float(row[counter].replace(",", "")) for row in samples]
    times = [float(row[elapsed].replace(",", "")) for row in samples]
    if not all(value > 0 for value in durations + cycles + times):
        raise ValueError(f"Invalid measurement in {path}")
    return (seed, median(durations) / 1000, median(cycles), *checks[0], median(times) / 1000)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    records = [summarize(folder, seed) for seed in (713, 714)]
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("seed", "native_median_us", "ncu_sm_cycles_elapsed_avg",
                         "bf16_elements", "bf16_unequal_bits", "bf16_outside_tolerance",
                         "ncu_median_us"))
        writer.writerows(records)

"""Replay both V11 Ports schedules against the same measured Serial requests."""

import argparse
from pathlib import Path
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE.parent)]
from confirmed import KEYS, OFFSETS, SHAPES, require
from sm120.model.replay import BATCH, ENGINE, MODEL, Study, key, read, write_csv

RATIOS = ("native_over_serial", "serial_over_async", "native_over_async")


def pair(rows, native):
    """Join on request identity and check coverage before computing any ratios."""
    times = {}
    for row in rows:
        case = key(row)
        arm = row["schedule"]
        require(row["model"] == MODEL and arm in ("serial", "async"), "Unexpected model or schedule")
        require(case in native and float(row["native_us"]) == native[case], f"Wrong Native case {case}")
        us = float(row["predicted_us"])
        require(0 < us < float("inf") and 0 < native[case] < float("inf"), "Invalid latency")
        require((case, arm) not in times, f"Duplicate {arm} for {case}")
        times[case, arm] = us
    require(set(native) == set(KEYS) and len(times) == 2 * len(KEYS), "Incomplete schedule pair")
    results = []
    for case in KEYS:
        serial, asynchronous = times[case, "serial"], times[case, "async"]
        results.append(dict(profile=case[0], length=case[1], offset=case[2], batch=BATCH,
                            model=MODEL, native_us=native[case], serial_us=serial, async_us=asynchronous,
                            native_over_serial=native[case] / serial,
                            serial_over_async=serial / asynchronous,
                            native_over_async=native[case] / asynchronous))
    return results


def summarize(rows):
    by_key = {key(row): row for row in rows}
    return [dict(profile=p, length=n, batch=BATCH, model=MODEL,
                 **{k: median(by_key[p, n, o][k] for o in OFFSETS) for k in RATIOS})
            for p, n in SHAPES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local level2-sm120 archive")
    parser.add_argument("output", type=Path, help="Fresh output directory")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    study = Study(args.archive)
    out = args.output.resolve()
    out.mkdir(parents=True)
    subprocess.run(["make", "-C", ENGINE.parent.parent, "all"], check=True)
    rows = []
    for schedule in ("serial", "async"):
        target = out / schedule
        subprocess.run([sys.executable, "-B", "-m", "sm120.model.replay", "--archive",
                        args.archive.resolve(), "--workers", str(args.workers), "--schedule",
                        schedule, "--out", target], cwd=ROOT, check=True)
        rows.extend(read(target / "cases.csv"))
    paired = pair(rows, study.native)
    write_csv(out / "by-offset.csv", paired)
    write_csv(out / "summary.csv", summarize(paired))


if __name__ == "__main__":
    main()

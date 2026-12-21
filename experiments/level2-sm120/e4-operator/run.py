"""Report direct Native timings of finite batches with all inputs prepared."""

import argparse
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from confirmed import CASES, GROUPS, OFFSETS, write
from measure import measurements
from matched import report


def legacy_report(archive, output):
    rows = measurements(archive)
    summary = []
    for profile, length, batch in GROUPS:
        group = [rows[profile, length, o, batch] for o in OFFSETS]
        board, = {r["native_board"] for r in group}
        summary.append(dict(profile=profile, length=length, batch=batch, native_board=board,
                            native_us=median(r["native_us"] for r in group),
                            serial_selections=sum(r["native_arm"] == "serial" for r in group),
                            pipeline_selections=sum(r["native_arm"] == "pipeline" for r in group),
                            same_environment=all(r["same_environment"] for r in group),
                            changed_results=sum(r["changed_results"] for r in group)))
    output.mkdir(parents=True)
    write(output, "by-offset.csv", [rows[key] for key in CASES])
    write(output, "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Main checkout's experiments/level2-sm120 directory")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--legacy-paired", action="store_true",
                        help="Reproduce the earlier prepared two-arm Native selection")
    args = parser.parse_args()
    (legacy_report if args.legacy_paired else report)(args.archive, args.output)

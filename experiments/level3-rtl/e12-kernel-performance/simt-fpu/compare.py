"""Check paired stimuli and emit cycle ratios without assuming a speedup."""
import argparse
import csv
from pathlib import Path
import sys


def load(directory, idx):
    with (Path(directory) / f"idx{idx}/metrics.csv").open() as stream:
        return {row["case"]: row for row in csv.DictReader(stream)}


def check_production(old, updated, shared=False):
    """Check isolated latency, initiation interval and dependency spacing."""
    gap = dict(add=16, mul=16, fma=16, multi=16, chain=16, div=36, divchain=36, cvt=10, max=6)
    for case, spacing in gap.items():
        a, b = old[case], updated[case]
        serialized = shared and case in ("div", "divchain")
        for row, latency in ((a, spacing - 2), (b, 42 if serialized else spacing - 1)):
            if any(int(row[key]) != latency for key in ("latency_min", "latency_max")):
                raise ValueError(f"{case} did not meet the specified latency of {latency}")
        if case == "div" and not shared:
            continue  # Eight tags cannot cover the full-width divide path.
        interval = (44 if serialized else spacing) if case.endswith("chain") else (8 if serialized else 2)
        if int(b["min_issue_gap"]) != interval or float(b["mean_issue_gap"]) != interval:
            raise ValueError(f"{case} failed to sustain an issue interval of {interval}")
        peak = (int(b["latency_max"]) + interval - 1) // interval
        if int(a["peak_inflight"]) != 1 or int(b["peak_inflight"]) != peak:
            raise ValueError(f"unexpected overlap in {case}")
    if int(updated["chain"]["total_cycles"]) > int(old["chain"]["total_cycles"]):
        raise ValueError("the dependent stream regressed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("new")
    parser.add_argument("--check-production", action="store_true",
                        help="check the single-entry to eight-entry timing contract")
    parser.add_argument("--check-shared", action="store_true",
                        help="check the two-core FPGA class widths and divider timing")
    args = parser.parse_args()
    if args.check_shared and args.check_production:
        parser.error("select one timing profile")
    writer = csv.writer(sys.stdout)
    writer.writerow(["idx", "case", "base_total", "new_total", "total_speedup",
                     "fp_speedup", "base_peak", "new_peak"])
    for idx in (0, 1):
        old, updated = load(args.base, idx), load(args.new, idx)
        if not old or old.keys() != updated.keys():
            raise ValueError(f"unpaired cases for idx{idx}")
        if args.check_production or args.check_shared:
            check_production(old, updated, args.check_shared)
        for case, a in old.items():
            b = updated[case]
            if any(a[k] != b[k] for k in ("input_sha256", "warps", "operations")):
                raise ValueError(f"unmatched inputs for idx{idx} {case}")
            writer.writerow([idx, case, a["total_cycles"], b["total_cycles"],
                             int(a["total_cycles"]) / int(b["total_cycles"]),
                             int(a["fp_cycles"]) / int(b["fp_cycles"]),
                             a["peak_inflight"], b["peak_inflight"]])

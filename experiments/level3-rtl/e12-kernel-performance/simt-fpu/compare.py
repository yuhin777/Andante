"""Check paired stimuli and emit cycle ratios without assuming a speedup."""
import argparse
import csv
from pathlib import Path
import sys


def load(directory, idx):
    with (Path(directory) / f"idx{idx}/metrics.csv").open() as stream:
        return {row["case"]: row for row in csv.DictReader(stream)}


def check_production(old, updated):
    """Check the isolated issue, dependency and writeback contract."""
    # Prior and new FMA, DIV, CVT and NCP paths share the same dependency
    # spacing. The new held response consumes one additional edge.
    gap = dict(add=16, mul=16, fma=16, multi=16, chain=16, div=36, cvt=10, max=6)
    for case, spacing in gap.items():
        a, b = old[case], updated[case]
        for row, latency in ((a, spacing - 2), (b, spacing - 1)):
            if any(int(row[key]) != latency for key in ("latency_min", "latency_max")):
                raise ValueError(f"{case} did not preserve the specified latency")
        if case == "div":
            continue  # Eight tags cannot cover the full divide path.
        interval = spacing if case == "chain" else 2
        if int(b["min_issue_gap"]) != interval or float(b["mean_issue_gap"]) != interval:
            raise ValueError(f"{case} failed to sustain an issue interval of {interval}")
        peak = spacing // interval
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
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(["idx", "case", "base_total", "new_total", "total_speedup",
                     "fp_speedup", "base_peak", "new_peak"])
    for idx in (0, 1):
        old, updated = load(args.base, idx), load(args.new, idx)
        if not old or old.keys() != updated.keys():
            raise ValueError(f"unpaired cases for idx{idx}")
        if args.check_production:
            check_production(old, updated)
        for case, a in old.items():
            b = updated[case]
            if any(a[k] != b[k] for k in ("input_sha256", "warps", "operations")):
                raise ValueError(f"unmatched inputs for idx{idx} {case}")
            writer.writerow([idx, case, a["total_cycles"], b["total_cycles"],
                             int(a["total_cycles"]) / int(b["total_cycles"]),
                             int(a["fp_cycles"]) / int(b["fp_cycles"]),
                             a["peak_inflight"], b["peak_inflight"]])

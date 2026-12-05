"""Compare five verified fresh-process totals to the artifact using exact decimal references."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path
import sys


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def index(records, key):
    lookup = {row[key]: row for row in records}
    if len(lookup) != len(records):
        raise ValueError(f"Duplicate {key} in measurements")
    return lookup


def baselines(directory):
    paper = directory / "rtx5090-paper"
    hardware = index(read_csv(paper / "author.csv"), "shape")
    runs = read_csv(paper / "runs.csv")
    if len(hardware) != 3:
        raise ValueError("Expected the three registered GEMMs")
    results = {}
    for case, ref in hardware.items():
        by_build = index([r for r in runs if r["shape"] == case], "build")
        results[case] = (Decimal(ref["sm_cycles"]), *(
            int(by_build[k]["whole_sim_cycles"]) for k in ("paper_artifact", "pinned_e3", "pr26_e3")))
    control = read_csv(directory / "rtx5090-calibration/table8.csv")
    for case in ("gqa", "rmsnorm"):
        by_build = index([r for r in control if r["case"] == case], "revision")
        values = [by_build[k] for k in ("historical", "pinned", "original")]
        if {r["core_icnt_l2_dram_mhz"] for r in values} != {"1800:1800:1800:14001"}:
            raise ValueError("E5 comparison requires the published frequency tuple")
        results[case] = (Decimal(values[0]["hardware_cycles"]), *(int(r["total_cycles"]) for r in values))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="reference directory containing the paper and calibration baseline tables")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verified-totals", type=Path, help="CSV with case,total_cycles after identity/output checks")
    group.add_argument("--reuse-start", action="store_true", help="Starting runtime/config/image/input identities verified")
    args = parser.parse_args()
    baseline = baselines(args.baseline)
    if args.verified_totals:
        candidate = index(read_csv(args.verified_totals), "case")
        if candidate.keys() != baseline.keys():
            raise ValueError("Incomplete or unexpected candidate cases")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("case", "hardware_cycles", "artifact", "upstream", "start", "candidate",
                     "artifact_ape_pct", "candidate_ape_pct", "delta_pp", "passed"))
    passed_all = True
    for case, (hw, artifact, upstream, start) in baseline.items():
        total = start if args.reuse_start else int(candidate[case]["total_cycles"])
        if min(hw, artifact, upstream, start, total) <= 0:
            raise ValueError(f"Nonpositive cycle count for {case}")
        old_distance, new_distance = abs(artifact - hw), abs(total - hw)
        passed = new_distance <= old_distance
        writer.writerow((case, hw, artifact, upstream, start, total, 100*old_distance/hw,
                         100*new_distance/hw, 100*(new_distance-old_distance)/hw, passed))
        passed_all &= passed
    raise SystemExit(0 if passed_all else 1)


if __name__ == "__main__":
    main()

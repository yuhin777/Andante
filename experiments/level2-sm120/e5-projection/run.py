"""Compare prepared sparse batches or report only the two Andante schedules."""

import argparse
from pathlib import Path
import sys

LEVEL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LEVEL), str(LEVEL / "e4-operator")]
from confirmed import check
from finite import CURRENT, HISTORICAL, launch, report, stage, verify
from measure import validate_table
from matched import validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help="Main checkout's experiments/level2-sm120 directory")
    p.add_argument("operator", nargs="?", type=Path, help="Verified E4 output, omit for model only")
    p.add_argument("output", type=Path, help="New output directory")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="Recompute the projection on a CPU")
    mode.add_argument("--stage-only", action="store_true", help="Stage the replay for a separate CPU host")
    p.add_argument("--jobs", type=int, help="Replay workers (default one)")
    p.add_argument("--legacy-paired", action="store_true",
                   help="Use the earlier prepared two-arm E4 table and selection")
    args = p.parse_args()
    if args.legacy_paired and args.operator is None:
        p.error("--legacy-paired requires the earlier E4 table")
    if args.jobs is not None and (args.jobs < 1 or not args.replay):
        p.error("--jobs requires --replay and a positive worker count")
    if args.operator is None:
        print("Model only. Prepared Native measurements pending. Native ratios will be blank.")
    else:
        (validate_table if args.legacy_paired else validate)(args.archive, args.operator)
    model = CURRENT if args.operator else HISTORICAL
    base = args.archive / model["directory"]
    out = args.output.resolve()
    if args.replay or args.stage_only:
        stage(args.archive, args.operator, out)
        if args.replay:
            launch(out, args.jobs or 1)
    else:
        services, native = verify(base / "input", args.operator)
        study = base / "jobs/prepared/fetched/artifacts/study"
        for name in ("batches", "timelines"):
            check(study / f"{name}.csv", model[name])
        out.mkdir(parents=True)
        report(study, services, native, out)


if __name__ == "__main__":
    main()

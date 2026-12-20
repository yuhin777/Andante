"""Compare the same finite operator across measured Native and the two Andante schedules."""

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from confirmed import BATCH_STUDY, check
from finite import OUTPUTS, launch, report, stage, verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help="Main checkout's experiments/level2-sm120 directory")
    p.add_argument("operator", type=Path, help="E4 output directory")
    p.add_argument("output", type=Path, help="New output directory")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="Recompute the projection on a CPU")
    mode.add_argument("--stage-only", action="store_true", help="Stage the replay for a separate CPU host")
    p.add_argument("--jobs", type=int, help="Replay workers (default one)")
    args = p.parse_args()
    if args.jobs is not None and (args.jobs < 1 or not args.replay):
        p.error("--jobs requires --replay and a positive worker count")
    base = args.archive / BATCH_STUDY
    out = args.output.resolve()
    if args.replay or args.stage_only:
        stage(args.archive, args.operator, out)
        if args.replay:
            launch(out, args.jobs or 1)
    else:
        services = verify(base / "input", args.operator)
        study = base / "jobs/batch/fetched/artifacts/study"
        for name, digest in OUTPUTS.items():
            check(study / name, digest)
        out.mkdir(parents=True)
        report(study, services, out)


if __name__ == "__main__":
    main()

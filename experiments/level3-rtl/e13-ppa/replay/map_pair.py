"""Map the two complete projections on the ASIC host."""

from pathlib import Path
import argparse
import gzip
import shutil
import subprocess
import sys


def worker(arm, verify_only):
    sys.path.insert(0, str(Path(arm).resolve()))
    import flow
    import os

    os.chdir(arm)
    flow.TARGETS["engine"] = ("fold_boundary", {}, flow.PRIVATE)
    job = flow.verify()
    if job["top"] != "openbpu4_fold_boundary":
        raise ValueError("Unexpected top")
    if verify_only:
        print(f"{arm} Folded boundary inputs verified")
    else:
        flow.synthesize(job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("c12", "quad"), nargs="?")
    parser.add_argument("--verify", action="store_true", help="check staged inputs without synthesis")
    args = parser.parse_args()
    if args.arm:
        worker(args.arm, args.verify)
    else:
        for arm in ("c12", "quad"):
            cmd = [sys.executable, "-B", __file__, arm]
            if args.verify:
                subprocess.run([*cmd, "--verify"], check=True)
                continue
            dest = Path("evidence") / arm
            dest.mkdir(parents=True)
            with (dest / "job.log").open("w") as log:
                subprocess.run(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            shutil.copytree(Path(arm) / "reports", dest / "reports")
            for name in ("netlist.v", "raw.v"):
                with (Path(arm) / "work" / name).open("rb") as src, gzip.open(
                    dest / (name + ".gz"), "wb"
                ) as sink:
                    shutil.copyfileobj(src, sink)

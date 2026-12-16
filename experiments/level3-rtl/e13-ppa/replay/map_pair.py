"""Map the two complete projections on the ASIC host."""

from pathlib import Path
import gzip
import shutil
import subprocess
import sys


def worker(arm):
    sys.path.insert(0, str(Path(arm).resolve()))
    import flow
    import os

    os.chdir(arm)
    flow.TARGETS["engine"] = ("fold_boundary", {}, flow.PRIVATE)
    job = flow.verify()
    if job["top"] != "openbpu4_fold_boundary":
        raise ValueError("Unexpected top")
    flow.synthesize(job)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in ("c12", "quad"):
        worker(sys.argv[1])
    else:
        for arm in ("c12", "quad"):
            dest = Path("evidence") / arm
            dest.mkdir(parents=True)
            with (dest / "job.log").open("w") as log:
                subprocess.run(
                    [sys.executable, "-B", __file__, arm],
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

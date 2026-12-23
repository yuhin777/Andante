"""Stage the pinned four-length source privately or replay its SM120 schedules."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from confirmed import MATRIX, REVISION, STUDY, check, require

SCORES = Path("e07-design-space/results/20261213-sm120-v4-only/verified/artifacts/out/scores.bin")
LEVEL = Path("experiments/level2-sm120")


def stage(archive, output):
    base = archive / STUDY
    gpu = archive / MATRIX / "gpu/artifacts"
    check(base / "inputs.sha256", "aaf3c474cd9df3f7835f0bb0ce984c29f9c08296d47364146694598026fb5858")
    check(base / "matrix.sha256", "65ba387634e5661d9b56267d2595c13376f538a7d218740b1f80c111ba2ffa53")
    for root, manifest in ((base, "inputs.sha256"), (gpu, "matrix.sha256")):
        for line in (base / manifest).read_text().splitlines():
            sha, file = line.split(maxsplit=1)
            check(archive / SCORES if file == "scores.bin" else root / file, sha)
    require((base / "revision.txt").read_text().strip() == REVISION, "Unexpected revision")
    output.mkdir(parents=True)
    src = output / "source"
    with tarfile.open(base / "source.tar.gz") as bundle:
        bundle.extractall(src, filter="data")
    (output / "revision.txt").write_text(REVISION + "\n")
    print("Verified four-length inputs and staged", REVISION, "in", src)
    return src


def replay(archive, out):
    src = stage(archive, out)
    base = archive / STUDY
    native = src / LEVEL / "e05-operator/prefill/native"
    model = src / LEVEL / "e07-design-space"
    engine = out / "service"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(src), str(native)]),
               IMPACT_ENGINE=str(engine), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(["make", "-C", "sm120/model/runtime", "-j1", "test"], cwd=src, env=env, check=True)
    subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
                    "-I.", model / "contention/service.cpp", "-o", engine], cwd=src, env=env, check=True)
    subprocess.run([sys.executable, "-B", model / "sram-cim/expanded.py",
                    "--inputs", base / "services.json", "--scores", archive / SCORES,
                    "--reference", base / "reference.csv", "--h64", base / "rescored-h64.json",
                    "--h32", base / "rescored-h32.json", "--engine", engine,
                    "--audits", base / "ax-audit.json", base / "dots_bf-audit.json",
                    "--runs", *sorted(base.glob("confirm/*/*/*/run.json")),
                    "--expanded-reference", base / "historical/schedule.csv",
                    "--matrix", archive / MATRIX / "gpu/artifacts/matrix", "--out", out / "study"],
                   cwd=src, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["stage", "run"])
    parser.add_argument("archive", type=Path, help="Main checkout's experiments/level2-sm120 directory")
    parser.add_argument("output", type=Path, help="New private directory for source and outputs")
    args = parser.parse_args()
    require(__debug__ and not os.environ.get("PYTHONOPTIMIZE"), "Enable Python assertions")
    (stage if args.action == "stage" else replay)(args.archive.resolve(), args.output.absolute())

"""Run paired cases in a bounded pool, retaining diagnostics for every failure."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from time import time

HERE = Path(__file__).resolve().parent


def run_one(case):
    family, name, length, n, heads = case.split()
    key = "-".join(case.split())
    path = Path("cases") / key
    path.mkdir(parents=True)
    start = time()
    print("START", key, flush=True)
    with (path / "run.log").open("wb") as log:
        code = subprocess.run(["bash", HERE / "case.sh", args.build, path.resolve(),
                               family, name, length, n, heads], stdout=log,
                              stderr=subprocess.STDOUT, env=dict(os.environ, PARALLEL="1")).returncode
    ev = path / "evidence"
    ev.mkdir(exist_ok=True)
    good = code == 0 and "VERIFIED_PAIR" in (path / "run.log").read_text()
    status = dict(case=case, exit_code=code, checked=good, elapsed_s=time()-start)
    (ev / "status.json").write_text(json.dumps(status, indent=2)+"\n")
    (ev / "run.log").write_bytes((path / "run.log").read_bytes())
    copytree(ev, Path("evidence") / key)
    print("PASS" if good else "FAIL", key, status["elapsed_s"], flush=True)
    return good


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--pairs", default=1, type=int)
    args = parser.parse_args()
    plan = [s for line in args.matrix.read_text().splitlines() if (s := line.strip()) and not s.startswith("#")]
    if not plan or len(set(plan)) != len(plan) or args.pairs*2 > len(os.sched_getaffinity(0)):
        sys.exit("Invalid matrix or insufficient reserved CPUs")
    Path("evidence").mkdir(exist_ok=True)
    (Path("evidence") / "matrix.txt").write_text(args.matrix.read_text())
    with ThreadPoolExecutor(max_workers=args.pairs) as workers:
        results = list(workers.map(run_one, plan))
    sys.exit(0 if all(results) else 1)

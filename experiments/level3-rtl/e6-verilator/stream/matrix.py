"""Run paired cases in a bounded pool, retaining diagnostics for every failure."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
from shutil import copyfileobj, copytree
import subprocess
import sys
from time import time

HERE = Path(__file__).resolve().parent


def cases(matrix, requests):
    """Normalize the effective plan before creating any folders or starting jobs."""
    rows = []
    for line in matrix.splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        if len(fields) != 5 or fields[0] not in ("index", "csa", "fp8", "token") or not (
                fields[1].isascii() and fields[1].isalnum()):
            raise ValueError(f"Invalid case {line!r}")
        family, profile = fields[:2]
        length, n, heads = map(int, fields[2:])
        if requests is not None:
            n = requests
        if not (length > 0 and 1 <= n <= 26 and heads >= 0 and (heads == 0) == (family == "index")):
            raise ValueError(f"Invalid shape {line!r}")
        rows.append(f"{family} {profile} {length} {n} {heads}")
    if not rows or len(set(rows)) != len(rows):
        raise ValueError("Empty plan or duplicate cases")
    return rows


def run_one(case):
    family, name, length, n, heads = case.split()
    key = "-".join(case.split())
    path = args.out / "cases" / key
    path.mkdir(parents=True)
    start = time()
    print("START", key, flush=True)
    command = ["bash", HERE / "case.sh", args.build, path.resolve(), family, name, length, n, heads]
    with (path / "run.log").open("wb") as log, subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, PARALLEL="1")
    ) as proc:
        # Bash may exit before the case's tee. Drain all writers before inspecting evidence.
        copyfileobj(proc.stdout, log)
        code = proc.wait()
    ev = path / "evidence"
    ev.mkdir(exist_ok=True)
    output = (path / "run.log").read_bytes()
    good = code == 0 and b"VERIFIED_PAIR" in output.splitlines()
    status = dict(case=case, exit_code=code, checked=good, elapsed_s=time()-start)
    (ev / "status.json").write_text(json.dumps(status, indent=2)+"\n")
    (ev / "run.log").write_bytes(output)
    copytree(ev, args.out / "evidence" / key)
    print("PASS" if good else "FAIL", key, status["elapsed_s"], flush=True)
    return good


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("--pairs", default=1, type=int)
    parser.add_argument("--out", type=Path, required=True, help="new directory for cases and evidence")
    parser.add_argument("--requests", type=int, help="override the number of independent requests per case")
    args = parser.parse_args()
    try:
        plan = cases(args.matrix.read_text(), args.requests)
    except ValueError as error:
        parser.error(str(error))
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if not 1 <= args.pairs <= (cpus or 1) // 2:
        parser.error("Reserve two CPUs per pair")
    args.out.mkdir(parents=True)
    evidence = args.out / "evidence"
    evidence.mkdir()
    (evidence / "matrix.txt").write_text("\n".join(plan) + "\n")
    with ThreadPoolExecutor(max_workers=args.pairs) as workers:
        results = list(workers.map(run_one, plan))
    sys.exit(0 if all(results) else 1)

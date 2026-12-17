"""Build, audit and execute an immutable SM120 measurement bundle, one phase at a time."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
FILES = ("benchmark.py", "operator_input.py", "convert.py", "dispatch.py", "pressure.py", "pressure_panel.py",
         "pressure_ncu.py", "suite.py", "evaluate.py", "audit_pressure.py", "remaining.py",
         "active.py", "layout.py", "selector_trace.py", "selector_trace.cpp")
LENGTHS = (131072, 262144, 524288)
MODELS = ("csa", "glm", "ernie", "kimi", "mistral")
SENSITIVE = tuple((m, n) for m in ("mistral", "kimi", "ernie") for n in LENGTHS
                  if m != "ernie" or n != 524288)
OFFSETS = (200000, 300000, 400000)
CHECK_OFFSETS = (100000, 110000, 120000)
PHASES = ("smoke", "pilot", "pressure", "counters", "confirm")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inventory(root):
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and p.name != "manifest.json"}


def bundle(sglang, directory):
    import stage
    if directory.exists():
        raise FileExistsError(directory)
    stage.stage(sglang, directory / "package4")
    for name in FILES:
        shutil.copy2(ROOT / name, directory / name)
    (directory / "manifest.json").write_text(json.dumps(inventory(directory), indent=2) + "\n")


def validate(directory):
    manifest = directory / "manifest.json"
    actual = inventory(directory)
    if actual != json.loads(manifest.read_text()) or not set(FILES) <= actual.keys():
        raise ValueError("Bundle changed. Stage a fresh package and recheck it.")
    return digest(manifest)


def jobs(phase, check, uuid, selection=None, *, max_b=32, quick=False):
    """All outputs are relative to a new phase directory. No device discovery on plan."""
    if not check and not uuid:
        raise ValueError("Provide the expected RTX 5090 UUID")
    if quick and not check:
        raise ValueError("Quick cases are for functional checks only")
    if not check and max_b != 32:
        raise ValueError("Use the full pilot ladder on the target")
    mode = ["--mode", "check"] if check else ["--mode", "measure", "--uuid", uuid]
    board = [] if check else ["--uuid", uuid]
    if phase == "smoke":
        yield "smoke", ["benchmark.py", "--tier", "check", *board, "--workload", "csa",
                        "--context", "131072", "--counts", "1"]
    elif phase == "pilot":
        counts = [str(b) for b in (1, 2, 4, 8, 16, 32) if b <= max_b]
        yield "pilot", ["benchmark.py", "--tier", "check" if check else "pilot", *board,
                        "--counts", *counts]
    elif phase == "pressure":
        yield "pressure", ["pressure.py", "--operator-inputs", "--save-addresses", *mode]
    elif phase == "counters":
        for m, n in (SENSITIVE[:1] if quick else SENSITIVE):
            arms = [] if (m, n) == SENSITIVE[0] else [
                "--arms", "consumer", "scan_banded", "joint_banded"]
            yield f"counters/{m}-{n}", ["pressure_ncu.py", "--operator-inputs", *mode,
                                        "--workload", m, "--context", str(n), "--rows", "1024", *arms]
    elif phase == "confirm":
        if check:
            for offset in CHECK_OFFSETS:
                yield f"confirm/{offset}/131072", [
                    "benchmark.py", "--tier", "check", "--spare", "double",
                    "--offset", str(offset), "--counts", "1", "2", "--context", "131072"]
        else:
            if not selection or selection["eligible"] is not True or selection["uuid"] != uuid:
                raise ValueError("Confirmation requires a valid pilot on the selected board")
            for offset in OFFSETS:
                for n in LENGTHS:
                    b = selection["chosen"][str(n)]["batch"]
                    counts = sorted({1, b})
                    yield f"confirm/{offset}/{n}", ["benchmark.py", "--tier", "confirm",
                            *board, "--offset", str(offset), "--context", str(n),
                            "--counts", *map(str, counts)]
    else:
        raise ValueError("Unknown phase")


def check_board(uuid):
    import torch
    sys.path.insert(0, str(ROOT / "package4"))
    import capture
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one physical GPU")
    p = torch.cuda.get_device_properties(0)
    capture.check_mode("measure", p.name, (p.major, p.minor), p.multi_processor_count,
                       str(p.uuid), uuid)


def run(args):
    root = args.output.resolve()
    if root.is_relative_to(ROOT):
        raise ValueError("Store outputs outside the immutable bundle")
    manifest = validate(ROOT)
    selection = selection_hash = None
    if args.phase == "confirm":
        # Check raw evidence before even planning a confirmation or touching CUDA.
        from evaluate import locked_pilot
        selection, selection_hash = locked_pilot(root, ROOT, args.selection, args.uuid, args.check)
    elif args.selection:
        raise ValueError("Selection is only used for confirmation")
    calls = list(jobs(args.phase, args.check, args.uuid, selection, max_b=args.max_b, quick=args.quick))
    if args.plan:
        print(json.dumps(calls, indent=2))
        return
    if not args.check:
        check_board(args.uuid)
    root.mkdir(parents=True, exist_ok=True)
    stamp = root / (args.phase + ".json")
    record = dict(phase=args.phase, check=args.check, uuid=args.uuid, bundle_sha256=manifest,
                  max_b=args.max_b, selection_sha256=selection_hash, jobs=[])
    with stamp.open("x") as f:
        json.dump(record, f)
    for name, command in calls:
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        cmd = [sys.executable, "-u", "-B", *command, "--output", str(dest)]
        begin = time.monotonic()
        job = dict(job=name, command=cmd)
        record["jobs"].append(job)
        print("Running", name, flush=True)
        result = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONNOUSERSITE": "1"})
        job.update(returncode=result.returncode, wall_s=time.monotonic() - begin)
        if result.returncode == 0 and args.phase in ("pilot", "confirm"):
            job["files"] = inventory(dest)
        counters = dest / "counters.json"
        if counters.exists():
            job["status"] = json.loads(counters.read_bytes())["status"]
        temp = stamp.with_suffix(".tmp")
        temp.write_text(json.dumps(record, indent=2) + "\n")
        temp.replace(stamp)
        result.check_returncode()
        if job.get("status") == "unsupported":
            print("Counter access unavailable. Remaining counter jobs are unverified.", flush=True)
            break
    validate(ROOT)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="action", required=True)
    stage = cmds.add_parser("stage")
    stage.add_argument("--sglang", type=Path, required=True)
    stage.add_argument("--bundle", type=Path, required=True)
    execute = cmds.add_parser("run")
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--phase", choices=PHASES, required=True)
    execute.add_argument("--check", action="store_true", help="Exercise workflows without target labels")
    execute.add_argument("--uuid", help="Expected physical RTX 5090 UUID")
    execute.add_argument("--max-b", type=int, choices=(1, 2, 4, 8, 16, 32), default=32)
    execute.add_argument("--quick", action="store_true", help="Only first case for the counter dry run")
    execute.add_argument("--selection", type=Path)
    execute.add_argument("--plan", action="store_true", help="Show the exact jobs without device access")
    args = cli.parse_args()
    if args.action == "stage":
        bundle(args.sglang, args.bundle)
        print("Staged", validate(args.bundle))
    else:
        run(args)


if __name__ == "__main__":
    main()

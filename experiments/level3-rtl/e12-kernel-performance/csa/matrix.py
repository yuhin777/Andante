#!/usr/bin/env python3
"""Reproduce the index controls and full-row CSA calibration matrix."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import shlex
import subprocess
import sys

from replay import sha
from timing import analyze

HERE = Path(__file__).resolve().parent


def inventory(build, output):
    """Record the exact simulator set and common build inputs with the runs."""
    repo = HERE.parents[3]
    rtl = repo / "rtl/openbpu4/baseline/files.f"
    paths = [rtl, *(repo / line for line in rtl.read_text().splitlines() if line.strip()),
             repo / "integration/openbpu4/baseline/prepare-fpu.sh",
             repo / "integration/openbpu4/baseline/vortex-fpu.patch",
             repo / "integration/vortex/msa/stable_exp.h",
             *(HERE / name for name in ("tb_csa.sv", "sim.cpp", "sim.sh", "fixture.cpp",
                                        "attention.h", "attention_ref.h"))]
    binaries = {p.parents[1].name: sha(p) for p in sorted(build.glob("c?i?/obj/Vtb_csa"))}
    fpu = {sha(build / cfg / "VortexFPU.sv") for cfg in binaries}
    if len(fpu) != 1:
        raise ValueError("expected simulators with identical packaged FPU sources")
    info = dict(inputs={str(p.relative_to(repo)): sha(p) for p in paths},
                executables=binaries, fpu=fpu.pop(), fixture=sha(build / "fixture"))
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "build.json"
    if manifest.exists() and json.loads(manifest.read_text()) != info:
        raise ValueError("build changed under an existing matrix")
    manifest.write_text(json.dumps(info, indent=2) + "\n")


def cases():
    for mode in ("native", "idx"):
        yield "edge", f"{mode}_edge", f"{mode} 2331 --rows 3 --index-only"
        yield "edge", f"{mode}_short", f"{mode} 2052 --ties --index-only"
    for name, spec in (
        ("p2_d4", "native 32768 --cores 2"),
        ("p2_d2", "native 32768 --cores 2 --workers 2"),
        ("p2_d1", "native 32768 --cores 2 --workers 1"),
        ("d4", "native 32768"),
        ("d2", "native 32768 --workers 2"),
        ("d1", "native 32768 --workers 1"),
        ("d4_serial", "native 32768 --serial"),
        ("d4_rescan", "native 32768 --rescan"),
        ("d4_idx", "native 32768 --enable-idx"),
        ("d4_tie", "native 32789 --ties"),
        ("idx_tie", "idx 32789 --ties"),
        ("d4_fullscan128", "native 131072 --rescan"),
        ("d2_128", "native 131072 --workers 2"),
        ("d4_128", "native 131072"),
        ("d4_stage", "native 32768 --staged"),
        ("d1_stage_serial", "native 32768 --staged --serial --rescan --workers 1"),
        ("d1_stage", "native 32768 --staged --workers 1"),
        ("d2_stage", "native 32768 --staged --workers 2"),
        ("d4_stage_rescan", "native 32768 --staged --rescan"),
        ("d4_tail", "native 4115 --rows 5"),
        ("idx_tail", "idx 4115 --rows 5"),
    ):
        yield "index", name, spec + " --index-only"
    for cores in (1, 2, 4):
        for kib in (32, 128):
            lengths = (1, 2, 3) if cores == 1 and kib == 128 else (1, 2*cores)
            for rows in lengths:
                if cores == 1 and kib == 32 and rows > 1:
                    continue
                for arm in ("native", "idx", "serial"):
                    if rows == 1 and arm == "serial":
                        continue
                    mode = "native" if arm == "native" else "idx"
                    spec = f"{mode} {1024*kib} --cores {cores} --rows {rows}"
                    if arm == "serial":
                        spec += " --serial"
                    yield "full", f"p{cores}q{rows}k{kib}_{arm}", spec


def selected(suite):
    """Calibration overlaps the edge and full groups. Keep their case definitions shared."""
    for group, name, spec in cases():
        if suite == "calibration":
            if name in ("native_edge", "idx_edge") or (
                    group == "full" and name.startswith(("p2", "p4", "p1q2k128_", "p1q3k128_"))):
                yield name, spec
        elif suite in ("all", group):
            yield name, spec


def check_calibration(data):
    expected = {name for name, _ in selected("calibration")}
    if not data["build_inventory"] or {run["name"] for run in data["runs"]} != expected:
        raise ValueError("calibration requires the selected cases from one fresh matrix build")
    if len(data["comparisons"]) != 24 or {x["arm"] for x in data["holdout"]} != {
            "native", "serial", "idx"}:
        raise ValueError("missing production comparison or holdout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--suite", choices=("edge", "index", "full", "calibration", "all"), default="all")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    commands = []
    for name, spec in selected(args.suite):
        cmd = [sys.executable, str(HERE / "replay.py"), str(args.build),
               str(args.output / name), *spec.split()]
        if args.plan:
            print(shlex.join(cmd))
        commands.append(cmd)
    if args.plan:
        return
    inventory(args.build, args.output)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(subprocess.run, cmd, check=True) for cmd in commands]
        for future in concurrent.futures.as_completed(futures):
            print("PASS", future.result().args[3], flush=True)
    data = analyze(args.output)
    if args.suite == "calibration":
        check_calibration(data)


if __name__ == "__main__":
    main()

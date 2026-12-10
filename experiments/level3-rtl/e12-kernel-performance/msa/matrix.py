#!/usr/bin/env python3
"""Reproduce the trimmed OpenBPU4 MiniMax MSA (mode=0) controls, sweeps, and co-scaled matrix."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import shlex
import subprocess
import sys

from build import records
from replay import parser as replay_parser
from timing import analyze, arm, shape

HERE = Path(__file__).resolve().parent


def inventory(build, output, configs):
    """Collect the configurations used by this suite from their compile-time records."""
    simulators = {}
    common = fixture = None
    for cfg in sorted(configs):
        record = records(build, cfg)
        sim = record["simulator"]
        if simulators and (common != sim["common"] or fixture != record["fixture"]):
            raise ValueError("different common simulator inputs or fixtures in matrix")
        common, fixture = sim["common"], record["fixture"]
        simulators[cfg] = sim
    info = dict(version=2, simulators=simulators, fixture=fixture)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "build.json"
    if manifest.exists() and json.loads(manifest.read_text()) != info:
        raise ValueError("build changed under an existing matrix")
    manifest.write_text(json.dumps(info, indent=2) + "\n")


def trimmed_cases(suite):
    if suite == "trimmed":
        # 1-core edge and smallest-ID tie-break controls (4).
        yield "native_edge", "native 17 --cores 1 --rows 8 --jobs 3 --index-only"
        yield "idx_edge", "idx 17 --cores 1 --rows 8 --jobs 3 --index-only"
        yield "native_tie", "native 20 --cores 1 --rows 8 --jobs 1 --ties --index-only"
        yield "idx_tie", "idx 20 --cores 1 --rows 8 --jobs 1 --ties --index-only"
        # 2-core R in {1, 8, 16} index-only sweep at b=64, Q=4 (6).
        for rows in (1, 8, 16):
            for mode in ("native", "idx"):
                yield f"p2r{rows}b64j4_{mode}_io", f"{mode} 64 --cores 2 --rows {rows} --jobs 4 --index-only"
        # 2-core b in {32, 128} index-only history sweep at R=8, Q=4 (4; b=64 is above).
        for blocks in (32, 128):
            for mode in ("native", "idx"):
                yield f"p2r8b{blocks}j4_{mode}_io", f"{mode} {blocks} --cores 2 --rows 8 --jobs 4 --index-only"
        # 2-core Idle-IDX control paired with p2r8b64j4_native_io (1).
        yield "p2r8b64j4_native_idle_idx_io", "native 64 --cores 2 --rows 8 --jobs 4 --index-only --enable-idx"
        # 2-core R=1 decode at b=128 (Q=1 shared-KV and Q=2 distinct-KV) (4).
        yield "p2r1b128j1_shared_native", "native 128 --cores 2 --rows 1 --jobs 1"
        yield "p2r1b128j1_shared_idx", "idx 128 --cores 2 --rows 1 --jobs 1"
        yield "p2r1b128j2_distinct_native", "native 128 --cores 2 --rows 1 --jobs 2 --distinct-kv"
        yield "p2r1b128j2_distinct_idx", "idx 128 --cores 2 --rows 1 --jobs 2 --distinct-kv"
        # 2-core 32x co-scaled b=128 (J=16384 -> 512 selected), R=8, Q=4 shared & distinct KV (6).
        for kv_name, kv_flag in (("shared", ""), ("distinct", " --distinct-kv")):
            for arm in ("native", "serial", "idx"):
                mode = "native" if arm == "native" else "idx"
                serial = " --serial" if arm == "serial" else ""
                yield (
                    f"p2r8b128j4_{kv_name}_{arm}",
                    f"{mode} 128 --cores 2 --rows 8 --jobs 4{serial}{kv_flag}",
                )
        # 1-core b=128, R=8, Q in {2, 3} holdout, shared KV (6).
        for jobs in (2, 3):
            for arm in ("native", "serial", "idx"):
                mode = "native" if arm == "native" else "idx"
                serial = " --serial" if arm == "serial" else ""
                yield (
                    f"p1r8b128j{jobs}_shared_{arm}",
                    f"{mode} 128 --cores 1 --rows 8 --jobs {jobs}{serial}",
                )
    elif suite == "trimmed-4c":
        # 4-core 32x co-scaled b=128, R=8, Q=8 shared & distinct KV (6).
        for kv_name, kv_flag in (("shared", ""), ("distinct", " --distinct-kv")):
            for arm in ("native", "serial", "idx"):
                mode = "native" if arm == "native" else "idx"
                serial = " --serial" if arm == "serial" else ""
                yield (
                    f"p4r8b128j8_{kv_name}_{arm}",
                    f"{mode} 128 --cores 4 --rows 8 --jobs 8{serial}{kv_flag}",
                )
        # 4-core Idle-IDX control (2).
        yield "p4r8b64j8_native_io", "native 64 --cores 4 --rows 8 --jobs 8 --index-only"
        yield "p4r8b64j8_native_idle_idx_io", "native 64 --cores 4 --rows 8 --jobs 8 --index-only --enable-idx"


def selected(suite):
    if suite in ("trimmed", "trimmed-4c"):
        yield from trimmed_cases(suite)
        return
    if suite == "edge":
        for name, spec in trimmed_cases("trimmed"):
            if name.endswith(("_edge", "_tie")):
                yield name, spec
        return
    if suite == "index":
        for name, spec in trimmed_cases("trimmed"):
            if name.endswith("_io"):
                yield name, spec
        for name, spec in trimmed_cases("trimmed-4c"):
            if name.endswith("_io"):
                yield name, spec
        return
    if suite == "full":
        for name, spec in (*trimmed_cases("trimmed"), *trimmed_cases("trimmed-4c")):
            if "--index-only" not in spec:
                yield name, spec
        return
    if suite == "all":
        yield from trimmed_cases("trimmed")
        yield from trimmed_cases("trimmed-4c")


def plan(suite):
    parser = replay_parser()
    return {name: vars(parser.parse_args([".", name, *spec.split()]))
            for name, spec in selected(suite)}


def check_suite(data, suite):
    expected = plan(suite)
    runs = {run["name"]: run for run in data["runs"]}
    if (not data["build_inventory"] or data["build_provenance"] != "verified"
            or set(runs) != set(expected) or len(runs) != len(data["runs"])):
        raise ValueError(f"{suite} requires its exact cases from verified builds")

    groups = {}
    for name, spec in expected.items():
        key, tag = shape(spec), arm(spec)
        if shape(runs[name]["meta"]) != key or arm(runs[name]["meta"]) != tag:
            raise ValueError(f"wrong run configuration for {name}")
        arms = groups.setdefault(key, {})
        if tag in arms:
            raise ValueError(f"duplicate planned arm for {name}")
        arms[tag] = name

    comparisons, controls, holdouts = set(), set(), set()
    for key, arms in groups.items():
        n, b, rows, jobs, distinct_kv, k_sel, index_only, ties = key
        if "idle" in arms:
            controls.add((arms["B"], arms["idle"]))
        if "X" in arms:
            anchors = tuple(sorted((tag, name) for tag, name in arms.items() if tag != "idle"))
            for metric in (("launch",) if index_only or b == 0 else ("launch", "sparse")):
                comparisons.add((key, metric, anchors))
        if n == 1 and b == 128 and rows == 8 and jobs == 3 and not (distinct_kv or index_only or ties):
            for tag, label in (("B", "native"), ("S", "serial"), ("X", "idx")):
                if tag in arms:
                    holdouts.add((label, b, rows, k_sel))

    for rows, required in (
        ([(shape(row), row["metric"], tuple(sorted(row["anchors"].items())))
          for row in data["comparisons"]], comparisons),
        ([(c["native"], c["idle"]) for c in data["idle_controls"]], controls),
        ([(h["arm"], h["blocks"], h["rows"], h["k_sel"]) for h in data["holdout"]], holdouts),
    ):
        if len(rows) != len(required) or set(rows) != required:
            raise ValueError(f"incomplete or mismatched {suite} comparisons or controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--suite",
        choices=("edge", "index", "full", "all", "trimmed", "trimmed-4c"),
        default="trimmed",
    )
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
    configs = {f"c{m['cores']}i{int(m['mode'] == 'idx' or m['enable_idx'])}"
               for m in plan(args.suite).values()}
    inventory(args.build, args.output, configs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(subprocess.run, cmd, check=True) for cmd in commands]
        for future in concurrent.futures.as_completed(futures):
            print("PASS", future.result().args[3], flush=True)
    data = analyze(args.output)
    check_suite(data, args.suite)


if __name__ == "__main__":
    main()

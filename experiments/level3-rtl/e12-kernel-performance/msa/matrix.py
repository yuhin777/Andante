#!/usr/bin/env python3
"""Reproduce the trimmed OpenBPU4 MiniMax MSA (mode=0) controls, sweeps, and co-scaled matrix."""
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
    paths = [
        rtl,
        *(repo / line for line in rtl.read_text().splitlines() if line.strip()),
        repo / "integration/openbpu4/baseline/prepare-fpu.sh",
        repo / "integration/openbpu4/baseline/vortex-fpu.patch",
        repo / "integration/vortex/msa/stable_exp.h",
        *(HERE / name for name in ("tb_msa.sv", "sim.cpp", "sim.sh", "fixture.cpp",
                                   "attention_ref.h", "msa.h")),
    ]
    binaries = {p.parents[1].name: sha(p) for p in sorted(build.glob("c?i?/obj/Vtb_msa"))}
    fpu = {sha(build / cfg / "VortexFPU.sv") for cfg in binaries}
    if len(fpu) != 1:
        raise ValueError("expected simulators with identical packaged FPU sources")
    info = dict(
        inputs={str(p.relative_to(repo)): sha(p) for p in paths},
        executables=binaries,
        fpu=fpu.pop(),
        fixture=sha(build / "fixture"),
    )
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


def _check_idle_idx(by_name, base_name, idx_name):
    base, idx = by_name[base_name], by_name[idx_name]
    if base["launch"] != idx["launch"] or base.get("first") != idx.get("first"):
        raise ValueError(
            f"non-zero Idle-IDX delta between {base_name} and {idx_name}: "
            f"launch {base['launch']} vs {idx['launch']}"
        )


def check_trimmed(data):
    expected = {name for name, _ in selected("trimmed")}
    if not data["build_inventory"] or {run["name"] for run in data["runs"]} != expected:
        raise ValueError("trimmed requires the exact 31 cases from one fresh matrix build")
    expected_comparisons = {
        (1, 128, 8, 2, False, 4, "launch"),
        (1, 128, 8, 2, False, 4, "sparse"),
        (1, 128, 8, 3, False, 4, "launch"),
        (1, 128, 8, 3, False, 4, "sparse"),
        (2, 128, 1, 1, False, 4, "launch"),
        (2, 128, 1, 1, False, 4, "sparse"),
        (2, 128, 1, 2, True, 4, "launch"),
        (2, 128, 1, 2, True, 4, "sparse"),
        (2, 128, 8, 4, False, 4, "launch"),
        (2, 128, 8, 4, False, 4, "sparse"),
        (2, 128, 8, 4, True, 4, "launch"),
        (2, 128, 8, 4, True, 4, "sparse"),
    }
    got_comparisons = {
        (c["cores"], c["blocks"], c["rows"], c["jobs"], c["distinct_kv"], c.get("k_sel", 4), c["metric"])
        for c in data["comparisons"]
    }
    if len(data["comparisons"]) != 12 or got_comparisons != expected_comparisons:
        raise ValueError("missing trimmed comparison")
    expected_holdout = {(arm, 128, 8, 4) for arm in ("native", "serial", "idx")}
    got_holdout = {(h["arm"], h["blocks"], h["rows"], h.get("k_sel", 4)) for h in data["holdout"]}
    if len(data["holdout"]) != 3 or got_holdout != expected_holdout:
        raise ValueError("missing trimmed holdout")
    _check_idle_idx(
        {run["name"]: run for run in data["runs"]},
        "p2r8b64j4_native_io",
        "p2r8b64j4_native_idle_idx_io",
    )


def check_trimmed_4c(data):
    expected = {name for name, _ in selected("trimmed-4c")}
    if not data["build_inventory"] or {run["name"] for run in data["runs"]} != expected:
        raise ValueError("trimmed-4c requires the exact 8 cases from one fresh matrix build")
    expected_comparisons = {
        (4, 128, 8, 8, False, 4, "launch"),
        (4, 128, 8, 8, False, 4, "sparse"),
        (4, 128, 8, 8, True, 4, "launch"),
        (4, 128, 8, 8, True, 4, "sparse"),
    }
    got_comparisons = {
        (c["cores"], c["blocks"], c["rows"], c["jobs"], c["distinct_kv"], c.get("k_sel", 4), c["metric"])
        for c in data["comparisons"]
    }
    if len(data["comparisons"]) != 4 or got_comparisons != expected_comparisons:
        raise ValueError("missing trimmed-4c comparison")
    _check_idle_idx(
        {run["name"]: run for run in data["runs"]},
        "p4r8b64j8_native_io",
        "p4r8b64j8_native_idle_idx_io",
    )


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
    inventory(args.build, args.output)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(subprocess.run, cmd, check=True) for cmd in commands]
        for future in concurrent.futures.as_completed(futures):
            print("PASS", future.result().args[3], flush=True)
    data = analyze(args.output)
    if args.suite == "trimmed":
        check_trimmed(data)
    elif args.suite == "trimmed-4c":
        check_trimmed_4c(data)


if __name__ == "__main__":
    main()

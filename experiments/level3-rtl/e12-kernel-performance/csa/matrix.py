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
# Four rows test launch latency. Eight reveal an interior gap. Reserve 32 for validation.
BALANCE_ROWS = {"balance": (4,), "interval": (8,), "interval-check": (8, 32)}


def inventory(build, output):
    """Record the exact simulator set and common build inputs with the runs."""
    repo = HERE.parents[3]
    rtl = repo / "rtl/openbpu4/baseline/files.f"
    paths = [rtl, *(repo / line for line in rtl.read_text().splitlines() if line.strip()),
             repo / "integration/openbpu4/baseline/prepare-fpu.sh",
             repo / "integration/openbpu4/baseline/vortex-fpu.patch",
             *(HERE / name for name in ("tb_csa.sv", "sim.cpp", "sim.sh", "fixture.cpp",
                                        "attention.h", "attention_ref.h", "stable_exp.h"))]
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


def one_batch(cores, rows, kib):
    """Use one complete 16-head BF16 batch on the revision 1 implementation."""
    for arm in ("native", "serial", "idx"):
        if rows == 1 and arm == "serial":
            continue
        mode = "native" if arm == "native" else "idx"
        serial = " --serial" if arm == "serial" else ""
        yield (f"p{cores}q{rows}k{kib}_b1_{arm}",
               f"{mode} {1024*kib} --cores {cores} --rows {rows}{serial} --attn-batches 1")


def trimmed_cases(suite):
    cores = 2 if suite == "trimmed" else 4
    if suite == "trimmed":
        for group, name, spec in cases():
            if group == "edge" or name == "p2_d4":
                yield name, spec
    else:
        yield "p4_d4", "native 32768 --cores 4 --index-only"
    yield f"p{cores}_d4_idx", f"native 32768 --cores {cores} --index-only --enable-idx"
    for kib in (4, 16, 32):
        for rows in (1, 2 * cores):
            for mode in ("native", "idx"):
                if kib == 32 and rows == 1 and mode == "native":
                    continue
                yield (f"p{cores}q{rows}k{kib}_{mode}_io",
                       f"{mode} {1024*kib} --cores {cores} --rows {rows} --index-only")
    for rows in (1, 2 * cores):
        yield from one_batch(cores, rows, 32)
    if suite == "trimmed":
        for rows in (2, 3):
            yield from one_batch(1, rows, 32)


def selected(suite):
    """Calibration overlaps the edge and full groups. Keep their case definitions shared."""
    if suite in BALANCE_ROWS:
        for rows in BALANCE_ROWS[suite]:
            yield from one_batch(2, rows, 48)
        return
    if suite in ("trimmed", "trimmed-4c"):
        yield from trimmed_cases(suite)
        return
    for group, name, spec in cases():
        if suite == "calibration":
            if name in ("native_edge", "idx_edge") or (
                    group == "full" and name.startswith(("p2", "p4", "p1q2k128_", "p1q3k128_"))):
                yield name, spec
        elif suite in ("all", group):
            yield name, spec


def _check_idle_idx(by_name, base_name, idx_name):
    base, idx = by_name[base_name], by_name[idx_name]
    if base["launch"] != idx["launch"] or base.get("first") != idx.get("first"):
        raise ValueError(
            f"non-zero Idle-IDX delta between {base_name} and {idx_name}: "
            f"launch {base['launch']} vs {idx['launch']}")


def check_calibration(data):
    expected = {name for name, _ in selected("calibration")}
    if not data["build_inventory"] or {run["name"] for run in data["runs"]} != expected:
        raise ValueError("calibration requires the selected cases from one fresh matrix build")
    if len(data["comparisons"]) != 24 or {x["arm"] for x in data["holdout"]} != {
            "native", "serial", "idx"}:
        raise ValueError("missing production comparison or holdout")


def check_balance(data, suite="balance"):
    expected = {name for name, _ in selected(suite)}
    names = [r["name"] for r in data["runs"]]
    if not data["build_inventory"] or len(names) != len(expected) or set(names) != expected:
        raise ValueError(f"{suite} requires its matched runs from one fresh matrix build")
    metrics = {(rows, kind) for rows in BALANCE_ROWS[suite] for kind in ("launch", "sparse")}
    for c in data["comparisons"]:
        key = c["rows"], c["metric"]
        if (key not in metrics or (c["cores"], c["history"], c["attn_batches"]) != (2, 49152, 1)
                or c["anchors"] != {a: name for a, (name, _) in zip("BSX", one_batch(2, c["rows"], 48))}):
            raise ValueError("mismatched 48 Ki comparison")
        metrics.remove(key)
    if metrics:
        raise ValueError("missing matched 48 Ki comparison")


def check_trimmed(data):
    expected = {name for name, _ in selected("trimmed")}
    if not data["build_inventory"] or {run["name"] for run in data["runs"]} != expected:
        raise ValueError("trimmed requires the selected cases from one fresh matrix build")
    expected_comparisons = {
        (1, 32768, 2, 1, "launch"), (1, 32768, 2, 1, "sparse"),
        (1, 32768, 3, 1, "launch"), (1, 32768, 3, 1, "sparse"),
        (2, 32768, 1, 1, "launch"), (2, 32768, 1, 1, "sparse"),
        (2, 32768, 4, 1, "launch"), (2, 32768, 4, 1, "sparse"),
        (2, 32768, 128, 1, "projection"),
    }
    got_comparisons = {
        (c["cores"], c["history"], c["rows"], c.get("attn_batches", 4), c["metric"])
        for c in data["comparisons"]
    }
    if len(data["comparisons"]) != 9 or got_comparisons != expected_comparisons:
        raise ValueError("missing trimmed comparison")
    expected_holdout = {(arm, 32768, 1) for arm in ("native", "serial", "idx")}
    got_holdout = {(h["arm"], h.get("history"), h.get("attn_batches")) for h in data["holdout"]}
    if len(data["holdout"]) != 3 or got_holdout != expected_holdout:
        raise ValueError("missing trimmed holdout")
    _check_idle_idx({run["name"]: run for run in data["runs"]}, "p2_d4", "p2_d4_idx")


def check_trimmed_4c(data):
    expected = {name for name, _ in selected("trimmed-4c")}
    if not data["build_inventory"] or {run["name"] for run in data["runs"]} != expected:
        raise ValueError("trimmed-4c requires the selected cases from one fresh matrix build")
    expected_comparisons = {
        (4, 32768, 1, 1, "launch"), (4, 32768, 1, 1, "sparse"),
        (4, 32768, 8, 1, "launch"), (4, 32768, 8, 1, "sparse"),
        (4, 32768, 128, 1, "projection"),
    }
    got_comparisons = {
        (c["cores"], c["history"], c["rows"], c.get("attn_batches", 4), c["metric"])
        for c in data["comparisons"]
    }
    if len(data["comparisons"]) != 5 or got_comparisons != expected_comparisons:
        raise ValueError("missing trimmed-4c comparison")
    _check_idle_idx({run["name"]: run for run in data["runs"]}, "p4_d4", "p4_d4_idx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--suite", choices=("edge", "index", "full", "calibration", "all",
                                            "trimmed", "trimmed-4c", *BALANCE_ROWS), default="all")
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
    elif args.suite in BALANCE_ROWS:
        check_balance(data, args.suite)
    elif args.suite == "trimmed":
        check_trimmed(data)
    elif args.suite == "trimmed-4c":
        check_trimmed_4c(data)


if __name__ == "__main__":
    main()

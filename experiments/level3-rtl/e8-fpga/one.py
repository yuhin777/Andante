"""Add single-command programs to verified E8 inputs without opening a device.

Use a fresh output directory on the same filesystem as the immutable original
fixtures. The input files are hard-linked, only the three new program
directories, manifests and XRT executable are generated here.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import sys

from run import (CASES, FAMILIES, FPGA, GEN, MANIFESTS, MODES, STREAM, digest, fresh,
                 load, provenance, require, rtl_hashes, run, save, verify)


def prepare(base, out, name, plan, match):
    profile, ki = name.split("-")
    family, n = FAMILIES[profile], CASES[name]
    source = base / name
    require(plan[name] == {k: digest(source / k) for k in MANIFESTS}, "Changed original manifests")
    if match:
        # A historical directory may contain different intermediate files.
        # Bind the checked data, reference kernel and layout instead.
        for key in ("fixture.json", "images.json"):
            require(match[name][key] == plan[name][key], f"{name} changed {key}")
    case = fresh(out / name)
    with (case / "prepare.log").open("x") as log:
        inputs = case / "input"
        shutil.copytree(source / "input", inputs, copy_function=os.link)
        run("sha256sum", "--strict", "--quiet", "-c", source / "inputs.sha256", cwd=inputs)
        result = verify(inputs, profile)
        require(result == load(source / "fixture.json") and
                (result["requests"], result["history"]) == (n, 1024*int(ki)), "Changed fixture")
        shutil.copyfile(source / "fixture.json", case / "fixture.json")
        run("bash", GEN / "one" / family / "build.sh", inputs, stdout=log)
        with (case / "images.json").open("x") as f:
            run(sys.executable, GEN / "one/audit.py", inputs, family, str(n), stdout=f)
        images = load(case / "images.json")
        require(images["main"] == load(source / "images.json")["main"] and
                images["input_sha256"] == result["input_sha256"] and
                images["layout_sha256"] == result["layout_sha256"], "Changed input or consumer")
        with (case / "inputs.sha256").open("x") as f:
            for path in sorted(inputs.rglob("*")):
                if path.is_file():
                    print(f"{digest(path)}  ./{path.relative_to(inputs)}", file=f)
        run("bash", FPGA / "host/build.sh", case / "xrt", "--stream", family, inputs,
            env={"OB4_ONE": 1}, stdout=log)
        run(case / "xrt/board", "serial", inputs, "--check", env={"OB4_ONE": 1}, stdout=log)
        log.flush()
        plans = [line for line in (case / "prepare.log").read_text().splitlines()
                 if line.startswith("PLAN ")]
        for mode in MODES:
            image = images["images"]["one_"+mode]
            require(f'PLAN one_{mode} rows={image["scan_rows"]} ctas={image["expected_ctas_per_hart"]}'
                    in plans, "Host and program disagree")
        with (case / "host.sha256").open("x") as f:
            for path in (case / "xrt/board", FPGA / "host/host.cpp"):
                print(f"{digest(path)}  {path.name}", file=f)
    print("PASS", name, flush=True)
    return {file: digest(case / file) for file in MANIFESTS}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--match", type=Path, help="Also check fixture and program manifests against cases.json")
    p.add_argument("--case", choices=CASES)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    root = args.prepared.resolve()
    plan = load(root / "cases.json")
    require(load(root / "source.json")["rtl"] == rtl_hashes(), "Changed RTL")
    match = load(args.match) if args.match else None
    names = [args.case] if args.case else list(CASES)
    out = fresh(args.output)
    provenance(out)
    save(out / "base.json", {name: plan[name] for name in names})
    run(sys.executable, STREAM / "check.py")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = pool.map(lambda name: prepare(root, out, name, plan, match), names)
        save(out / "cases.json", dict(zip(names, results)))


if __name__ == "__main__":
    main()

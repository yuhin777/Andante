"""Report Prepared-input Sparse Attention Batch Speedup for six CSA requests."""

import argparse
import gzip
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STREAM = HERE.parent / "e12-kernel-performance/stream"
sys.path[:0] = [str(HERE.parent), str(STREAM)]
from paired import ROOT, fresh, provenance, require, run, save, table, tools
from ddr import MODES, capture, inspect
from reduce import RATE, analyze
from report import hashes


def report(evidence, out, pages=None):
    result = analyze(evidence)
    require((result["profile"], result["length"], result["n"], result["heads"],
             result["scope"], result["baseline"]) == ("csa", 18432, 6, 16, "partial", "R-B"),
            "Expected the 18 Ki CSA stream with six requests, 16 Main heads and the R-B kernel")
    if pages is not None:
        with gzip.open(pages, "rb") as f:
            meta = inspect(f, evidence.parent / "input/input.bin")
        requests = meta["request_sha256"]
        outputs = [hashes(evidence / f"{mode}.sha256")["output.bin"] for mode in MODES]
        require(len(requests) == len(set(requests)) == result["n"] and
                meta["input"] == result["input_sha"] and meta["outputs"] == outputs,
                "DDR pages do not match the six independent requests and both outputs")
        result["request_sha"] = requests
        save(out / "ddr.json", meta)
    # Keep the reducer's on-disk identifiers for archive compatibility.
    save(out / "metrics.json", result)
    rows = []
    arms = [("Native", "native")]
    if "serial" in result:
        arms.append(("Andante Serial", "serial"))
    arms.append(("Andante Async", "quad"))
    for name, key in arms:
        arm = result[key]
        rows.append(dict(architecture=name, batch_cycles=arm["ticks"],
                         batch_speedup=result["native"]["ticks"] / arm["ticks"],
                         serial_over_async=result.get("scheduling_speedup") if key == "quad" else None,
                         native_over_serial=result.get("hardware_speedup") if key == "serial" else None,
                         native_over_async=result["finite_speedup"] if key == "quad" else None,
                         batch_ms=arm["ticks"] * 1000 / RATE))
    table(out / "summary.csv", rows)


def execute(output):
    tools("bash", "python3", "git", "sha256sum", "verilator", "make", "g++", "c++",
          "patch", "realpath", "tar", "sed", "grep", "awk", rv64=True)
    jobs = int(os.environ.get("JOBS") or 1)
    require(jobs > 0, "JOBS must be a positive integer")
    out = fresh(output)
    provenance(out)
    build = out / "build"
    case = out / "case"
    env = dict(JOBS=jobs, OB4_BUILD=build, OB4_BOARD=0, OB4_SERIAL=1, CSA_VARIANT="rb", PREPARE_ONLY=0,
               FIXTURE_ONLY=0, PARALLEL=0, OB4_SCHEDULE_TRACE=None, OB4_CORE_PS=None,
               VORTEX_SOURCE=os.environ.get("VORTEX_SOURCE") or out / "vortex")
    run("bash", ROOT / "openbpu4/tools/prepare-fpu.sh", env=env)
    with (out / "build.log").open("x") as log:
        run("bash", STREAM / "build-rtl.sh", build, env=env, stdout=log)
    run("bash", STREAM / "case.sh", build, case, "csa", "csa", "18432", "6", "16", env=env)
    require((case / "evidence/serial.log").is_file(), "Missing serial control")
    pages = out / "pages.gz"
    with gzip.GzipFile(pages, "xb", compresslevel=4, mtime=0) as f:
        capture(case, f)
    report(case / "evidence", out, pages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("run", help="Build and replay all three schedules").add_argument("output", type=Path)
    check = sub.add_parser("report", help="Recheck existing evidence without running Verilator")
    check.add_argument("evidence", type=Path)
    check.add_argument("output", type=Path)
    check.add_argument("--pages", type=Path, help="Reconstruct DDR with the retained case/input/input.bin")
    args = parser.parse_args()
    if args.action == "run":
        execute(args.output)
    else:
        report(args.evidence.resolve(), fresh(args.output), args.pages)

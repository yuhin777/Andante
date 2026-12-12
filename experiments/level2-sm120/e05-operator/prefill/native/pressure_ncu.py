"""Optional app-range counters for an isolated or joint pressure graph."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pressure


METRICS = ("lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum",
           "dram__bytes_op_read.sum", "dram__bytes_op_write.sum")


def parse_range(text):
    values = csv.reader(line for line in text.splitlines() if line.startswith('"'))
    header, units, *records = values
    if len(records) != 1 or records[0][header.index("Kernel Name")] != "range":
        raise ValueError("Expected exactly one application range")
    result = {}
    for metric in METRICS:
        column = header.index(metric)
        if units[column] != ("sector" if metric.startswith("lts") else "byte"):
            raise ValueError("Unexpected metric units")
        value = int(records[0][column].replace(",", ""))
        if value < 0:
            raise ValueError("Invalid counter")
        result[metric] = value
    result["l2_read_bytes"] = 32 * result[METRICS[0]]
    result["l2_write_bytes"] = 32 * result[METRICS[1]]
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--mode", choices=("check", "measure"), default="check")
    cli.add_argument("--uuid")
    cli.add_argument("--workload", choices=pressure.MODELS, required=True)
    cli.add_argument("--context", type=int, required=True)
    cli.add_argument("--rows", type=int, choices=(128, 1024), default=1024)
    cli.add_argument("--seed-offset", "--offset", type=int, default=0)
    cli.add_argument("--operator-inputs", action="store_true", help="Use benchmark request zero")
    cli.add_argument("--ctas", type=int)
    cli.add_argument("--arms", nargs="+", choices=pressure.ARMS, default=pressure.ARMS)
    cli.add_argument("--ncu", default="ncu", help="Executable name or absolute path")
    args = cli.parse_args()
    if args.mode == "measure" and not args.uuid:
        cli.error("Measurement requires the expected physical RTX 5090 UUID")
    pressure.accounting(args.workload, args.context, args.rows)
    args.output.mkdir(parents=True, exist_ok=False)
    exe = shutil.which(args.ncu)
    result = dict(mode=args.mode, workload=args.workload, context=args.context, rows=args.rows,
                  operator_inputs=args.operator_inputs, seed_offset=args.seed_offset,
                  requested=args.arms, arms={}, ncu=exe)
    if exe is None:
        result.update(status="unsupported", reason="NCU executable unavailable")
    else:
        result["version"] = subprocess.check_output([exe, "--version"], text=True)
        for arm in args.arms:
            dest = args.output / arm
            report = dest.with_suffix(".csv")
            cmd = [exe, "--replay-mode", "app-range", "--cache-control", "none",
                   "--clock-control", "none", "--metrics", ",".join(METRICS),
                   "--csv", "--page", "raw", "--log-file", str(report),
                   sys.executable, "-u", "-B", str(pressure.HERE / "pressure.py"),
                   "--workload", args.workload, "--context", str(args.context),
                   "--rows", str(args.rows), "--seed-offset", str(args.seed_offset),
                   "--mode", args.mode, "--counter", arm, "--output", str(dest)]
            if args.uuid:
                cmd.extend(("--uuid", args.uuid))
            if args.operator_inputs:
                cmd.append("--operator-inputs")
            if args.ctas is not None:
                cmd.extend(("--ctas", str(args.ctas)))
            run = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            dest.with_suffix(".log").write_text(run.stdout)
            raw = report.read_text() if report.exists() else ""
            entry = dict(command=cmd, exit_code=run.returncode)
            result["arms"][arm] = entry
            if "ERR_NVGPUCTRPERM" in raw + run.stdout:
                result.update(status="unsupported", reason="ERR_NVGPUCTRPERM")
                break
            if run.returncode or len(list(dest.glob("*/result.json"))) != 1:
                result.update(status="failed", reason=f"Inspect the logs for {arm}")
                break
            try:
                entry["counters"] = parse_range(raw)
            except (ValueError, IndexError) as exc:
                result.update(status="unsupported", reason=f"Unusable range or metrics: {exc}")
                break
        else:
            result["status"] = "collected"
    (args.output / "counters.json").write_text(json.dumps(result, indent=2) + "\n")
    print(args.output, result["status"], result.get("reason", ""), flush=True)
    if result["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

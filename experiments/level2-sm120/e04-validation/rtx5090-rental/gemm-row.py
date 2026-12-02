"""Validate one FlashGPU-Sim GEMM run and write one CSV row to stdout."""

import csv
import json
import math
import sys
from pathlib import Path

out, shape, run = sys.argv[1:]
mode, repeat = run.split("-")
m, n, k = [int(part[1:]) for part in shape.split("_")]
ctas = {"m1760_n16_k1760": 28, "m3072_n16_k1024": 48}[shape]
ref = json.loads(Path(__file__).with_name("baselines.json").read_text())["gemm"][shape]
archived = ref["archived_hardware_cycles"]
stock = ref["paper_simulator_cycles"]
integrated = ref["integrated_simulator_cycles"]
base = Path(out) / shape / run


def require(condition, message):
    if not condition:
        raise SystemExit(f"{base}: {message}")


log = base.with_suffix(".log").read_text()
checks = log.count(f"Validation PASSED for arg[2]: all {m * n} elements match")
require(checks > 0 and checks == log.count("Launching kernel..."),
        "expected every harness invocation to validate the complete FP16 result")
require("Validation FAILED" not in log and "==ERROR==" not in log, "profiling or validation failed")

with base.with_suffix(".csv").open(newline="") as raw:
    rows = csv.DictReader(line for line in raw if line.startswith('"'))
    units = next(rows, {})
    launches = list(rows)
require(len(launches) == 1, "expected exactly one profiled launch")
row = launches[0]
require(row["Kernel Name"] == "kernel_tma_gemm", "unexpected kernel")
require(row["Grid Size"] == f"({ctas}, 1, 1)" and row["Block Size"] == "(128, 1, 1)",
        "unexpected launch geometry")


def metric(name, unit):
    require(units.get(name) == unit, f"missing {name} in {unit}")
    try:
        value = float(row[name].replace(",", ""))
    except ValueError:
        raise SystemExit(f"{base}: unavailable {name}: {row[name]}") from None
    require(math.isfinite(value) and value > 0, f"invalid {name}: {value}")
    return value


cycles = metric("sm__cycles_elapsed.avg", "cycle")
duration_us = metric("gpu__time_duration.avg" if mode == "full" else "gpu__time_duration.sum", "ns") / 1000
values = {
    "m": m, "n": n, "k": k, "ctas": ctas, "repeat": int(repeat),
    "ncu_mode": "application-full" if mode == "full" else "application-selected-metrics",
    "native_sm_cycles_avg": cycles, "native_duration_us": duration_us,
    "paper_native_sm_cycles_avg": archived, "stock_sim_cycles": stock,
    "integrated_sim_cycles": integrated,
    "native_vs_paper_pct": round(100 * (cycles / archived - 1), 4),
    "stock_sim_vs_native_pct": round(100 * (stock / cycles - 1), 4),
    "integrated_sim_vs_native_pct": round(100 * (integrated / cycles - 1), 4),
    "fp16_values_checked": m * n,
}
writer = csv.DictWriter(sys.stdout, fieldnames=values, lineterminator="\n")
if shape == "m1760_n16_k1760" and run == "selected-1":
    writer.writeheader()
writer.writerow(values)

"""Summarize measurements from the rental kit without mixing profiler intervals."""
import csv
import json
import math
import sys
from pathlib import Path

out = Path(sys.argv[1])
smoke = sys.argv[2] == "smoke"
base = json.loads(Path(__file__).with_name("baselines.json").read_text())


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def error(model, measured):
    if not math.isfinite(measured) or measured <= 0:
        raise ValueError(f"Invalid measurement: {measured}")
    return 100 * (model / measured - 1)


guides = base["attention"]
e4 = rows(out / "e4" / "summary.csv")
if sorted(x["seed"] for x in e4) != ["713", "714"]:
    raise ValueError("Expected exactly one attention result per seed")

lines = ["# RTX 5080 kit rehearsal" if smoke else "# RTX 5090 E4 measurements",
         "", "Device: " + json.loads((out / "device.json").read_text())["name"], ""]
if smoke:
    lines += ["These measurements verify the rental kit on RTX 5080. "
              "RTX 5090 simulation errors are omitted.", ""]
lines += ["## First-query attention", "",
          "| Seed | Native median (µs) | Native NCU SM cycles | BF16 differences / checked |"
          + ("" if smoke else " Integrated model (µs) | Time error | Integrated kernel cycles | Cycle error |"),
          "|---:|---:|---:|---:|" + ("" if smoke else "---:|---:|---:|---:|")]
for row in e4:
    seed = row["seed"]
    duration = float(row["native_median_us"])
    cycles = float(row["ncu_sm_cycles_elapsed_avg"])
    if int(row["bf16_elements"]) != 32768 or int(row["bf16_outside_tolerance"]) != 0:
        raise ValueError(f"Seed {seed} failed BF16 validation")
    line = (f"| {seed} | {duration:.3f} | {cycles:,.2f} | "
            f"{row['bf16_unequal_bits']} / 32,768 |")
    if not smoke:
        model = guides[seed]
        model_us, kernel_cycles = model["model_us"], model["kernel_cycles"]
        line += (f" {model_us:.3f} | {error(model_us, duration):+.2f}% |"
                 f" {kernel_cycles:,} | {error(kernel_cycles, cycles):+.2f}% |")
    lines.append(line)
lines += ["", "Native time is the median of 21 cold Nsight Systems kernel activities. "
          "Nsight Compute measures SM cycles in a separate pass.", "",
          "## Paper GEMM controls", "",
          "| Shape (M × N × K) | Native SM cycles (full profile) |"
          + ("" if smoke else " Archived RTX 5090 cycles | Difference from archive |"),
          "|---|---:|" + ("" if smoke else "---:|---:|")]
gemms = rows(out / "gemm" / "summary.csv")
full = [r for r in gemms if "full" in r["ncu_mode"].lower()]
if {(r["m"], r["n"], r["k"]) for r in full} != {
        ("1760", "16", "1760"), ("3072", "16", "1024")} or len(full) != 2:
    raise ValueError("Expected a full-profile result for each paper GEMM")
for r in full:
    shape = " × ".join(r[k] for k in ("m", "n", "k"))
    measured = float(r["native_sm_cycles_avg"])
    line = f"| {shape} | {measured:,.2f} |"
    if not smoke:
        archived = float(r["paper_native_sm_cycles_avg"])
        line += f" {archived:,.2f} | {error(measured, archived):+.2f}% |"
    lines.append(line)
lines += ["", "See `gemm/summary.csv` for individual runs and `e4/summary.csv` for the "
          "attention results. Signed simulation errors use (model / hardware − 1) × 100%.", ""]
report = "\n".join(lines)
(out / "summary.md").write_text(report)
print(report)

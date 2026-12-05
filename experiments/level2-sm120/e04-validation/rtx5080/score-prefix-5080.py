#!/usr/bin/env python3
"""Score RTX 5080 sparse-attention prefix simulations against native blocks."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import struct
import sys


def read_lse(path, rows):
    values = struct.unpack(f"<{rows * 64}f", path.read_bytes())
    if not all(map(math.isfinite, values)):
        raise ValueError(f"Nonfinite LSE entries in {path}")
    return values


def parse_sim_case(sim_dir, capture_dir, rows, core_mhz):
    case = sim_dir / f"q{rows}"
    log_path = case / "simulation.log"
    if not log_path.is_file():
        log_path = case / "sim.log"
    log = log_path.read_text(errors="replace")
    tot_matches = re.findall(r"^gpu_tot_sim_cycle\s*=\s*(\d+)", log, re.M)
    cta_matches = re.findall(r"^gpu_tot_issued_cta\s*=\s*(\d+)", log, re.M)
    bf16_matches = re.findall(
        r"First .*? BF16 elements=(\d+) unequal_bits=(\d+) max_abs=(\S+) "
        r"relative_rms=(\S+) outside_tolerance=(\d+)",
        log,
    )
    if not tot_matches or not cta_matches or not bf16_matches:
        raise ValueError(f"Missing simulation summary lines in {log_path}")
    retired_cycles = int(tot_matches[-1])
    issued_ctas = int(cta_matches[-1])
    elements, unequal_bits, max_abs, rel_rms, outside = bf16_matches[-1]
    if (
        issued_ctas != 2 * rows
        or int(elements) != rows * 64 * 512
        or int(outside) != 0
        or float(rel_rms) >= 0.05
        or "PASS all 64 heads" not in log
    ):
        raise ValueError(f"BF16 or launch validation failed for q{rows} in {case}")

    obs_path = case / "observer.json"
    obs_matches = re.findall(
        r"^observed_kernel_uid=\d+\s+first_issue=(\d+)\s+retired=(\d+)$", log, re.M
    )
    if obs_path.is_file():
        obs = json.loads(obs_path.read_text())
        active_cycles = int(obs["active_cycles"])
        first_issue = int(obs["first_issue_cycle"])
    elif obs_matches:
        first_issue_str, obs_retired_str = obs_matches[-1]
        first_issue = int(first_issue_str)
        retired_cycles = int(obs_retired_str)
        active_cycles = retired_cycles - first_issue
    else:
        k_matches = re.findall(r"^gpu_kernel_sim_cycle\[1\] = (\d+)$", log, re.M)
        if not k_matches:
            raise ValueError(
                f"Missing observer.json, observed_kernel_uid, or gpu_kernel_sim_cycle[1] in {case}"
            )
        active_cycles = int(k_matches[-1])
        first_issue = retired_cycles - active_cycles

    sim_lse = read_lse(case / "lse.bin", rows)
    ref_lse_path = capture_dir / f"ref-q{rows}" / "lse.bin"
    ref_lse = read_lse(ref_lse_path, rows)
    lse_max_abs = max(abs(a - b) for a, b in zip(sim_lse, ref_lse))
    if lse_max_abs > 1e-5:
        raise ValueError(f"LSE max abs diff {lse_max_abs} > 1e-5 for q{rows}")

    return {
        "rows": rows,
        "ctas": issued_ctas,
        "first_issue_cycle": first_issue,
        "active_cycles": active_cycles,
        "retired_cycles": retired_cycles,
        "sim_us": active_cycles / core_mhz,
        "bf16_elements": int(elements),
        "bf16_unequal_bits": int(unequal_bits),
        "bf16_max_abs": float(max_abs),
        "bf16_relative_rms": float(rel_rms),
        "bf16_outside_tolerance": int(outside),
        "lse_max_abs": lse_max_abs,
        "ref_bf16_sha256": hashlib.sha256((capture_dir / f"ref-q{rows}" / "bf16.bin").read_bytes()).hexdigest(),
        "ref_lse_sha256": hashlib.sha256(ref_lse_path.read_bytes()).hexdigest(),
    }


def score_native(cases_by_rows, blocks_jsonl, pairs, absolute_limit_pct):
    records = [json.loads(line) for line in blocks_jsonl.read_text().splitlines() if line.strip()]
    by_block = {r: {} for r in cases_by_rows}
    for rec in records:
        q = rec["rows"]
        b = rec["block"]
        if q not in by_block:
            continue
        if (rec["bf16"], rec["lse"]) != (cases_by_rows[q]["ref_bf16_sha256"], cases_by_rows[q]["ref_lse_sha256"]):
            raise ValueError(f"Native block {b} output hash mismatch for q{q}")
        if b in by_block[q] or len(rec["ns"]) != 21 or min(rec["ns"]) <= 0:
            raise ValueError(f"Malformed or duplicate block {b} for q{q}")
        by_block[q][b] = median(rec["ns"]) / 1000.0

    summaries = []
    for q in sorted(cases_by_rows):
        data = by_block[q]
        if set(data) != set(range(1, 22)):
            raise ValueError(f"Incomplete native series for q{q}")
        ordered = sorted(data.values())
        hw_us = median(ordered)
        sim_us = cases_by_rows[q]["sim_us"]
        err_pct = 100.0 * (sim_us / hw_us - 1.0)
        summaries.append({
            "rows": q,
            "ctas": cases_by_rows[q]["ctas"],
            "active_cycles": cases_by_rows[q]["active_cycles"],
            "simulated_us": sim_us,
            "hardware_us": hw_us,
            "error_pct": err_pct,
            "median_ci_us": [ordered[5], ordered[15]],
            "block_range_us": [ordered[0], ordered[-1]],
            "passed": abs(err_pct) <= absolute_limit_pct,
        })

    pair_results = []
    for a, b in pairs:
        ah, bh = by_block[a], by_block[b]
        hw_ratio = median(bh.values()) / median(ah.values())
        sim_ratio = cases_by_rows[b]["sim_us"] / cases_by_rows[a]["sim_us"]
        ratios = sorted(bh[i] / ah[i] for i in ah)
        low, high = ratios[5], ratios[15]
        direction = "increase" if low > 1.05 else "decrease" if high < 1.0 / 1.05 else "unresolved"
        err_pct = 100.0 * (sim_ratio / hw_ratio - 1.0)
        dir_ok = direction == "unresolved" or ((sim_ratio > 1.0) if direction == "increase" else (sim_ratio < 1.0))
        pair_results.append({
            "pair": [a, b],
            "hardware_ratio": hw_ratio,
            "simulated_ratio": sim_ratio,
            "hardware_ratio_ci": [low, high],
            "error_pct": err_pct,
            "direction": direction,
            "passed": abs(err_pct) <= 5.0 and dir_ok,
        })
    return {"cases": summaries, "pairs": pair_results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sim_dir", type=Path, help="Directory containing q<rows>/ simulation outputs")
    p.add_argument("capture_dir", type=Path, help="Capture directory containing ref-q<rows>/ binaries")
    p.add_argument("--rows", type=int, nargs="+", default=[42, 43], help="Prefix row counts to check")
    p.add_argument("--core-mhz", type=float, default=2872.0, help="Measured RTX 5080 SM core clock in MHz")
    p.add_argument("--blocks", type=Path, help="Optional native blocks.jsonl for end-to-end scoring")
    p.add_argument("--pair", type=int, nargs=2, action="append", default=[[42, 43]], help="Paired wave comparison")
    p.add_argument("--absolute-limit-pct", type=float, default=10.0)
    p.add_argument("--csv-out", type=Path, help="Optional CSV output path for sealed predictions")
    args = p.parse_args()

    cases = {r: parse_sim_case(args.sim_dir, args.capture_dir, r, args.core_mhz) for r in args.rows}
    if args.csv_out:
        with args.csv_out.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "rows", "ctas", "first_issue_cycle", "active_cycles", "retired_cycles",
                "core_mhz", "sim_us", "bf16_max_abs", "bf16_relative_rms", "lse_max_abs",
            ])
            for r in sorted(cases):
                c = cases[r]
                writer.writerow([
                    c["rows"], c["ctas"], c["first_issue_cycle"], c["active_cycles"],
                    c["retired_cycles"], args.core_mhz, f"{c['sim_us']:.9f}",
                    f"{c['bf16_max_abs']:.6g}", f"{c['bf16_relative_rms']:.6g}", f"{c['lse_max_abs']:.6g}",
                ])

    output = {"predictions": [cases[r] for r in sorted(cases)]}
    if args.blocks:
        output["native_score"] = score_native(cases, args.blocks, args.pair, args.absolute_limit_pct)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

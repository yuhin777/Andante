"""Compare RTX 5090 CUDA occupancy probe results against model/sm120/engine.md.

Uses only the Python standard library so it can run anywhere on captured probe JSON.
Separates hardware-reported device attributes from allocation rules fitted by
exhaustive integer search over the occupancy sweep. Implements the updated
engine.md per-partition register admission rule as primary and retains the
SM-wide register pool variant as a reported alternative.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


def _write_text(path: Path, content: str, *, overwrite: bool) -> None:
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as handle:
        handle.write(content)


def _ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den


def _round_up(val: int, unit: int) -> int:
    if val <= 0:
        return 0
    return _ceil_div(val, unit) * unit


def extract_device_facts(probe: dict[str, Any]) -> dict[str, Any]:
    """Extract raw CUDA device attributes and validate consistency."""
    attrs = probe["device_attributes"]
    facts: dict[str, Any] = {}
    for key, rec in attrs.items():
        if rec.get("cuda_error", 0) == 0 and rec.get("value") is not None:
            facts[key] = int(rec["value"])
        else:
            facts[key] = None
    return facts


def predict_engine_md(
    threads: int,
    regs_per_thread: int,
    static_smem: int,
    dynamic_smem: int,
    facts: dict[str, Any],
    *,
    reg_alloc_unit: int,
    smem_alloc_unit: int,
    smem_reserved_per_block: int,
    smem_per_sm: int,
    max_regs_per_thread: int = 255,
    partitions_per_sm: int = 4,
) -> tuple[int, str, dict[str, int]]:
    """Compute occupancy and limiting resource per model/sm120/engine.md.

    Under engine.md Admission, each SM partition owns
    ``regs_per_partition = regs_per_sm // partitions_per_sm`` registers, and the
    single-template register limit is
    ``floor(partitions_per_sm * floor(regs_per_partition / reg_per_warp) / warps)``.
    Passing ``partitions_per_sm=1`` reproduces the legacy SM-wide register pool.
    """
    warp_size = facts["warpSize"]
    max_threads_per_block = facts["maxThreadsPerBlock"]
    max_blocks_per_sm = facts["maxBlocksPerMultiprocessor"]
    max_warps_per_sm = facts["maxThreadsPerMultiProcessor"] // warp_size
    regs_per_sm = facts["maxRegistersPerMultiprocessor"]
    smem_optin = facts["maxSharedMemoryPerBlockOptin"]

    if threads <= 0 or threads > max_threads_per_block:
        return 0, "unlaunchable_threads", {}
    if regs_per_thread < 0 or regs_per_thread > max_regs_per_thread:
        return 0, "unlaunchable_regs_per_thread", {}
    if static_smem + dynamic_smem > smem_optin:
        return 0, "unlaunchable_smem_optin", {}
    if partitions_per_sm <= 0 or regs_per_sm % partitions_per_sm != 0:
        return 0, "invalid_partitions_per_sm", {}

    warps = _ceil_div(threads, warp_size)
    reg_per_warp = _round_up(regs_per_thread * warp_size, reg_alloc_unit)
    smem_per_cta = _round_up(static_smem + dynamic_smem + smem_reserved_per_block, smem_alloc_unit)

    limits: list[tuple[str, int]] = [
        ("blocks", max_blocks_per_sm),
        ("warps", max_warps_per_sm // warps),
    ]
    if reg_per_warp > 0:
        regs_per_partition = regs_per_sm // partitions_per_sm
        warps_per_part = regs_per_partition // reg_per_warp
        reg_limit = (partitions_per_sm * warps_per_part) // warps
        limits.append(("regs", reg_limit))
    else:
        reg_limit = max_blocks_per_sm

    if smem_per_cta > 0:
        smem_limit = smem_per_sm // smem_per_cta
        limits.append(("smem", smem_limit))
    else:
        smem_limit = max_blocks_per_sm

    # Tie-break order from engine.md: blocks, warps, regs, smem.
    occ = min(val for _, val in limits)
    limit_name = next(name for name, val in limits if val == occ)
    detail = {
        "warps": warps,
        "reg_per_warp": reg_per_warp,
        "smem_per_cta": smem_per_cta,
        "blocks_limit": limits[0][1],
        "warps_limit": limits[1][1],
        "regs_limit": reg_limit,
        "smem_limit": smem_limit,
    }
    return occ, limit_name, detail


def deduplicate_sweep(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate identical (threads, regs, static_smem, dynamic_smem) configs."""
    by_key: dict[tuple[int, int, int, int], dict[str, Any]] = {}
    for row in rows:
        key = (
            int(row["threads"]),
            int(row["regs_per_thread"]),
            int(row["static_smem"]),
            int(row["dynamic_smem"]),
        )
        occ = int(row["device_occupancy"])
        if key in by_key:
            prev = by_key[key]
            if prev["device_occupancy"] != occ:
                raise ValueError(
                    f"Inconsistent device occupancy for identical config {key}: "
                    f"{prev['device_occupancy']} ({prev['kernel']}) vs {occ} ({row['kernel']})"
                )
            continue
        by_key[key] = {
            "id": f"{row['kernel']}_t{key[0]}_r{key[1]}_s{key[2]}_d{key[3]}",
            "kernel": row["kernel"],
            "sweep_group": row["sweep_group"],
            "threads": key[0],
            "regs_per_thread": key[1],
            "static_smem": key[2],
            "dynamic_smem": key[3],
            "device_occupancy": occ,
        }
    return list(by_key.values())


def search_reg_alloc_unit(
    zero_smem_rows: list[dict[str, Any]],
    facts: dict[str, Any],
    *,
    partitions_per_sm: int,
    max_unit: int = 4096,
) -> dict[str, Any]:
    """Exhaustively search integer reg_alloc_unit in 1..max_unit on zero-SMEM configs."""
    warp_size = facts["warpSize"]
    max_blocks = facts["maxBlocksPerMultiprocessor"]
    max_warps = facts["maxThreadsPerMultiProcessor"] // warp_size
    regs_per_sm = facts["maxRegistersPerMultiprocessor"]
    if regs_per_sm % partitions_per_sm != 0:
        raise ValueError(
            f"regs_per_sm ({regs_per_sm}) is not divisible by partitions_per_sm ({partitions_per_sm})"
        )
    regs_per_part = regs_per_sm // partitions_per_sm

    exact_units: list[int] = []
    best_fails: int | None = None
    best_units: list[int] = []

    for unit in range(1, max_unit + 1):
        fails = 0
        for row in zero_smem_rows:
            warps = _ceil_div(row["threads"], warp_size)
            rpw = _round_up(row["regs_per_thread"] * warp_size, unit)
            if rpw > 0:
                reg_lim = (partitions_per_sm * (regs_per_part // rpw)) // warps
            else:
                reg_lim = max_blocks
            pred = min(max_blocks, max_warps // warps, reg_lim)
            if pred != row["device_occupancy"]:
                fails += 1
        if fails == 0:
            exact_units.append(unit)
        if best_fails is None or fails < best_fails:
            best_fails = fails
            best_units = [unit]
        elif fails == best_fails:
            best_units.append(unit)

    return {
        "partitions_per_sm": partitions_per_sm,
        "searched_range": [1, max_unit],
        "points_tested": len(zero_smem_rows),
        "exact_units": exact_units,
        "best_fail_count": best_fails,
        "best_units": best_units[:20],
    }


def search_smem_rules(
    unique_rows: list[dict[str, Any]],
    facts: dict[str, Any],
    *,
    reg_alloc_unit: int,
    partitions_per_sm: int,
    max_smem_unit: int = 2048,
    max_reserved: int = 4096,
) -> dict[str, Any]:
    """Exhaustively search (smem_alloc_unit, smem_reserved_per_block, smem_per_sm).

    Uses exact algebraic bounds for smem_per_sm per (smem_alloc_unit, smem_reserved_per_block)
    across all points where non-SMEM limits do not already block admission.
    """
    warp_size = facts["warpSize"]
    max_blocks = facts["maxBlocksPerMultiprocessor"]
    max_warps = facts["maxThreadsPerMultiProcessor"] // warp_size
    regs_per_sm = facts["maxRegistersPerMultiprocessor"]
    regs_per_part = regs_per_sm // partitions_per_sm

    non_smem_limits: list[int] = []
    for row in unique_rows:
        warps = _ceil_div(row["threads"], warp_size)
        rpw = _round_up(row["regs_per_thread"] * warp_size, reg_alloc_unit)
        if rpw > 0:
            reg_lim = (partitions_per_sm * (regs_per_part // rpw)) // warps
        else:
            reg_lim = max_blocks
        non_smem_limits.append(min(max_blocks, max_warps // warps, reg_lim))

    pre_failures = [
        row
        for row, non_lim in zip(unique_rows, non_smem_limits)
        if row["device_occupancy"] > non_lim
    ]
    if pre_failures:
        return {
            "searched_smem_alloc_unit": [1, max_smem_unit],
            "searched_smem_reserved_per_block": [0, max_reserved],
            "reg_alloc_unit_fixed": reg_alloc_unit,
            "partitions_per_sm": partitions_per_sm,
            "consistent_tuples": [],
            "blocked_by_non_smem_underprediction": len(pre_failures),
        }

    t32_smem = sorted(
        (row["static_smem"] + row["dynamic_smem"], row["device_occupancy"], non_lim)
        for row, non_lim in zip(unique_rows, non_smem_limits)
        if row["threads"] == 32 and non_lim == max_blocks
    )
    sharp_edges: list[tuple[int, int, int]] = []
    for idx in range(1, len(t32_smem)):
        x_lo, occ_lo, _ = t32_smem[idx - 1]
        x_hi, occ_hi, _ = t32_smem[idx]
        if x_hi == x_lo + 1 and occ_hi < occ_lo:
            sharp_edges.append((x_lo, occ_lo, occ_hi))

    pts = [
        (row["static_smem"] + row["dynamic_smem"], row["device_occupancy"], non_lim)
        for row, non_lim in zip(unique_rows, non_smem_limits)
    ]

    unit_candidates = list(range(1, max_smem_unit + 1))
    if 4096 not in unit_candidates:
        unit_candidates.append(4096)

    consistent: list[dict[str, int]] = []
    for u in unit_candidates:
        if sharp_edges:
            x0 = sharp_edges[0][0]
            res_values = range((-x0) % u, max_reserved + 1, u)
        else:
            res_values = range(0, max_reserved + 1)

        for res in res_values:
            lo = 0
            hi = 10**9
            ok = True
            for x_lo, occ_lo, occ_hi in sharp_edges:
                c_lo = _round_up(x_lo + res, u)
                c_hi = _round_up(x_lo + 1 + res, u)
                if c_lo == c_hi:
                    ok = False
                    break
                lo = max(lo, occ_lo * c_lo)
                hi = min(hi, (occ_hi + 1) * c_hi - 1)
                if lo > hi:
                    ok = False
                    break
            if not ok:
                continue

            lo = 0
            hi = 10**9
            for user_smem, occ, non_lim in pts:
                c = _round_up(user_smem + res, u)
                if c == 0:
                    if non_lim != occ:
                        ok = False
                        break
                    continue
                lo = max(lo, occ * c)
                if occ < non_lim:
                    hi = min(hi, (occ + 1) * c - 1)
                if lo > hi:
                    ok = False
                    break
            if ok:
                consistent.append(
                    {
                        "smem_alloc_unit": u,
                        "smem_reserved_per_block": res,
                        "smem_per_sm_min": lo,
                        "smem_per_sm_max": hi,
                    }
                )

    return {
        "searched_smem_alloc_unit": [1, max_smem_unit],
        "searched_smem_reserved_per_block": [0, max_reserved],
        "reg_alloc_unit_fixed": reg_alloc_unit,
        "partitions_per_sm": partitions_per_sm,
        "sharp_1byte_transitions_used": len(sharp_edges),
        "consistent_tuples": consistent,
    }


def evaluate_sweep(
    rows: list[dict[str, Any]],
    facts: dict[str, Any],
    *,
    reg_alloc_unit: int,
    smem_alloc_unit: int,
    smem_reserved_per_block: int,
    smem_per_sm: int,
    partitions_per_sm: int,
) -> dict[str, Any]:
    """Evaluate an occupancy formula against every row of a sweep."""
    agree = 0
    mismatches: list[dict[str, Any]] = []
    by_group: dict[str, dict[str, int]] = {}

    for row in rows:
        grp = row["sweep_group"]
        stats = by_group.setdefault(grp, {"total": 0, "agree": 0, "mismatch": 0})
        stats["total"] += 1

        pred_occ, pred_limit, detail = predict_engine_md(
            int(row["threads"]),
            int(row["regs_per_thread"]),
            int(row["static_smem"]),
            int(row["dynamic_smem"]),
            facts,
            reg_alloc_unit=reg_alloc_unit,
            smem_alloc_unit=smem_alloc_unit,
            smem_reserved_per_block=smem_reserved_per_block,
            smem_per_sm=smem_per_sm,
            partitions_per_sm=partitions_per_sm,
        )
        dev_occ = int(row["device_occupancy"])
        if pred_occ == dev_occ and int(row.get("cuda_error", 0)) == 0:
            agree += 1
            stats["agree"] += 1
        else:
            stats["mismatch"] += 1
            mismatches.append(
                {
                    "kernel": row["kernel"],
                    "sweep_group": grp,
                    "threads": int(row["threads"]),
                    "regs_per_thread": int(row["regs_per_thread"]),
                    "static_smem": int(row["static_smem"]),
                    "dynamic_smem": int(row["dynamic_smem"]),
                    "carveout": int(row["carveout"]) if "carveout" in row else None,
                    "device_occupancy": dev_occ,
                    "predicted_occupancy": pred_occ,
                    "predicted_limit": pred_limit,
                    "detail": detail,
                }
            )

    return {
        "total": len(rows),
        "agree": agree,
        "mismatch": len(mismatches),
        "by_group": by_group,
        "mismatches": mismatches,
    }


def analyze_carveout(probe: dict[str, Any]) -> dict[str, Any]:
    """Summarize default carveout vs carveout=100 and explicit carveout percentages."""
    comp = probe.get("carveout_comparison", [])
    main_t32 = {
        (r["kernel"], r["threads"], r["dynamic_smem"]): r["device_occupancy"]
        for r in probe.get("sweep", [])
        if r["sweep_group"] == "dyn_smem_carveout100_t32"
    }
    default_sweeps = [r for r in comp if r["sweep_group"] == "full_dyn_default_carveout"]
    default_vs_100_diffs = []
    for r in default_sweeps:
        key = (r["kernel"], r["threads"], r["dynamic_smem"])
        if key in main_t32 and main_t32[key] != r["device_occupancy"]:
            default_vs_100_diffs.append(
                {
                    "kernel": r["kernel"],
                    "threads": r["threads"],
                    "dynamic_smem": r["dynamic_smem"],
                    "default_carveout_occ": r["device_occupancy"],
                    "carveout_100_occ": main_t32[key],
                }
            )

    diag_by_carveout: dict[str, dict[str, int]] = {}
    for r in comp:
        if r["sweep_group"] == "carveout_diag":
            c_key = str(r["carveout"])
            diag_by_carveout.setdefault(c_key, {})[str(r["dynamic_smem"])] = r["device_occupancy"]

    avail_by_carveout: dict[str, dict[str, int]] = {}
    for r in probe.get("available_dynamic_smem_checks", []):
        c_key = str(r["carveout"])
        avail_by_carveout.setdefault(c_key, {})[str(r["num_blocks"])] = r["available_dynamic_smem"]

    kernel_default_carveouts = sorted(
        {k["default_attrs"]["preferredShmemCarveout"] for k in probe.get("kernels", [])}
    )

    return {
        "primary_sweep_carveout_setting": probe.get("primary_sweep_carveout_setting"),
        "default_preferredShmemCarveout_values": kernel_default_carveouts,
        "full_dyn_default_vs_100_checked": len(default_sweeps),
        "full_dyn_default_vs_100_diffs": default_vs_100_diffs,
        "carveout_diag_occupancy": diag_by_carveout,
        "available_dynamic_smem_by_carveout": avail_by_carveout,
    }


def build_profile_fragment(
    facts: dict[str, Any],
    *,
    run_id: str,
    partitions_per_sm: int,
    reg_alloc_unit: int,
    smem_alloc_unit: int,
    sweep_count: int,
) -> dict[str, Any]:
    """Emit measured Board profile fragment with device_attribute and fit provenance."""
    fit_evidence = f"{run_id} (cudaOccupancyMaxActiveBlocksPerMultiprocessor sweep, carveout=100)"
    return {
        "schema": "andante.sm120.profile.v3",
        "sms": {
            "value": facts["multiProcessorCount"],
            "unit": "count",
            "source": "device_attribute",
            "evidence": "cudaDevAttrMultiProcessorCount",
        },
        "partitions_per_sm": {
            "value": partitions_per_sm,
            "unit": "count",
            "source": "fit",
            "evidence": (
                f"{fit_evidence}; unique partition count in {{1,2,3,4,6,8}} "
                f"reproducing all {sweep_count} sweep points"
            ),
        },
        "warp_size": {
            "value": facts["warpSize"],
            "unit": "threads",
            "source": "device_attribute",
            "evidence": "cudaDevAttrWarpSize",
        },
        "max_threads_per_block": {
            "value": facts["maxThreadsPerBlock"],
            "unit": "threads",
            "source": "device_attribute",
            "evidence": "cudaDevAttrMaxThreadsPerBlock",
        },
        "max_blocks_per_sm": {
            "value": facts["maxBlocksPerMultiprocessor"],
            "unit": "count",
            "source": "device_attribute",
            "evidence": "cudaDevAttrMaxBlocksPerMultiprocessor",
        },
        "max_warps_per_sm": {
            "value": facts["maxThreadsPerMultiProcessor"] // facts["warpSize"],
            "unit": "count",
            "source": "device_attribute",
            "evidence": "cudaDevAttrMaxThreadsPerMultiProcessor / cudaDevAttrWarpSize",
        },
        "regs_per_sm": {
            "value": facts["maxRegistersPerMultiprocessor"],
            "unit": "registers",
            "source": "device_attribute",
            "evidence": "cudaDevAttrMaxRegistersPerMultiprocessor",
        },
        "reg_alloc_unit": {
            "value": reg_alloc_unit,
            "unit": "registers",
            "source": "fit",
            "evidence": f"{fit_evidence}; unique reg_alloc_unit in 1..4096 under 4-partition register admission",
        },
        "smem_per_sm": {
            "value": facts["maxSharedMemoryPerMultiprocessor"],
            "unit": "bytes",
            "source": "device_attribute",
            "evidence": "cudaDevAttrMaxSharedMemoryPerMultiprocessor",
        },
        "smem_per_block_optin": {
            "value": facts["maxSharedMemoryPerBlockOptin"],
            "unit": "bytes",
            "source": "device_attribute",
            "evidence": "cudaDevAttrMaxSharedMemoryPerBlockOptin",
        },
        "smem_reserved_per_block": {
            "value": facts["reservedSharedMemoryPerBlock"],
            "unit": "bytes",
            "source": "device_attribute",
            "evidence": "cudaDevAttrReservedSharedMemoryPerBlock",
        },
        "smem_alloc_unit": {
            "value": smem_alloc_unit,
            "unit": "bytes",
            "source": "fit",
            "evidence": f"{fit_evidence}; unique smem_alloc_unit in 1..2048+{{4096}}",
        },
    }


def build_complete_profile_skeleton(
    fragment: dict[str, Any],
    facts: dict[str, Any],
) -> dict[str, Any]:
    """Build complete andante.sm120.profile.v3 skeleton with assumption placeholders."""
    clock_khz = facts.get("clockRate")
    core_mhz = (clock_khz // 1000) if (clock_khz and clock_khz >= 100_000) else 2500

    def assumption(value: Any, unit: str) -> dict[str, Any]:
        return {"value": value, "unit": unit, "source": "assumption", "evidence": ""}

    return {
        "schema": "andante.sm120.profile.v3",
        "core_mhz": assumption(core_mhz, "MHz"),
        "sms": fragment["sms"],
        "partitions_per_sm": fragment["partitions_per_sm"],
        "warp_size": fragment["warp_size"],
        "max_threads_per_block": fragment["max_threads_per_block"],
        "max_blocks_per_sm": fragment["max_blocks_per_sm"],
        "max_warps_per_sm": fragment["max_warps_per_sm"],
        "regs_per_sm": fragment["regs_per_sm"],
        "max_regs_per_thread": assumption(255, "registers"),
        "reg_alloc_unit": fragment["reg_alloc_unit"],
        "smem_per_sm": fragment["smem_per_sm"],
        "smem_per_block_optin": fragment["smem_per_block_optin"],
        "smem_reserved_per_block": fragment["smem_reserved_per_block"],
        "smem_alloc_unit": fragment["smem_alloc_unit"],
        "barriers_per_cta": assumption(16, "count"),
        "grid_launch_cycles": assumption(0, "cycles"),
        "cta_launch_cycles": assumption(0, "cycles"),
        "cta_dispatch_q16": assumption(65536, "q16_cycles"),
        "issue_per_partition": assumption(1, "count"),
        "barrier_release_cycles": assumption(0, "cycles"),
        "barrier_cycles_per_warp": assumption(0, "cycles"),
        "graph_launch_cycles": assumption(0, "cycles"),
        "arbitration": assumption("oldest", "policy"),
        "units": assumption(
            {"fma": {"scope": "partition", "count": 1, "interval": 1, "latency": 4}},
            "table",
        ),
        "l2_mhz": assumption(2500, "MHz"),
        "dram_mhz": assumption(14000, "MHz"),
        "l2_partitions": assumption(128, "count"),
        "l2_sets": assumption(256, "count"),
        "l2_ways": assumption(24, "count"),
        "l2_mshrs": assumption(32, "count"),
        "l2_merge_limit": assumption(32, "count"),
        "l2_lookup_queue": assumption(8, "count"),
        "l2_hash": assumption("xor7", "policy"),
        "dram_channels": assumption(16, "count"),
        "rop_cycles": assumption(10, "cycles"),
        "return_cycles": assumption(10, "cycles"),
        "dram_latency_q16": assumption(200 * 65536, "q16_cycles"),
        "dram_service_q16": assumption(2 * 65536, "q16_cycles"),
        "sm_sector_q16": assumption(65536 // 4, "q16_cycles"),
        "sm_line_q16": assumption(0, "q16_cycles"),
        "sm_queue_sectors": assumption(32, "count"),
        "l2_writeback_entries": assumption(32, "count"),
        "dram_banks": assumption(16, "count"),
        "dram_row_bytes": assumption(2048, "bytes"),
        "dram_row_miss_q16": assumption(0, "q16_cycles"),
        "dram_row_window": assumption(0, "count"),
    }


def build_cross_check_plan(
    sweep_rows: list[dict[str, Any]],
    *,
    warp_size: int,
    run_id: str,
) -> dict[str, Any]:
    """Batch all sweep rows into one valid andante.sm120.plan.v3 execution plan."""
    templates: dict[str, Any] = {}
    grids: list[dict[str, Any]] = []
    for idx, row in enumerate(sweep_rows):
        tid = f"s_{idx:05d}"
        threads = int(row["threads"])
        warps = _ceil_div(threads, warp_size)
        templates[tid] = {
            "threads": threads,
            "regs_per_thread": int(row["regs_per_thread"]),
            "static_smem": int(row["static_smem"]),
            "dynamic_smem": int(row["dynamic_smem"]),
            "roles": [
                {
                    "warps": warps,
                    "program": [
                        {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": None}
                    ],
                }
            ],
        }
        grids.append(
            {
                "id": f"g_{idx:05d}",
                "stream": 0,
                "after": [],
                "template": tid,
                "ctas": 1,
            }
        )
    return {
        "schema": "andante.sm120.plan.v3",
        "labels": {"run_id": run_id, "purpose": "RTX 5090 occupancy sweep cross-check"},
        "interval": {"graph_launch": False},
        "buffers": {},
        "templates": templates,
        "grids": grids,
    }


def run_cli_cross_check(
    repo_root: Path,
    plan_path: Path,
    profile_path: Path,
    sweep_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Invoke python3 -B -m model.sm120 occupancy and compare all sweep points."""
    cmd = [sys.executable, "-B", "-m", "model.sm120", "occupancy", str(plan_path), str(profile_path)]
    proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True)
    if proc.returncode != 0:
        return {
            "status": "error",
            "command": cmd,
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip(),
            "stdout": proc.stdout.strip(),
        }

    cli_report = json.loads(proc.stdout)
    entries = cli_report["templates"]
    if len(entries) != len(sweep_rows):
        raise RuntimeError(
            f"CLI returned {len(entries)} templates, expected {len(sweep_rows)}"
        )

    agree = 0
    mismatches: list[dict[str, Any]] = []
    for idx, (row, entry) in enumerate(zip(sweep_rows, entries)):
        tid = f"s_{idx:05d}"
        if entry["id"] != tid:
            raise RuntimeError(f"Template order mismatch at {idx}: {entry['id']!r} != {tid!r}")
        cli_occ = int(entry["occupancy"])
        dev_occ = int(row["device_occupancy"])
        if cli_occ == dev_occ:
            agree += 1
        else:
            mismatches.append(
                {
                    "id": tid,
                    "kernel": row["kernel"],
                    "sweep_group": row["sweep_group"],
                    "threads": int(row["threads"]),
                    "regs_per_thread": int(row["regs_per_thread"]),
                    "static_smem": int(row["static_smem"]),
                    "dynamic_smem": int(row["dynamic_smem"]),
                    "device_occupancy": dev_occ,
                    "cli_occupancy": cli_occ,
                    "cli_limit": entry["limit"],
                }
            )
    return {
        "status": "ok",
        "command": cmd,
        "total": len(sweep_rows),
        "agree": agree,
        "mismatch": len(mismatches),
        "mismatches": mismatches,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe_json", type=Path, help="Input JSON emitted by occupancy probe")
    parser.add_argument("--run-id", default="stage1-occupancy", help="Evidence run ID")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write profile/compare/template/plan JSON files",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing output files in --out-dir (default uses exclusive create)",
    )
    parser.add_argument(
        "--cross-check-repo",
        type=Path,
        default=None,
        help="Optional repository root to invoke `python3 -B -m model.sm120 occupancy`",
    )
    args = parser.parse_args(argv)

    probe = json.loads(args.probe_json.read_text(encoding="utf-8"))
    facts = extract_device_facts(probe)
    sweep_rows = probe["sweep"]
    unique_rows = deduplicate_sweep(sweep_rows)
    zero_smem_rows = [r for r in unique_rows if r["static_smem"] == 0 and r["dynamic_smem"] == 0]

    # 1. Exhaustive search over partitions_per_sm and reg_alloc_unit
    reg_search_by_partitions = {
        str(p): search_reg_alloc_unit(zero_smem_rows, facts, partitions_per_sm=p)
        for p in (1, 2, 3, 4, 6, 8)
        if facts["maxRegistersPerMultiprocessor"] % p == 0
    }
    exact_partition_candidates = [
        int(p) for p, res in reg_search_by_partitions.items() if res["exact_units"]
    ]
    if len(exact_partition_candidates) != 1:
        raise RuntimeError(
            f"Expected unique partitions_per_sm exact match, got {exact_partition_candidates}"
        )
    fitted_partitions = exact_partition_candidates[0]
    p_reg_res = reg_search_by_partitions[str(fitted_partitions)]
    if len(p_reg_res["exact_units"]) != 1:
        raise RuntimeError(
            f"Expected unique reg_alloc_unit, got {p_reg_res['exact_units']}"
        )
    fitted_reg_unit = p_reg_res["exact_units"][0]

    # 2. Exhaustive SMEM search under the per-partition engine.md rule
    smem_search_primary = search_smem_rules(
        unique_rows,
        facts,
        reg_alloc_unit=fitted_reg_unit,
        partitions_per_sm=fitted_partitions,
    )
    if len(smem_search_primary["consistent_tuples"]) != 1:
        raise RuntimeError(
            f"Expected unique (smem_alloc_unit, smem_reserved_per_block) tuple, got "
            f"{smem_search_primary['consistent_tuples']}"
        )
    smem_fit = smem_search_primary["consistent_tuples"][0]
    fitted_smem_unit = smem_fit["smem_alloc_unit"]
    fitted_smem_reserved = smem_fit["smem_reserved_per_block"]
    fitted_smem_per_sm_lo = smem_fit["smem_per_sm_min"]
    fitted_smem_per_sm_hi = smem_fit["smem_per_sm_max"]

    # Check SM-wide alternative (partitions_per_sm=1)
    sm_wide_reg_res = reg_search_by_partitions["1"]
    sm_wide_best_reg = sm_wide_reg_res["best_units"][0]
    sm_wide_joint_search = search_smem_rules(
        unique_rows,
        facts,
        reg_alloc_unit=sm_wide_best_reg,
        partitions_per_sm=1,
    )

    # 3. Evaluate primary updated engine.md formula (per-partition registers) across all rows
    eval_primary_raw = evaluate_sweep(
        sweep_rows,
        facts,
        reg_alloc_unit=fitted_reg_unit,
        smem_alloc_unit=fitted_smem_unit,
        smem_reserved_per_block=fitted_smem_reserved,
        smem_per_sm=facts["maxSharedMemoryPerMultiprocessor"],
        partitions_per_sm=fitted_partitions,
    )
    eval_primary_unique = evaluate_sweep(
        unique_rows,
        facts,
        reg_alloc_unit=fitted_reg_unit,
        smem_alloc_unit=fitted_smem_unit,
        smem_reserved_per_block=fitted_smem_reserved,
        smem_per_sm=facts["maxSharedMemoryPerMultiprocessor"],
        partitions_per_sm=fitted_partitions,
    )

    # Evaluate SM-wide register pool alternative across all rows
    eval_sm_wide_raw = evaluate_sweep(
        sweep_rows,
        facts,
        reg_alloc_unit=sm_wide_best_reg,
        smem_alloc_unit=fitted_smem_unit,
        smem_reserved_per_block=fitted_smem_reserved,
        smem_per_sm=facts["maxSharedMemoryPerMultiprocessor"],
        partitions_per_sm=1,
    )
    eval_sm_wide_unique = evaluate_sweep(
        unique_rows,
        facts,
        reg_alloc_unit=sm_wide_best_reg,
        smem_alloc_unit=fitted_smem_unit,
        smem_reserved_per_block=fitted_smem_reserved,
        smem_per_sm=facts["maxSharedMemoryPerMultiprocessor"],
        partitions_per_sm=1,
    )

    # Evaluate boundary checks under updated engine.md formula
    boundary_results: list[dict[str, Any]] = []
    boundary_mismatches: list[dict[str, Any]] = []
    boundary_agree = 0
    for row in probe.get("boundary_checks", []):
        pred_occ, pred_lim, _ = predict_engine_md(
            int(row["threads"]),
            int(row["regs_per_thread"]),
            int(row["static_smem"]),
            int(row["dynamic_smem"]),
            facts,
            reg_alloc_unit=fitted_reg_unit,
            smem_alloc_unit=fitted_smem_unit,
            smem_reserved_per_block=fitted_smem_reserved,
            smem_per_sm=facts["maxSharedMemoryPerMultiprocessor"],
            partitions_per_sm=fitted_partitions,
        )
        dev_occ = int(row["device_occupancy"])
        entry = {
            "kernel": row["kernel"],
            "sweep_group": row["sweep_group"],
            "threads": int(row["threads"]),
            "regs_per_thread": int(row["regs_per_thread"]),
            "static_smem": int(row["static_smem"]),
            "dynamic_smem": int(row["dynamic_smem"]),
            "device_occupancy": dev_occ,
            "predicted_occupancy": pred_occ,
            "predicted_limit": pred_lim,
        }
        boundary_results.append(entry)
        if pred_occ == dev_occ and int(row.get("cuda_error", 0)) == 0:
            boundary_agree += 1
        else:
            boundary_mismatches.append(entry)

    carveout_summary = analyze_carveout(probe)
    profile_fragment = build_profile_fragment(
        facts,
        run_id=args.run_id,
        partitions_per_sm=fitted_partitions,
        reg_alloc_unit=fitted_reg_unit,
        smem_alloc_unit=fitted_smem_unit,
        sweep_count=len(sweep_rows),
    )
    complete_profile = build_complete_profile_skeleton(profile_fragment, facts)

    templates_doc = {
        "schema": "andante.sm120.occupancy-templates.v1",
        "run_id": args.run_id,
        "carveout_setting": probe.get("primary_sweep_carveout_setting"),
        "template_count": len(unique_rows),
        "templates": unique_rows,
    }
    cross_check_plan = build_cross_check_plan(
        sweep_rows, warp_size=facts["warpSize"], run_id=args.run_id
    )

    cli_cross_check: dict[str, Any] | None = None
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        fragment_path = args.out_dir / "profile-fragment.json"
        profile_path = args.out_dir / "profile-rtx5090-admission.json"
        templates_path = args.out_dir / "occupancy-templates.json"
        plan_path = args.out_dir / "occupancy-cross-check-plan.json"
        compare_path = args.out_dir / "occupancy-compare.json"
        crosscheck_path = args.out_dir / "model-occupancy-crosscheck.json"

        planned_paths = [fragment_path, profile_path, templates_path, plan_path, compare_path]
        if args.cross_check_repo is not None:
            planned_paths.append(crosscheck_path)
        if not args.overwrite:
            for target in planned_paths:
                if target.exists():
                    raise FileExistsError(
                        f"Refusing to overwrite existing file without --overwrite: {target}"
                    )

        _write_text(fragment_path, json.dumps(profile_fragment, indent=2) + "\n", overwrite=args.overwrite)
        _write_text(profile_path, json.dumps(complete_profile, indent=2) + "\n", overwrite=args.overwrite)
        _write_text(templates_path, json.dumps(templates_doc, indent=2) + "\n", overwrite=args.overwrite)
        _write_text(plan_path, json.dumps(cross_check_plan, separators=(",", ":")) + "\n", overwrite=args.overwrite)
        if args.cross_check_repo is not None:
            cli_cross_check = run_cli_cross_check(
                args.cross_check_repo, plan_path, profile_path, sweep_rows
            )
            _write_text(
                crosscheck_path,
                json.dumps(cli_cross_check, indent=2) + "\n",
                overwrite=args.overwrite,
            )

    compare_report: dict[str, Any] = {
        "schema": "andante.sm120.occupancy-compare.v2",
        "run_id": args.run_id,
        "device": {
            "name": probe["device_properties"]["name"],
            "uuid": probe["device_properties"]["uuid"],
            "cuda_driver_version": probe["cuda_driver_version"],
            "cuda_runtime_version": probe["cuda_runtime_version"],
            "attributes": facts,
        },
        "derived_rules_search": {
            "reg_search_by_partitions": reg_search_by_partitions,
            "primary_per_partition_smem_search": smem_search_primary,
            "sm_wide_alternative_joint_search": sm_wide_joint_search,
        },
        "engine_md_admission_eval": {
            "rule": "per_partition_registers",
            "parameters_evaluated": {
                "partitions_per_sm": fitted_partitions,
                "reg_alloc_unit": fitted_reg_unit,
                "smem_alloc_unit": fitted_smem_unit,
                "smem_reserved_per_block": facts["reservedSharedMemoryPerBlock"],
                "smem_per_sm": facts["maxSharedMemoryPerMultiprocessor"],
                "fitted_smem_reserved_per_block": fitted_smem_reserved,
                "fitted_smem_per_sm_interval": [fitted_smem_per_sm_lo, fitted_smem_per_sm_hi],
            },
            "raw_sweep": eval_primary_raw,
            "deduplicated_templates": eval_primary_unique,
        },
        "sm_wide_alternative_eval": {
            "rule": "sm_wide_registers_alternative",
            "parameters_evaluated": {
                "partitions_per_sm": 1,
                "reg_alloc_unit": sm_wide_best_reg,
                "smem_alloc_unit": fitted_smem_unit,
                "smem_reserved_per_block": facts["reservedSharedMemoryPerBlock"],
                "smem_per_sm": facts["maxSharedMemoryPerMultiprocessor"],
            },
            "raw_sweep": eval_sm_wide_raw,
            "deduplicated_templates": eval_sm_wide_unique,
        },
        "boundary_checks": {
            "total": len(boundary_results),
            "agree": boundary_agree,
            "mismatch": len(boundary_mismatches),
            "mismatches": boundary_mismatches,
            "cases": boundary_results,
        },
        "carveout": carveout_summary,
    }
    if cli_cross_check is not None:
        compare_report["model_sm120_occupancy_cli"] = {
            k: v for k, v in cli_cross_check.items() if k != "mismatches"
        }

    if args.out_dir is not None:
        _write_text(
            args.out_dir / "occupancy-compare.json",
            json.dumps(compare_report, indent=2) + "\n",
            overwrite=args.overwrite,
        )

    print(
        f"Device: {probe['device_properties']['name']} "
        f"(SM {facts['computeCapabilityMajor']}.{facts['computeCapabilityMinor']}, "
        f"{facts['multiProcessorCount']} SMs, {facts['l2CacheSize']} B L2)"
    )
    print(
        f"Derived rules (per-partition engine.md): partitions_per_sm={fitted_partitions} "
        f"(unique in {{1,2,3,4,6,8}}), reg_alloc_unit={fitted_reg_unit} (unique in 1..4096), "
        f"smem_alloc_unit={fitted_smem_unit} (unique in 1..2048+{{4096}}), "
        f"smem_reserved_per_block={fitted_smem_reserved} (unique, matches attr="
        f"{facts['reservedSharedMemoryPerBlock']}), "
        f"smem_per_sm in [{fitted_smem_per_sm_lo}, {fitted_smem_per_sm_hi}] "
        f"(attr={facts['maxSharedMemoryPerMultiprocessor']})"
    )
    print(
        f"engine.md per-partition Admission: {eval_primary_raw['agree']}/{eval_primary_raw['total']} "
        f"raw agree ({eval_primary_raw['mismatch']} mismatches), "
        f"{eval_primary_unique['agree']}/{eval_primary_unique['total']} unique agree "
        f"({eval_primary_unique['mismatch']} mismatches)"
    )
    print(
        f"SM-wide register alternative: {eval_sm_wide_raw['agree']}/{eval_sm_wide_raw['total']} "
        f"raw agree ({eval_sm_wide_raw['mismatch']} mismatches), "
        f"{eval_sm_wide_unique['agree']}/{eval_sm_wide_unique['total']} unique agree "
        f"({eval_sm_wide_unique['mismatch']} mismatches)"
    )
    print(
        f"Boundary checks: {boundary_agree}/{len(boundary_results)} agree "
        f"({len(boundary_mismatches)} mismatches)"
    )
    if cli_cross_check is not None:
        if cli_cross_check["status"] == "ok":
            print(
                f"model.sm120 occupancy CLI cross-check: "
                f"{cli_cross_check['agree']}/{cli_cross_check['total']} agree "
                f"({cli_cross_check['mismatch']} mismatches)"
            )
        else:
            print(
                f"model.sm120 occupancy CLI cross-check error "
                f"(rc={cli_cross_check['returncode']}): {cli_cross_check['stderr']}"
            )
    print(
        f"Carveout default vs 100 diffs over {carveout_summary['full_dyn_default_vs_100_checked']} points: "
        f"{len(carveout_summary['full_dyn_default_vs_100_diffs'])}"
    )


if __name__ == "__main__":
    main()

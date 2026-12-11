"""Unit tests for SM120 calibration helpers, v3 mirrors, fitting, assembly, and evaluation.

Uses only Python stdlib ``unittest`` and small synthetic summaries/profiles; does
not require a GPU or real collected probe data.
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

_CAL_DIR = Path(__file__).resolve().parent
if str(_CAL_DIR) not in sys.path:
    sys.path.insert(0, str(_CAL_DIR))

import assemble  # noqa: E402
import common  # noqa: E402
import evaluate  # noqa: E402
import fit_compute  # noqa: E402
import mirror_compute  # noqa: E402
from model.sm120.ir.lower import lower_to_plan  # noqa: E402
from model.sm120.ir.plan import PLAN_SCHEMA, validate_plan  # noqa: E402
from model.sm120.ir.profile import PROFILE_SCHEMA, validate_profile  # noqa: E402
from model.sm120.predict import ensure_engine_binary  # noqa: E402


def _make_admission_profile() -> dict[str, object]:
    """Return a valid andante.sm120.profile.v3 admission skeleton with synthetic attributes."""
    def e(
        val: object,
        unit: str,
        src: str = "device_attribute",
        ev: str = "attr",
    ) -> dict[str, object]:
        return {"value": val, "unit": unit, "source": src, "evidence": ev}

    def a(val: object, unit: str) -> dict[str, object]:
        return {"value": val, "unit": unit, "source": "assumption", "evidence": ""}

    return {
        "schema": PROFILE_SCHEMA,
        "core_mhz": a(2000, "MHz"),
        "sms": e(170, "count"),
        "partitions_per_sm": e(4, "count", "fit", "synth-occ"),
        "warp_size": e(32, "threads"),
        "max_threads_per_block": e(1024, "threads"),
        "max_blocks_per_sm": e(24, "count"),
        "max_warps_per_sm": e(48, "count"),
        "regs_per_sm": e(65536, "registers"),
        "max_regs_per_thread": a(255, "registers"),
        "reg_alloc_unit": e(256, "registers", "fit", "synth-occ"),
        "smem_per_sm": e(102400, "bytes"),
        "smem_per_block_optin": e(101376, "bytes"),
        "smem_reserved_per_block": e(1024, "bytes"),
        "smem_alloc_unit": e(128, "bytes", "fit", "synth-occ"),
        "barriers_per_cta": a(16, "count"),
        "grid_launch_cycles": a(0, "cycles"),
        "cta_launch_cycles": a(0, "cycles"),
        "cta_dispatch_q16": a(65536, "q16_cycles"),
        "issue_per_partition": a(1, "count"),
        "barrier_release_cycles": a(0, "cycles"),
        "barrier_cycles_per_warp": a(0, "cycles"),
        "graph_launch_cycles": a(0, "cycles"),
        "arbitration": a("oldest", "policy"),
        "units": a(
            {"fma": {"scope": "partition", "count": 1, "interval": 1, "latency": 4}},
            "table",
        ),
        "l2_mhz": a(2500, "MHz"),
        "dram_mhz": a(14000, "MHz"),
        "l2_partitions": a(128, "count"),
        "l2_sets": a(256, "count"),
        "l2_ways": a(24, "count"),
        "l2_mshrs": a(32, "count"),
        "l2_merge_limit": a(32, "count"),
        "l2_lookup_queue": a(8, "count"),
        "l2_hash": a("xor7", "policy"),
        "dram_channels": a(16, "count"),
        "rop_cycles": a(10, "cycles"),
        "return_cycles": a(10, "cycles"),
        "dram_latency_q16": a(200 * 65536, "q16_cycles"),
        "dram_service_q16": a(2 * 65536, "q16_cycles"),
        "sm_sector_q16": a(65536 // 4, "q16_cycles"),
        "sm_line_q16": a(0, "q16_cycles"),
        "sm_queue_sectors": a(32, "count"),
        "l2_writeback_entries": a(32, "count"),
        "dram_banks": a(16, "count"),
        "dram_row_bytes": a(2048, "bytes"),
        "dram_row_miss_q16": a(0, "q16_cycles"),
        "dram_row_window": a(0, "count"),
    }


def _roster_entry(
    cid: str,
    probe: str,
    subprobe: str,
    role: str,
    params: dict[str, object],
    metric: str,
    unit: str,
    targets: list[str] | None = None,
) -> dict[str, object]:
    return {
        "config_id": cid,
        "probe": probe,
        "subprobe": subprobe,
        "role": role,
        "params": params,
        "target_parameters": targets or ["core_mhz"],
        "metric": metric,
        "unit": unit,
    }


def _summary_entry(
    r_entry: dict[str, object],
    median: float,
    *,
    mad: float = 0.0,
    registers: int = 20,
    local_bytes: int = 0,
    distinct_sms: int = 170,
) -> dict[str, object]:
    return {
        "config_id": r_entry["config_id"],
        "probe": r_entry["probe"],
        "subprobe": r_entry["subprobe"],
        "role": r_entry["role"],
        "params": r_entry["params"],
        "target_parameters": r_entry["target_parameters"],
        "metric": r_entry["metric"],
        "unit": r_entry["unit"],
        "n": 11,
        "median": median,
        "mad": mad,
        "min": median,
        "max": median,
        "aux_mhz_median": 2000.0,
        "aux_mhz_mad": 0.0,
        "registers": registers,
        "local_bytes": local_bytes,
        "distinct_sms": distinct_sms,
    }


def _synth_v3_profile(adm_path: Path) -> dict[str, object]:
    prof = common.base_profile(adm_path)
    prof["core_mhz"]["value"] = 2000
    prof["graph_launch_cycles"]["value"] = 500
    prof["grid_launch_cycles"]["value"] = 871
    prof["cta_launch_cycles"]["value"] = 128
    prof["cta_dispatch_q16"]["value"] = 65536
    prof["issue_per_partition"]["value"] = 1
    prof["barrier_release_cycles"]["value"] = 9
    prof["barrier_cycles_per_warp"]["value"] = 2
    prof["arbitration"]["value"] = "round_robin"
    prof["units"]["value"] = {
        "branch": {"scope": "partition", "count": 1, "interval": 1, "latency": 11},
        "fma": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
        "imad": {"scope": "partition", "count": 1, "interval": 2, "latency": 4},
        "lsu": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
        "sfu": {"scope": "partition", "count": 1, "interval": 8, "latency": 18},
        "tensor_bf16": {"scope": "partition", "count": 1, "interval": 32, "latency": 35},
        "tensor_fp8": {"scope": "partition", "count": 1, "interval": 32, "latency": 35},
        "timer": {"scope": "partition", "count": 1, "interval": 1, "latency": 20},
        "uniform": {"scope": "partition", "count": 1, "interval": 2, "latency": 4},
    }
    validate_profile(prof)
    return prof


def _build_synthetic_suite(
    root: Path,
    *,
    barrier_1_val: float = 12.34375,
    barrier_4_val: float = 18.34375,
    barrier_32_val: float = 75.4375,
    split_mixed_run: bool = False,
) -> tuple[Path, Path, Path, Path | None]:
    """Write synthetic roster, primary summary, admission profile, and optional mixed override run."""
    root.mkdir(parents=True, exist_ok=True)
    adm_path = root / "admission.json"
    common.write_json(adm_path, _make_admission_profile(), overwrite=True)
    gt_prof = _synth_v3_profile(adm_path)

    roster_entries = [
        _roster_entry("clock_single_cta_compute", "clock", "single_cta_compute", "calibration", {"blocks": 1, "threads": 256, "duration_s": 1}, "sustained_sm_mhz", "MHz"),
        _roster_entry("clock_full_sm_compute", "clock", "full_sm_compute", "calibration", {"blocks": 170, "threads": 256, "duration_s": 1}, "sustained_sm_mhz", "MHz"),
        _roster_entry("clock_full_sm_memory", "clock", "full_sm_memory", "calibration", {"blocks": 170, "threads": 256, "duration_s": 1}, "sustained_sm_mhz", "MHz"),
        _roster_entry("lat_FFMA", "units", "dep_latency", "calibration", {"unit": "FFMA", "blocks": 1, "warps": 1, "chains": 1, "ops": 2048}, "cycles_per_op", "cycles"),
        _roster_entry("lat_IMAD", "units", "dep_latency", "calibration", {"unit": "IMAD", "blocks": 1, "warps": 1, "chains": 1, "ops": 2048}, "cycles_per_op", "cycles"),
        _roster_entry("lat_MUFU_SIN", "units", "dep_latency", "calibration", {"unit": "MUFU_SIN", "blocks": 1, "warps": 1, "chains": 1, "ops": 2048}, "cycles_per_op", "cycles"),
        _roster_entry("lat_HMMA_BF16_acc", "units", "dep_latency", "calibration", {"unit": "HMMA_BF16_acc", "blocks": 1, "warps": 1, "chains": 1, "ops": 2048}, "cycles_per_op", "cycles"),
        _roster_entry("lat_MMA_FP8_acc", "units", "dep_latency", "calibration", {"unit": "MMA_FP8_acc", "blocks": 1, "warps": 1, "chains": 1, "ops": 2048}, "cycles_per_op", "cycles"),
        _roster_entry("lat_HMMA_BF16_op", "units", "dep_latency", "calibration", {"unit": "HMMA_BF16_op", "blocks": 1, "warps": 1, "chains": 1, "ops": 2048}, "cycles_per_op", "cycles"),
        # Throughput pairs for each unit (w1_c1, w1_c4, w4_c4, w8_c4, w16_c4) using 2 CTAs for fast tests
        _roster_entry("tput_FFMA_w1_c1", "units", "indep_throughput", "calibration", {"unit": "FFMA", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 1, "chains": 1, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_FFMA_w1_c4", "units", "indep_throughput", "calibration", {"unit": "FFMA", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 1, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_FFMA_w4_c4", "units", "indep_throughput", "calibration", {"unit": "FFMA", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 4, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_FFMA_w8_c4", "units", "indep_throughput", "calibration", {"unit": "FFMA", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 8, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_FFMA_w16_c4", "units", "indep_throughput", "calibration", {"unit": "FFMA", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 16, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_IMAD_w1_c1", "units", "indep_throughput", "calibration", {"unit": "IMAD", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 1, "chains": 1, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_IMAD_w1_c4", "units", "indep_throughput", "calibration", {"unit": "IMAD", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 1, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_IMAD_w4_c4", "units", "indep_throughput", "calibration", {"unit": "IMAD", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 4, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_IMAD_w16_c4", "units", "indep_throughput", "calibration", {"unit": "IMAD", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 16, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_MUFU_SIN_w1_c1", "units", "indep_throughput", "calibration", {"unit": "MUFU_SIN", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 1, "chains": 1, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_MUFU_SIN_w1_c4", "units", "indep_throughput", "calibration", {"unit": "MUFU_SIN", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 1, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_MUFU_SIN_w4_c4", "units", "indep_throughput", "calibration", {"unit": "MUFU_SIN", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 4, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_MUFU_SIN_w16_c4", "units", "indep_throughput", "calibration", {"unit": "MUFU_SIN", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 16, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_HMMA_BF16_w1_c1", "units", "indep_throughput", "calibration", {"unit": "HMMA_BF16", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 1, "chains": 1, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_HMMA_BF16_w1_c4", "units", "indep_throughput", "calibration", {"unit": "HMMA_BF16", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 1, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_HMMA_BF16_w4_c4", "units", "indep_throughput", "calibration", {"unit": "HMMA_BF16", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 4, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_HMMA_BF16_w16_c4", "units", "indep_throughput", "calibration", {"unit": "HMMA_BF16", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 16, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        # Spilled HMMA config must be detected as unmirrorable (local_bytes > 0).
        _roster_entry("tput_HMMA_BF16_w48_c8", "units", "indep_throughput", "calibration", {"unit": "HMMA_BF16", "blocks": 2, "ctas_per_sm": 2, "warps_per_sm": 48, "chains": 8, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_MMA_FP8_w1_c1", "units", "indep_throughput", "calibration", {"unit": "MMA_FP8", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 1, "chains": 1, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_MMA_FP8_w1_c4", "units", "indep_throughput", "calibration", {"unit": "MMA_FP8", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 1, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_MMA_FP8_w4_c4", "units", "indep_throughput", "calibration", {"unit": "MMA_FP8", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 4, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("tput_MMA_FP8_w16_c4", "units", "indep_throughput", "calibration", {"unit": "MMA_FP8", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 16, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        # Mixed pairs (interleave_1_1, interleave_4_1, split_warps)
        _roster_entry("mix_FFMA_MUFU_SIN_interleave_1_1_w16", "units", "mixed_pairs", "calibration", {"pair": "FFMA_MUFU_SIN", "mode": "interleave_1_1", "blocks": 2, "warps_per_sm": 16, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("mix_FFMA_MUFU_SIN_interleave_4_1_w16", "units", "mixed_pairs", "calibration", {"pair": "FFMA_MUFU_SIN", "mode": "interleave_4_1", "blocks": 2, "warps_per_sm": 16, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("mix_FFMA_HMMA_BF16_interleave_1_1_w16", "units", "mixed_pairs", "calibration", {"pair": "FFMA_HMMA_BF16", "mode": "interleave_1_1", "blocks": 2, "warps_per_sm": 16, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("mix_FFMA_HMMA_BF16_interleave_4_1_w16", "units", "mixed_pairs", "calibration", {"pair": "FFMA_HMMA_BF16", "mode": "interleave_4_1", "blocks": 2, "warps_per_sm": 16, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("mix_FFMA_MUFU_SIN_split_warps_w4", "units", "mixed_pairs", "calibration", {"pair": "FFMA_MUFU_SIN", "mode": "split_warps", "blocks": 2, "warps_per_sm": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("mix_FFMA_HMMA_BF16_split_warps_w4", "units", "mixed_pairs", "calibration", {"pair": "FFMA_HMMA_BF16", "mode": "split_warps", "blocks": 2, "warps_per_sm": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("arb_intra_mufu", "units", "arbitration", "calibration", {"mode": "intra_cta", "unit": "MUFU_SIN", "blocks": 2, "warps_per_cta": 8, "ops": 4096}, "slow_to_fast_warp_ratio", "ratio"),
        _roster_entry("graph_c1_t32_n1", "launch", "grid_graph", "calibration", {"ctas": 1, "threads": 32, "chain_len": 1}, "total_us", "us"),
        _roster_entry("graph_c1_t32_n32", "launch", "grid_graph", "calibration", {"ctas": 1, "threads": 32, "chain_len": 32}, "total_us", "us"),
        _roster_entry("graph_c170_t256_n1", "launch", "grid_graph", "calibration", {"ctas": 170, "threads": 256, "chain_len": 1}, "total_us", "us"),
        _roster_entry("graph_c170_t256_n32", "launch", "grid_graph", "calibration", {"ctas": 170, "threads": 256, "chain_len": 32}, "total_us", "us"),
        _roster_entry("dispatch_c1360_t32", "launch", "cta_dispatch", "calibration", {"ctas": 1360, "threads": 32, "stamp_limit": 2720}, "elapsed_us_and_stagger", "us"),
        _roster_entry("dispatch_c5440_t32", "launch", "cta_dispatch", "calibration", {"ctas": 5440, "threads": 32, "stamp_limit": 2720}, "elapsed_us_and_stagger", "us"),
        _roster_entry("barrier_b1_w1", "launch", "barrier_release", "calibration", {"blocks": 1, "warps": 1, "joins": 4096}, "cycles_per_join", "cycles"),
        _roster_entry("barrier_b1_w4", "launch", "barrier_release", "calibration", {"blocks": 1, "warps": 4, "joins": 4096}, "cycles_per_join", "cycles"),
        _roster_entry("barrier_b1_w32", "launch", "barrier_release", "calibration", {"blocks": 1, "warps": 32, "joins": 4096}, "cycles_per_join", "cycles"),
        # Held-out rows
        _roster_entry("tput_FFMA_w3_c4", "units", "indep_throughput", "held_out", {"unit": "FFMA", "blocks": 2, "ctas_per_sm": 1, "warps_per_sm": 3, "chains": 4, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("mix_FFMA_MUFU_SIN_split_warps_w8", "units", "mixed_pairs", "held_out", {"pair": "FFMA_MUFU_SIN", "mode": "split_warps", "blocks": 2, "warps_per_sm": 8, "rounds": 512}, "cycles_per_round", "cycles"),
        _roster_entry("graph_c1_t32_n16", "launch", "grid_graph", "held_out", {"ctas": 1, "threads": 32, "chain_len": 16}, "total_us", "us"),
    ]

    roster_doc = {
        "schema": "andante.sm120.service-probe-roster.v1",
        "description": "synthetic v3 test roster",
        "counts": {
            "total": len(roster_entries),
            "calibration": sum(1 for e in roster_entries if e["role"] == "calibration"),
            "held_out": sum(1 for e in roster_entries if e["role"] == "held_out"),
        },
        "entries": roster_entries,
    }
    roster_path = root / "roster.json"
    common.write_json(roster_path, roster_doc, overwrite=True)
    roster_sha = common.sha256_file(roster_path)

    # Evaluate exact ground-truth engine predictions for every mirrorable row.
    meas_map: dict[str, float] = {
        "clock_single_cta_compute": 2000.0,
        "clock_full_sm_compute": 1990.0,
        "clock_full_sm_memory": 2000.0,
        "lat_HMMA_BF16_op": 43.0,
        "tput_HMMA_BF16_w48_c8": 9999.0,
        "arb_intra_mufu": 1.0005,
    }
    for r in roster_entries:
        cid = str(r["config_id"])
        if cid in meas_map:
            continue
        row_for_pred = dict(r)
        row_for_pred["registers"] = 40 if r["subprobe"] == "mixed_pairs" else 20
        row_for_pred["local_bytes"] = 0
        m = mirror_compute.build_compute_mirror(row_for_pred, gt_prof)
        meas_map[cid] = float(mirror_compute.predict_mirror(m, gt_prof)["predicted"])

    meas_map["barrier_b1_w1"] = barrier_1_val
    meas_map["barrier_b1_w4"] = barrier_4_val
    meas_map["barrier_b1_w32"] = barrier_32_val

    aux_metrics = [
        {
            "config_id": "dispatch_c1360_t32",
            "metric": "cta_stamp_body_cycles",
            "unit": "cycles",
            "n": 11,
            "median": 60.0,
            "mad": 0.0,
        },
        {
            "config_id": "dispatch_c5440_t32",
            "metric": "cta_stamp_body_cycles",
            "unit": "cycles",
            "n": 11,
            "median": 60.0,
            "mad": 0.0,
        },
    ]

    primary_entries = []
    for r in roster_entries:
        cid = str(r["config_id"])
        is_spilled = cid == "tput_HMMA_BF16_w48_c8"
        is_mixed = r["subprobe"] == "mixed_pairs"
        val = 1.0e6 if (split_mixed_run and is_mixed) else meas_map[cid]
        regs = 24 if (split_mixed_run and is_mixed) else (40 if is_mixed else 20)
        primary_entries.append(
            _summary_entry(
                r,
                val,
                registers=regs,
                local_bytes=32 if is_spilled else 0,
            )
        )

    run_dir = root / "synth-run"
    run_dir.mkdir(parents=True, exist_ok=True)
    common.write_json(
        run_dir / "summary.json",
        {
            "schema": common.SUMMARY_SCHEMA,
            "roster_sha256": roster_sha,
            "coverage": {
                "expected": len(roster_entries),
                "matched": len(roster_entries),
                "missing": 0,
            },
            "clock_regime": {"device_clock_mhz": {}, "nvsmi": {"present": False}},
            "entries": primary_entries,
            "auxiliary_metrics": aux_metrics,
        },
        overwrite=True,
    )

    mixed_dir: Path | None = None
    if split_mixed_run:
        mixed_entries = []
        for r in roster_entries:
            if r["subprobe"] != "mixed_pairs":
                continue
            cid = str(r["config_id"])
            mixed_entries.append(
                _summary_entry(r, meas_map[cid], registers=40, local_bytes=0)
            )
        mixed_dir = root / "synth-run-mixed"
        mixed_dir.mkdir(parents=True, exist_ok=True)
        common.write_json(
            mixed_dir / "summary.json",
            {
                "schema": common.SUMMARY_SCHEMA,
                "roster_sha256": roster_sha,
                "coverage": {
                    "expected": len(mixed_entries),
                    "matched": len(mixed_entries),
                    "missing": 0,
                },
                "clock_regime": {"device_clock_mhz": {}, "nvsmi": {"present": False}},
                "entries": mixed_entries,
                "auxiliary_metrics": [],
            },
            overwrite=True,
        )

    return run_dir, roster_path, adm_path, mixed_dir


class TestCalibrationSuite(unittest.TestCase):
    def test_base_profile_upgrades_v1_and_v3(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            v3_adm = _make_admission_profile()
            v3_path = root / "adm_v3.json"
            common.write_json(v3_path, v3_adm)
            p_from_v3 = common.base_profile(v3_path)
            self.assertEqual(p_from_v3["schema"], PROFILE_SCHEMA)
            self.assertEqual(p_from_v3["sms"]["source"], "device_attribute")
            self.assertEqual(p_from_v3["barrier_cycles_per_warp"]["source"], "assumption")
            self.assertEqual(p_from_v3["graph_launch_cycles"]["source"], "assumption")

            # Also accept legacy v1 admission JSON without v3-only placeholders.
            v1_adm = {
                k: v
                for k, v in v3_adm.items()
                if k in common.ADMISSION_ENTRY_NAMES or k in ("schema", "core_mhz", "barriers_per_cta")
            }
            v1_adm["schema"] = "andante.sm120.profile.v1"
            v1_path = root / "adm_v1.json"
            common.write_json(v1_path, v1_adm)
            p_from_v1 = common.base_profile(v1_path)
            self.assertEqual(p_from_v1["schema"], PROFILE_SCHEMA)
            self.assertIn("uniform", p_from_v1["units"]["value"])
            self.assertIn("branch", p_from_v1["units"]["value"])
            self.assertIn("timer", p_from_v1["units"]["value"])

    def test_split_guard_and_assert_calibration(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir, roster_path, _, mixed_dir = _build_synthetic_suite(
                root, split_mixed_run=True
            )
            assert mixed_dir is not None

            cal = common.rows(
                run_dir, "calibration", roster_path=roster_path, mixed_run_dir=mixed_dir
            )
            self.assertTrue(all(r["split"] == "calibration" for r in cal))
            common.assert_calibration(cal[0])
            mix_cal = next(r for r in cal if r["subprobe"] == "mixed_pairs")
            self.assertEqual(mix_cal["run_id"], mixed_dir.name)
            self.assertLess(mix_cal["median"], 1000.0)

            # Held-out raises without freeze_path or when freeze.json is missing/invalid.
            with self.assertRaises(common.SplitGuardError):
                common.rows(
                    run_dir, "held_out", roster_path=roster_path, mixed_run_dir=mixed_dir
                )
            with self.assertRaises(common.SplitGuardError):
                common.rows(
                    run_dir,
                    "held_out",
                    freeze_path=root / "nonexistent_freeze.json",
                    roster_path=roster_path,
                    mixed_run_dir=mixed_dir,
                )

            bad_freeze = root / "bad_freeze.json"
            common.write_json(bad_freeze, {"schema": "wrong", "profile_sha256": "0" * 64})
            with self.assertRaises(common.SplitGuardError):
                common.rows(
                    run_dir,
                    "held_out",
                    freeze_path=bad_freeze,
                    roster_path=roster_path,
                    mixed_run_dir=mixed_dir,
                )

            good_freeze = root / "freeze.json"
            common.write_json(
                good_freeze,
                {"schema": common.FREEZE_SCHEMA, "profile_sha256": "a" * 64},
            )
            held = common.rows(
                run_dir,
                "held_out",
                freeze_path=good_freeze,
                roster_path=roster_path,
                mixed_run_dir=mixed_dir,
            )
            self.assertEqual(len(held), 3)
            with self.assertRaises(common.SplitGuardError):
                common.assert_calibration(held[0])

            # Real roster held-out ID disguised as calibration must still be rejected.
            tampered = {"config_id": "lat_MUFU_EX2", "split": "calibration", "role": "calibration"}
            with self.assertRaises(common.SplitGuardError):
                common.assert_calibration(tampered)

    def test_compare_and_mape_arithmetic(self) -> None:
        row = {"config_id": "probe_a", "probe": "units", "subprobe": "dep_latency", "role": "calibration"}
        r1 = common.compare(row, "cycles_per_op", "cycles", 10.0, 0.1, 11.0)
        r2 = common.compare(row, "cycles_per_op", "cycles", 20.0, 0.2, 16.0)
        self.assertAlmostEqual(r1["residual"], 1.0)
        self.assertAlmostEqual(r1["signed_rel_error"], 0.10)
        self.assertAlmostEqual(r2["signed_rel_error"], -0.20)
        self.assertAlmostEqual(common.mape([r1, r2]), 15.0)
        self.assertAlmostEqual(common.max_abs_error_pct([r1, r2]), 20.0)
        with self.assertRaises(ValueError):
            common.compare(row, "cycles_per_op", "cycles", 0.0, 0.0, 1.0)

    def test_mirror_plans_validate_lower_and_slope_arithmetic(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            adm_path = root / "admission.json"
            common.write_json(adm_path, _make_admission_profile(), overwrite=True)
            prof = _synth_v3_profile(adm_path)

            # Unsupported cases
            self.assertEqual(
                mirror_compute.build_compute_mirror(
                    {"config_id": "clock_x", "probe": "clock", "subprobe": "single_cta_compute", "metric": "sustained_sm_mhz", "unit": "MHz", "params": {}}
                )["status"],
                "unsupported",
            )
            self.assertEqual(
                mirror_compute.build_compute_mirror(
                    {"config_id": "lat_HMMA_BF16_op", "probe": "units", "subprobe": "dep_latency", "metric": "cycles_per_op", "unit": "cycles", "params": {"unit": "HMMA_BF16_op", "blocks": 1, "warps": 1, "ops": 2048}}
                )["status"],
                "unsupported",
            )
            self.assertEqual(
                mirror_compute.build_compute_mirror(
                    {"config_id": "arb_intra_ffma", "probe": "units", "subprobe": "arbitration", "metric": "slow_to_fast_warp_ratio", "unit": "ratio", "params": {}}
                )["status"],
                "unsupported",
            )

            # Spilled kernel (local_bytes > 0) must be rejected as unmirrorable.
            spilled = mirror_compute.build_compute_mirror(
                {"config_id": "tput_HMMA_BF16_w48_c8", "probe": "units", "subprobe": "indep_throughput", "metric": "cycles_per_round", "unit": "cycles", "local_bytes": 32, "params": {"unit": "HMMA_BF16", "blocks": 340, "ctas_per_sm": 2, "warps_per_sm": 48, "chains": 8, "rounds": 512}}
            )
            self.assertEqual(spilled["status"], "unmirrorable")
            self.assertEqual(spilled["unsupported_op"], "local_memory_spill")

            # dep_latency (MUFU_EX2 -> sfu + fma, graph_launch=False, SASS control ops)
            dep_m = mirror_compute.build_compute_mirror(
                {"config_id": "lat_MUFU_EX2", "probe": "units", "subprobe": "dep_latency", "metric": "cycles_per_op", "unit": "cycles", "registers": 19, "params": {"unit": "MUFU_EX2", "blocks": 1, "warps": 1, "chains": 1, "ops": 2048}},
                prof,
            )
            self.assertEqual(dep_m["status"], "ok")
            for p in dep_m["plans"]:
                self.assertEqual(p["schema"], PLAN_SCHEMA)
                self.assertFalse(p["interval"]["graph_launch"])
                validate_plan(p, prof)
                lower_to_plan(p, prof)
            self.assertGreaterEqual(mirror_compute.predict_mirror(dep_m, prof)["predicted"], 22.0)

            # Barrier release scales with barrier_release_cycles + barrier_cycles_per_warp * warps.
            bar_w1 = mirror_compute.build_compute_mirror(
                {"config_id": "barrier_b1_w1", "probe": "launch", "subprobe": "barrier_release", "metric": "cycles_per_join", "unit": "cycles", "registers": 14, "params": {"blocks": 1, "warps": 1, "joins": 4096}},
                prof,
            )
            bar_w4 = mirror_compute.build_compute_mirror(
                {"config_id": "barrier_b1_w4", "probe": "launch", "subprobe": "barrier_release", "metric": "cycles_per_join", "unit": "cycles", "registers": 14, "params": {"blocks": 1, "warps": 4, "joins": 4096}},
                prof,
            )
            for p in bar_w4["plans"]:
                self.assertFalse(p["interval"]["graph_launch"])
                validate_plan(p, prof)
                lower_to_plan(p, prof)
            p_w1 = mirror_compute.predict_mirror(bar_w1, prof)["predicted"]
            p_w4 = mirror_compute.predict_mirror(bar_w4, prof)["predicted"]
            self.assertAlmostEqual(p_w4 - p_w1, 6.0)

            # grid_graph charges graph_launch_cycles once + per-node launch cycles.
            graph_m = mirror_compute.build_compute_mirror(
                {"config_id": "graph_c1_t32_n4", "probe": "launch", "subprobe": "grid_graph", "metric": "total_us", "unit": "us", "registers": 4, "params": {"ctas": 1, "threads": 32, "chain_len": 4}},
                prof,
            )
            self.assertTrue(graph_m["plans"][0]["interval"]["graph_launch"])
            validate_plan(graph_m["plans"][0], prof)
            lower_to_plan(graph_m["plans"][0], prof)
            # 500 + 4 * (871 + 128 + 1) = 4500 cycles = 2.25 us at 2000 MHz
            self.assertAlmostEqual(mirror_compute.predict_mirror(graph_m, prof)["predicted"], 2.25)

            # cta_dispatch uses graph_launch=True, timer reads, and a partial 1-lane 4B store.
            disp_m = mirror_compute.build_compute_mirror(
                {"config_id": "dispatch_c1360_t32", "probe": "launch", "subprobe": "cta_dispatch", "metric": "elapsed_us_and_stagger", "unit": "us", "registers": 18, "params": {"ctas": 1360, "threads": 32, "stamp_limit": 2720}},
                prof,
            )
            disp_plan = disp_m["plans"][0]
            self.assertTrue(disp_plan["interval"]["graph_launch"])
            role0_ops = disp_plan["templates"]["dispatch_cta"]["roles"][0]["program"]
            store_ops = [op for op in role0_ops if op["op"] == "store"]
            self.assertEqual(len(store_ops), 1)
            self.assertEqual(store_ops[0]["lanes"], 1)
            self.assertEqual(store_ops[0]["bytes"], 4)
            validate_plan(disp_plan, prof)
            lower_to_plan(disp_plan, prof)
            self.assertGreater(mirror_compute.predict_mirror(disp_m, prof)["predicted"], 1.0)

            # mixed_pairs modes validate and lower cleanly.
            for mode in ("interleave_1_1", "interleave_4_1", "split_warps"):
                mix_m = mirror_compute.build_compute_mirror(
                    {"config_id": f"mix_{mode}", "probe": "units", "subprobe": "mixed_pairs", "metric": "cycles_per_round", "unit": "cycles", "registers": 40, "params": {"pair": "FFMA_MUFU_SIN", "mode": mode, "blocks": 2, "warps_per_sm": 8, "rounds": 512}},
                    prof,
                )
                for p in mix_m["plans"]:
                    self.assertFalse(p["interval"]["graph_launch"])
                    validate_plan(p, prof)
                    lower_to_plan(p, prof)

    def test_fit_assemble_gate_and_blind_evaluate(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Failing compute subset MAPE (>10%) blocks freeze; --report-only skips freeze.
            run_fail, roster_fail, adm_fail, _ = _build_synthetic_suite(
                root / "fail",
                barrier_1_val=0.1,
                barrier_4_val=50.0,
                barrier_32_val=50.0,
                split_mixed_run=False,
            )
            old_roster = common.ROSTER_PATH
            common.ROSTER_PATH = roster_fail
            try:
                fail_out = root / "fail_out"
                fit_res = fit_compute.fit_compute(
                    run_fail, adm_fail, out_dir=fail_out, overwrite=True
                )
                self.assertEqual(fit_res["fit"]["entries"]["core_mhz"]["value"], 2000)

                mem_fit_path = fail_out / "fit_memory.json"
                common.write_json(
                    mem_fit_path,
                    {
                        "schema": common.FIT_SCHEMA,
                        "domain": "memory",
                        "run_id": run_fail.name,
                        "entries": {
                            "units.lsu": {
                                "value": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
                                "unit": "table",
                                "source": "assumption",
                                "evidence": "",
                            }
                        },
                        "sweeps": [],
                    },
                )
                with self.assertRaises(common.CalibrationError):
                    assemble.run_assemble(
                        run_fail,
                        adm_fail,
                        fail_out / "fit_compute.json",
                        memory_fit_path=mem_fit_path,
                        out_dir=fail_out / "asm_blocked",
                    )
                self.assertFalse((fail_out / "asm_blocked" / "freeze.json").exists())

                rep_res = assemble.run_assemble(
                    run_fail,
                    adm_fail,
                    fail_out / "fit_compute.json",
                    memory_fit_path=mem_fit_path,
                    out_dir=fail_out / "asm_report_only",
                    report_only=True,
                )
                self.assertFalse(rep_res["report"]["gate_passed"])
                self.assertGreater(rep_res["report"]["compute_mape_pct"], 10.0)
                self.assertGreater(rep_res["report"]["outlier_count_over_20pct"], 0)
                self.assertIsNone(rep_res["freeze"])
                self.assertTrue((fail_out / "asm_report_only" / "profile-rtx5090.json").is_file())
            finally:
                common.ROSTER_PATH = old_roster

            # 1b. Single-point >20% outlier does NOT block freeze when overall/subset MAPEs <= 10%,
            # and must be recorded with its implicated mechanism in report and freeze.json.
            run_out, roster_out, adm_out, _ = _build_synthetic_suite(
                root / "outlier_ok",
                barrier_1_val=12.34375,
                barrier_4_val=36.0,
                barrier_32_val=75.4375,
                split_mixed_run=False,
            )
            common.ROSTER_PATH = roster_out
            try:
                out_dir = root / "outlier_ok_res"
                fit_compute.fit_compute(run_out, adm_out, out_dir=out_dir, overwrite=True)
                mem_fit_out = out_dir / "fit_memory.json"
                common.write_json(
                    mem_fit_out,
                    {
                        "schema": common.FIT_SCHEMA,
                        "domain": "memory",
                        "run_id": run_out.name,
                        "entries": {
                            "units.lsu": {
                                "value": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
                                "unit": "table",
                                "source": "assumption",
                                "evidence": "",
                            }
                        },
                        "sweeps": [],
                    },
                )
                asm_outlier = assemble.run_assemble(
                    run_out,
                    adm_out,
                    out_dir / "fit_compute.json",
                    memory_fit_path=mem_fit_out,
                    out_dir=out_dir / "frozen",
                    overwrite=True,
                )
                self.assertTrue(asm_outlier["report"]["gate_passed"])
                self.assertLessEqual(asm_outlier["report"]["overall_mape_pct"], 10.0)
                self.assertLessEqual(asm_outlier["report"]["compute_mape_pct"], 10.0)
                self.assertEqual(asm_outlier["report"]["outlier_count_over_20pct"], 1)
                outlier = asm_outlier["report"]["outliers_over_20pct"][0]
                self.assertEqual(outlier["config_id"], "barrier_b1_w4")
                self.assertTrue(outlier["implicated_mechanism"])
                self.assertEqual(
                    asm_outlier["freeze"]["calibration_gate"]["outliers_over_20pct"],
                    asm_outlier["report"]["outliers_over_20pct"],
                )
            finally:
                common.ROSTER_PATH = old_roster

            # 2. Passing synthetic v3 calibration with separate mixed override run ->
            # freeze (with probe_summaries), blind predict, tampered mixed detection, single join.
            run_ok, roster_ok, adm_ok, mixed_ok = _build_synthetic_suite(
                root / "ok",
                split_mixed_run=True,
            )
            assert mixed_ok is not None
            common.ROSTER_PATH = roster_ok
            try:
                ok_out = root / "ok_out"
                fit_res = fit_compute.fit_compute(
                    run_ok,
                    adm_ok,
                    mixed_run_dir=mixed_ok,
                    out_dir=ok_out,
                    overwrite=True,
                )
                # Spilled w48_c8 must be recorded under unmirrorable, not residual records.
                self.assertEqual(fit_res["residuals"]["unmirrorable_count"], 1)
                self.assertEqual(
                    fit_res["residuals"]["unmirrorable"][0]["config_id"],
                    "tput_HMMA_BF16_w48_c8",
                )
                self.assertEqual(fit_res["fit"]["entries"]["barrier_cycles_per_warp"]["value"], 2)
                self.assertEqual(fit_res["fit"]["entries"]["units"]["value"]["timer"]["latency"], 20)

                # Poisoned held-out rows must never affect fit_compute!
                sum_doc = common.read_json(run_ok / "summary.json")
                sum_poison = copy.deepcopy(sum_doc)
                for e in sum_poison["entries"]:
                    if e["role"] == "held_out":
                        e["median"] = 1e9
                run_poison = root / "poison" / run_ok.name
                run_poison.mkdir(parents=True)
                common.write_json(run_poison / "summary.json", sum_poison, overwrite=True)
                fit_poison = fit_compute.fit_compute(
                    run_poison, adm_ok, mixed_run_dir=mixed_ok, jobs=1
                )
                self.assertEqual(fit_res["fit"]["entries"], fit_poison["fit"]["entries"])
                self.assertEqual(
                    fit_res["residuals"]["records"],
                    fit_poison["residuals"]["records"],
                )
                self.assertEqual(fit_res["fit"]["sweeps"], fit_poison["fit"]["sweeps"])

                mem_fit_path = ok_out / "fit_memory.json"
                common.write_json(
                    mem_fit_path,
                    {
                        "schema": common.FIT_SCHEMA,
                        "domain": "memory",
                        "run_id": run_ok.name,
                        "entries": {
                            "units.lsu": {
                                "value": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
                                "unit": "table",
                                "source": "fit",
                                "evidence": "synth_lsu in synth-run",
                            }
                        },
                        "sweeps": [],
                    },
                )

                asm_dir = ok_out / "frozen"
                asm_res = assemble.run_assemble(
                    run_ok,
                    adm_ok,
                    ok_out / "fit_compute.json",
                    mixed_run_dir=mixed_ok,
                    memory_fit_path=mem_fit_path,
                    out_dir=asm_dir,
                    overwrite=True,
                    jobs=4,
                )
                asm_seq = assemble.run_assemble(
                    run_ok,
                    adm_ok,
                    ok_out / "fit_compute.json",
                    mixed_run_dir=mixed_ok,
                    memory_fit_path=mem_fit_path,
                    out_dir=ok_out / "frozen_seq",
                    overwrite=True,
                    jobs=1,
                )
                self.assertEqual(asm_res["report"]["records"], asm_seq["report"]["records"])
                self.assertEqual(
                    asm_res["freeze"]["profile_sha256"],
                    asm_seq["freeze"]["profile_sha256"],
                )
                self.assertTrue(asm_res["report"]["gate_passed"])
                self.assertIsNotNone(asm_res["freeze"])
                freeze = asm_res["freeze"]
                assert freeze is not None
                self.assertIn("mixed_pairs", freeze["probe_summaries"])
                self.assertEqual(
                    freeze["engine_sha256"],
                    common.sha256_file(ensure_engine_binary()),
                )

                prof_loaded = validate_profile(common.read_json(asm_dir / "profile-rtx5090.json"))
                self.assertEqual(prof_loaded.raw["schema"], PROFILE_SCHEMA)
                self.assertEqual(prof_loaded.sms, 170)
                self.assertEqual(prof_loaded.raw["sms"]["source"], "device_attribute")
                self.assertEqual(prof_loaded.arbitration, "round_robin")
                self.assertEqual(prof_loaded.barrier_cycles_per_warp, 2)

                # Tampering with mixed override summary after freeze must be caught.
                tampered_mixed = root / "tampered_mixed"
                tampered_mixed.mkdir(parents=True)
                m_doc = common.read_json(mixed_ok / "summary.json")
                m_doc["entries"][0]["median"] = 12345.0
                common.write_json(tampered_mixed / "summary.json", m_doc, overwrite=True)
                with self.assertRaises(common.SplitGuardError):
                    evaluate.predict_blind(
                        run_ok,
                        asm_dir / "profile-rtx5090.json",
                        asm_dir / "freeze.json",
                        mixed_run_dir=tampered_mixed,
                        out_dir=ok_out / "eval_bad",
                    )

                eval_dir = ok_out / "eval"
                pred_par = evaluate.predict_blind(
                    run_ok,
                    asm_dir / "profile-rtx5090.json",
                    asm_dir / "freeze.json",
                    mixed_run_dir=mixed_ok,
                    out_dir=eval_dir,
                    jobs=4,
                )
                pred_seq = evaluate.predict_blind(
                    run_ok,
                    asm_dir / "profile-rtx5090.json",
                    asm_dir / "freeze.json",
                    mixed_run_dir=mixed_ok,
                    out_dir=ok_out / "eval_seq",
                    jobs=1,
                )
                for p_entry, s_entry in zip(
                    pred_par["predictions"]["entries"],
                    pred_seq["predictions"]["entries"],
                ):
                    self.assertEqual(
                        {k: v for k, v in p_entry.items() if k != "runtime_s"},
                        {k: v for k, v in s_entry.items() if k != "runtime_s"},
                    )
                self.assertTrue((eval_dir / "held_out_predictions.sha256").is_file())
                ev_res = evaluate.join_held_out_once(
                    run_ok,
                    asm_dir / "freeze.json",
                    mixed_run_dir=mixed_ok,
                    out_dir=eval_dir,
                )
                self.assertEqual(ev_res["supported_count"], 3)
                self.assertLess(ev_res["overall_mape_pct"], 2.0)

                # Second join without --overwrite must refuse.
                with self.assertRaises(FileExistsError):
                    evaluate.join_held_out_once(
                        run_ok,
                        asm_dir / "freeze.json",
                        mixed_run_dir=mixed_ok,
                        out_dir=eval_dir,
                    )

                # Custody checks in --join-only and --predict-only must reject
                # mismatched profile_sha256 or missing roster_sha256 / probe_summaries / source_sha256.
                bad_frz_prof = copy.deepcopy(freeze)
                bad_frz_prof["profile_sha256"] = "0" * 64
                bad_frz_prof_p = ok_out / "freeze_bad_prof.json"
                common.write_json(bad_frz_prof_p, bad_frz_prof)
                with self.assertRaises(common.SplitGuardError):
                    evaluate.join_held_out_once(
                        run_ok,
                        bad_frz_prof_p,
                        mixed_run_dir=mixed_ok,
                        out_dir=ok_out / "eval_seq",
                        overwrite=True,
                    )

                for missing_key in ("roster_sha256", "probe_summaries", "source_sha256"):
                    bad_frz = copy.deepcopy(freeze)
                    del bad_frz[missing_key]
                    bad_frz_p = ok_out / f"freeze_no_{missing_key}.json"
                    common.write_json(bad_frz_p, bad_frz)
                    with self.assertRaises(common.SplitGuardError):
                        evaluate.predict_blind(
                            run_ok,
                            asm_dir / "profile-rtx5090.json",
                            bad_frz_p,
                            mixed_run_dir=mixed_ok,
                            out_dir=ok_out / f"eval_pred_no_{missing_key}",
                        )
                    with self.assertRaises(common.SplitGuardError):
                        evaluate.join_held_out_once(
                            run_ok,
                            bad_frz_p,
                            mixed_run_dir=mixed_ok,
                            out_dir=ok_out / "eval_seq",
                            overwrite=True,
                        )

                with self.assertRaises(common.SplitGuardError):
                    evaluate.join_held_out_once(
                        run_ok,
                        asm_dir / "freeze.json",
                        mixed_run_dir=tampered_mixed,
                        out_dir=ok_out / "eval_seq",
                        overwrite=True,
                    )
            finally:
                common.ROSTER_PATH = old_roster

    def test_cta_dispatch_q16_fit_math(self) -> None:
        core_mhz = 2000.0
        # Synthetic dispatch series with fractional 1.3125 cyc/CTA (q16 = 86016)
        disp_rows = [
            {
                "config_id": f"dispatch_c{c}_t{t}",
                "params": {"ctas": c, "threads": t},
                "median": (1500.0 + (c - 1) * 1.3125) / core_mhz,
            }
            for t in (32, 256)
            for c in (1360, 2720, 5440, 10880)
        ]
        q16_val, slope = fit_compute._fit_cta_dispatch_q16_value(disp_rows, core_mhz)
        self.assertAlmostEqual(slope, 1.3125, places=6)
        self.assertEqual(q16_val, 86016)

    def test_memory_subset_mape_gate_blocks_freeze(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir, roster_path, adm_path, _ = _build_synthetic_suite(root, split_mixed_run=False)
            mem_entry = _roster_entry(
                "merge_same_sector_w1",
                "memory",
                "l2_mshr_merge",
                "calibration",
                {"mode": "same_sector", "warps": 1, "blocks": 1, "backing_mib": 256, "rounds": 32},
                "cycles_per_round",
                "cycles",
            )
            roster_doc = common.read_json(roster_path)
            roster_doc["entries"].append(mem_entry)
            roster_doc["counts"]["total"] += 1
            roster_doc["counts"]["calibration"] += 1
            common.write_json(roster_path, roster_doc, overwrite=True)
            roster_sha = common.sha256_file(roster_path)

            sum_doc = common.read_json(run_dir / "summary.json")
            sum_doc["roster_sha256"] = roster_sha
            sum_doc["coverage"]["expected"] += 1
            sum_doc["coverage"]["matched"] += 1
            # Artificial bad measurement on the single memory row -> memory_mape > 10% while overall_mape < 10%.
            sum_doc["entries"].append(_summary_entry(mem_entry, 5000.0))
            common.write_json(run_dir / "summary.json", sum_doc, overwrite=True)

            old_roster = common.ROSTER_PATH
            common.ROSTER_PATH = roster_path
            try:
                out_dir = root / "mem_gate_out"
                fit_compute.fit_compute(run_dir, adm_path, out_dir=out_dir, overwrite=True)
                mem_fit_path = out_dir / "fit_memory.json"
                common.write_json(
                    mem_fit_path,
                    {
                        "schema": common.FIT_SCHEMA,
                        "domain": "memory",
                        "run_id": run_dir.name,
                        "entries": {
                            "units.lsu": {
                                "value": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
                                "unit": "table",
                                "source": "assumption",
                                "evidence": "",
                            }
                        },
                        "sweeps": [],
                    },
                )
                rep = assemble.run_assemble(
                    run_dir,
                    adm_path,
                    out_dir / "fit_compute.json",
                    memory_fit_path=mem_fit_path,
                    out_dir=out_dir / "rep",
                    report_only=True,
                )["report"]
                self.assertLessEqual(rep["overall_mape_pct"], 10.0)
                self.assertLessEqual(rep["compute_mape_pct"], 10.0)
                self.assertGreater(rep["memory_mape_pct"], 10.0)
                self.assertFalse(rep["gate_passed"])

                with self.assertRaises(common.CalibrationError):
                    assemble.run_assemble(
                        run_dir,
                        adm_path,
                        out_dir / "fit_compute.json",
                        memory_fit_path=mem_fit_path,
                        out_dir=out_dir / "blocked",
                    )
            finally:
                common.ROSTER_PATH = old_roster


if __name__ == "__main__":
    unittest.main()

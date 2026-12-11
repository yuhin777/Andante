"""Synthetic unit tests for SM120 memory mirrors, fitting, metric extraction, and split guards.

Uses Python stdlib ``unittest`` and synthetic configurations/profiles; never
reads measured GPU probe data or held-out probe values.
"""

from __future__ import annotations

import copy
import json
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
import fit_memory  # noqa: E402
import mirror_memory  # noqa: E402
from model.sm120.ir.lower import lower_to_plan  # noqa: E402
from model.sm120.ir.plan import validate_plan  # noqa: E402
from model.sm120.ir.profile import PROFILE_SCHEMA, validate_profile  # noqa: E402


def _make_admission_profile() -> dict[str, object]:
    def e(val: object, unit: str, src: str = "device_attribute", ev: str = "attr") -> dict[str, object]:
        return {"value": val, "unit": unit, "source": src, "evidence": ev}

    return {
        "schema": "andante.sm120.profile.v1",
        "core_mhz": e(2000, "MHz", "assumption", ""),
        "sms": e(170, "count"),
        "partitions_per_sm": e(4, "count", "fit", "synth-occ"),
        "warp_size": e(32, "threads"),
        "max_threads_per_block": e(1024, "threads"),
        "max_blocks_per_sm": e(24, "count"),
        "max_warps_per_sm": e(48, "count"),
        "regs_per_sm": e(65536, "registers"),
        "max_regs_per_thread": e(255, "registers", "assumption", ""),
        "reg_alloc_unit": e(256, "registers", "fit", "synth-occ"),
        "smem_per_sm": e(102400, "bytes"),
        "smem_per_block_optin": e(101376, "bytes"),
        "smem_reserved_per_block": e(1024, "bytes"),
        "smem_alloc_unit": e(128, "bytes", "fit", "synth-occ"),
        "barriers_per_cta": e(16, "count", "assumption", ""),
        "grid_launch_cycles": e(0, "cycles", "assumption", ""),
        "cta_launch_cycles": e(0, "cycles", "assumption", ""),
        "cta_dispatch_per_cycle": e(1, "count", "assumption", ""),
        "issue_per_partition": e(1, "count", "assumption", ""),
        "barrier_release_cycles": e(0, "cycles", "assumption", ""),
        "arbitration": e("round_robin", "policy", "assumption", ""),
        "units": e(
            {
                "fma": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
                "lsu": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
            },
            "table",
            "assumption",
            "",
        ),
    }


def _make_v2_profile(adm_path: Path, **mem_overrides: object) -> dict[str, object]:
    prof = common.base_profile(adm_path)
    prof["core_mhz"]["value"] = 2000
    prof["arbitration"]["value"] = "round_robin"
    prof["l2_mhz"]["value"] = 2000
    prof["dram_mhz"]["value"] = 14000
    prof["l2_partitions"]["value"] = 128
    prof["l2_sets"]["value"] = 256
    prof["l2_ways"]["value"] = 24
    prof["l2_mshrs"]["value"] = 64
    prof["l2_merge_limit"]["value"] = 64
    prof["l2_lookup_queue"]["value"] = 32
    prof["l2_hash"]["value"] = "xor7"
    prof["dram_channels"]["value"] = 16
    prof["rop_cycles"]["value"] = 50
    prof["return_cycles"]["value"] = 50
    prof["dram_latency_q16"]["value"] = 200 * 65536
    prof["dram_service_q16"]["value"] = 1 * 65536
    if "sm_sector_q16" in prof:
        prof["sm_sector_q16"]["value"] = 65536
        prof["sm_line_q16"]["value"] = 0
    else:
        prof["sm_sectors_per_cycle"]["value"] = 1
    prof["sm_queue_sectors"]["value"] = 64
    prof["l2_writeback_entries"]["value"] = 128
    prof["dram_banks"]["value"] = 16
    prof["dram_row_bytes"]["value"] = 2048
    prof["dram_row_miss_q16"]["value"] = 0
    if "dram_row_window" in prof:
        prof["dram_row_window"]["value"] = 0
    for k, v in mem_overrides.items():
        if k == "lsu_interval":
            iv = int(v)  # type: ignore[arg-type]
            prof["units"]["value"]["lsu"] = {
                "scope": "partition",
                "count": 1,
                "interval": iv,
                "latency": max(4, iv),
            }
        elif k in prof:
            prof[k]["value"] = v
    validate_profile(prof)
    return prof


def _roster_entry(
    cid: str,
    probe: str,
    subprobe: str,
    role: str,
    params: dict[str, object],
    metric: str,
    unit: str,
) -> dict[str, object]:
    return {
        "config_id": cid,
        "probe": probe,
        "subprobe": subprobe,
        "role": role,
        "params": params,
        "target_parameters": ["dram_latency_q16"],
        "metric": metric,
        "unit": unit,
    }


def _summary_entry(
    r_entry: dict[str, object],
    median: float,
    *,
    registers: int = 18,
    local_bytes: int = 0,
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
        "mad": 0.0,
        "min": median,
        "max": median,
        "aux_mhz_median": 2000.0,
        "aux_mhz_mad": 0.0,
        "registers": registers,
        "local_bytes": local_bytes,
        "distinct_sms": 170,
    }


class TestMemoryCalibration(unittest.TestCase):
    def test_mirror_coverage_statuses_validate_and_lower(self) -> None:
        with TemporaryDirectory() as tmp:
            adm_path = Path(tmp) / "adm.json"
            common.write_json(adm_path, _make_admission_profile())
            prof = _make_v2_profile(adm_path)

            # Unmirrorable cases
            m_memcpy = mirror_memory.build_memory_mirror(
                _roster_entry("memcpy_d2d_mib16", "memory", "memcpy_d2d", "calibration", {"size_mib": 16}, "bandwidth_gbps", "GB/s"),
                prof,
            )
            self.assertEqual(m_memcpy["status"], "unmirrorable")

            m_perm = mirror_memory.build_memory_mirror(
                _roster_entry("stride_perm_mib16", "memory", "stride_perm", "calibration", {"useful_mib": 16, "pattern": "perm", "ctas": 170, "warps": 8}, "useful_bandwidth_gbps", "GB/s"),
                prof,
            )
            self.assertEqual(m_perm["status"], "unmirrorable")

            m_xor7 = mirror_memory.build_memory_mirror(
                _roster_entry("l2hash_xor7_p0", "memory", "l2_partition_conflict", "calibration", {"pattern": "xor7_p0", "ctas": 170, "warps": 8, "rounds": 64}, "cycles_per_round", "cycles"),
                prof,
            )
            self.assertEqual(m_xor7["status"], "unmirrorable")

            # Local spill unsupported
            m_spill = mirror_memory.build_memory_mirror(
                {**_roster_entry("chase_spill", "memory", "ptr_chase_unloaded", "calibration", {"footprint_kib": 64, "blocks": 1, "warps": 1, "burst": 1}, "cycles_per_load", "cycles"), "local_bytes": 32},
                prof,
            )
            self.assertEqual(m_spill["status"], "unsupported")
            self.assertEqual(m_spill["unsupported_op"], "local_memory_spill")

            # Representative mirrorable entries across every family (incl. held-out corun)
            ok_specs = [
                _roster_entry("chase_kib64_b1_w1_d1", "memory", "ptr_chase_unloaded", "calibration", {"footprint_kib": 64, "blocks": 1, "warps": 1, "burst": 1, "stride_bytes": 128, "steps": 2048}, "cycles_per_load", "cycles"),
                _roster_entry("chase_kib131072_b1_w1_d1", "memory", "ptr_chase_unloaded", "calibration", {"footprint_kib": 131072, "blocks": 1, "warps": 1, "burst": 1, "stride_bytes": 128, "steps": 2048}, "cycles_per_load", "cycles"),
                _roster_entry("chase_mib16_b1_w4_d4", "memory", "ptr_chase_loaded", "calibration", {"footprint_mib": 16, "blocks": 1, "warps": 4, "burst": 4, "stride_bytes": 128, "steps": 512}, "cycles_per_step", "cycles"),
                _roster_entry("chase_mib512_b170_w8_d4", "memory", "ptr_chase_loaded", "calibration", {"footprint_mib": 512, "blocks": 170, "warps": 8, "burst": 4, "stride_bytes": 128, "steps": 512}, "cycles_per_step", "cycles"),
                _roster_entry("copy_u4_mib16_c170_w8", "memory", "copy_kernel", "calibration", {"size_mib": 16, "vec_bytes": 16, "ctas": 170, "warps": 8}, "bandwidth_gbps", "GB/s"),
                _roster_entry("copy_u4_mib256_c170_w8", "memory", "copy_geometry", "calibration", {"size_mib": 256, "vec_bytes": 16, "ctas": 170, "warps": 8}, "bandwidth_gbps", "GB/s"),
                _roster_entry("read_cg_mib16_c170_w4", "memory", "read_stream", "calibration", {"size_mib": 16, "vec_bytes": 16, "ctas": 170, "warps": 4, "rounds": 16}, "bandwidth_gbps", "GB/s"),
                _roster_entry("read_cg_mib512_c170_w8", "memory", "read_stream", "calibration", {"size_mib": 512, "vec_bytes": 16, "ctas": 170, "warps": 8, "rounds": 1}, "bandwidth_gbps", "GB/s"),
                _roster_entry("store_wb_u4_mib16_c170_w8", "memory", "store_stream", "calibration", {"size_mib": 16, "ctas": 170, "warps": 8, "cache_op": "wb", "vec_bytes": 16}, "bandwidth_gbps", "GB/s"),
                _roster_entry("store_wb_u4_mib256_c170_w8", "memory", "store_stream", "calibration", {"size_mib": 256, "ctas": 170, "warps": 8, "cache_op": "wb", "vec_bytes": 16}, "bandwidth_gbps", "GB/s"),
                _roster_entry("stride_stride_32_mib16", "memory", "stride_perm", "calibration", {"useful_mib": 16, "pattern": "stride_32", "ctas": 170, "warps": 8}, "useful_bandwidth_gbps", "GB/s"),
                _roster_entry("stride_stride_4096_mib16", "memory", "stride_perm", "calibration", {"useful_mib": 16, "pattern": "stride_4096", "ctas": 170, "warps": 8}, "useful_bandwidth_gbps", "GB/s"),
                _roster_entry("stride_stride_4096_mib128", "memory", "stride_perm", "calibration", {"useful_mib": 128, "pattern": "stride_4096", "ctas": 170, "warps": 8}, "useful_bandwidth_gbps", "GB/s"),
                _roster_entry("writeback_dirty64_read128", "memory", "dirty_evict_contrast", "calibration", {"dirty_mib": 64, "read_mib": 128, "ctas": 170, "warps": 8}, "read_elapsed_us", "us"),
                _roster_entry("l2hash_spread_all", "memory", "l2_partition_conflict", "calibration", {"pattern": "spread_all", "ctas": 8, "warps": 8, "rounds": 64}, "cycles_per_round", "cycles"),
                _roster_entry("l2hash_linear_p0", "memory", "l2_partition_conflict", "calibration", {"pattern": "linear_p0", "ctas": 8, "warps": 8, "rounds": 64}, "cycles_per_round", "cycles"),
                _roster_entry("merge_same_sector_w8", "memory", "l2_mshr_merge", "calibration", {"mode": "same_sector", "warps": 8, "blocks": 1, "backing_mib": 256, "rounds": 32}, "cycles_per_round", "cycles"),
                _roster_entry("corun_stream_mem256_ffma_c85", "memory", "corun_compute_memory", "held_out", {"mode": "stream_corun", "mem_mib": 256, "compute_unit": "FFMA", "ctas": 85, "warps": 8}, "elapsed_us", "us"),
                _roster_entry("corun_stream_mem16_ffma_c170", "memory", "corun_compute_memory", "held_out", {"mode": "stream_corun", "mem_mib": 16, "compute_unit": "FFMA", "ctas": 170, "warps": 8}, "elapsed_us", "us"),
                _roster_entry("corun_intrasha_mem256_ffma", "memory", "corun_compute_memory", "held_out", {"mode": "intra_cta_corun", "mem_mib": 256, "ctas": 170, "mem_warps": 4, "comp_warps": 4}, "elapsed_us", "us"),
            ]
            mirrors_by_id: dict[str, dict[str, object]] = {}
            for spec in ok_specs:
                m = mirror_memory.build_memory_mirror(spec, prof)
                mirrors_by_id[str(spec["config_id"])] = m
                self.assertEqual(m["status"], "ok", f"Expected ok for {spec['config_id']}")
                self.assertGreaterEqual(len(m["plans"]), 1)
                for p in m["plans"]:
                    validate_plan(p, prof)
                    lower_to_plan(p, prof)

            # Verify Bug 1/2/3 mirror contracts explicitly.
            self.assertTrue(mirrors_by_id["store_wb_u4_mib16_c170_w8"]["plans"][0]["interval"]["graph_launch"])
            self.assertEqual(mirrors_by_id["store_wb_u4_mib16_c170_w8"]["extract"], "first_grid_gbps")
            self.assertEqual(mirrors_by_id["copy_u4_mib16_c170_w8"]["extract"], "second_grid_standalone_gbps")
            self.assertEqual(len(mirrors_by_id["copy_u4_mib16_c170_w8"]["plans"]), 2)
            self.assertEqual(mirrors_by_id["read_cg_mib16_c170_w4"]["extract"], "diff_rounds_standalone_gbps")
            self.assertEqual(len(mirrors_by_id["read_cg_mib16_c170_w4"]["plans"]), 3)
            self.assertEqual(mirrors_by_id["stride_stride_32_mib16"]["extract"], "second_grid_standalone_gbps")
            self.assertTrue(mirrors_by_id["stride_stride_4096_mib128"]["plans"][0]["interval"]["graph_launch"])
            self.assertEqual(mirrors_by_id["writeback_dirty64_read128"]["extract"], "second_grid_standalone_us")
            # Bug 3: l2_partition_conflict models word_offsets[idx] via constant-cache lsu issue (no offsets buffer).
            self.assertEqual(list(mirrors_by_id["l2hash_spread_all"]["plans"][0]["buffers"].keys()), ["buf"])

    def test_exact_engine_metric_arithmetic(self) -> None:
        with TemporaryDirectory() as tmp:
            adm_path = Path(tmp) / "adm.json"
            common.write_json(adm_path, _make_admission_profile())
            # core_mhz == l2_mhz == 2000 MHz => exact 1:1 cycle:tick conversion
            prof = _make_v2_profile(
                adm_path,
                rop_cycles=50,
                return_cycles=50,
                dram_latency_q16=200 * 65536,
                dram_service_q16=1 * 65536,
            )
            # L2 hit: arrival=51, ready=cycles(52)=52, ret=52+50=102 cycles
            m_l2 = mirror_memory.build_memory_mirror(
                _roster_entry("chase_kib64_b1_w1_d1", "memory", "ptr_chase_unloaded", "calibration", {"footprint_kib": 64, "blocks": 1, "warps": 1, "burst": 1}, "cycles_per_load", "cycles"),
                prof,
            )
            res_l2 = mirror_memory.predict_mirror(m_l2, prof)
            self.assertAlmostEqual(res_l2["predicted"], 102.0, places=4)

            # DRAM miss: arrival=51, transfer(51)=ceil(52+200+1)=253, release=254, ready=255, ret=255+50=305 cycles
            m_dram = mirror_memory.build_memory_mirror(
                _roster_entry("chase_kib131072_b1_w1_d1", "memory", "ptr_chase_unloaded", "calibration", {"footprint_kib": 131072, "blocks": 1, "warps": 1, "burst": 1}, "cycles_per_load", "cycles"),
                prof,
            )
            res_dram = mirror_memory.predict_mirror(m_dram, prof)
            self.assertAlmostEqual(res_dram["predicted"], 305.0, places=4)

            # MSHR merge: same_sector w=4 merges all 4 warps onto 1 miss (+3 drain ticks => 305+3=308)
            m_merge = mirror_memory.build_memory_mirror(
                _roster_entry("merge_same_sector_w4", "memory", "l2_mshr_merge", "calibration", {"mode": "same_sector", "warps": 4, "blocks": 1, "backing_mib": 256, "rounds": 32}, "cycles_per_round", "cycles"),
                prof,
            )
            res_merge = mirror_memory.predict_mirror(m_merge, prof)
            self.assertGreaterEqual(res_merge["predicted"], 305.0)
            self.assertLess(res_merge["predicted"], 320.0)

            # DRAM row miss penalty adds dram_row_miss_q16 when opening a new DRAM row.
            prof_rm = _make_v2_profile(
                adm_path,
                rop_cycles=50,
                return_cycles=50,
                dram_latency_q16=200 * 65536,
                dram_service_q16=1 * 65536,
                dram_row_miss_q16=10 * 65536,
            )
            res_dram_rm = mirror_memory.predict_mirror(m_dram, prof_rm)
            self.assertAlmostEqual(res_dram_rm["predicted"], 315.0, places=4)

            # Bandwidth and microsecond extraction arithmetic checks with non-zero launch delays
            prof_launch = _make_v2_profile(
                adm_path,
                rop_cycles=50,
                return_cycles=50,
                dram_latency_q16=200 * 65536,
                dram_service_q16=1 * 65536,
                graph_launch_cycles=4000,
                grid_launch_cycles=1000,
                cta_launch_cycles=100,
            )
            m_st = mirror_memory.build_memory_mirror(
                _roster_entry("store_wb_u4_mib16_c170_w8", "memory", "store_stream", "calibration", {"size_mib": 16, "ctas": 170, "warps": 8, "cache_op": "wb", "vec_bytes": 16}, "bandwidth_gbps", "GB/s"),
                prof_launch,
            )
            res_st = mirror_memory.predict_mirror(m_st, prof_launch)
            exp_gbps = (m_st["useful_bytes"] / res_st["predictions"][0]["cycles"]) * 2000.0 / 1000.0
            self.assertAlmostEqual(res_st["predicted"], exp_gbps, places=6)

            m_cp16 = mirror_memory.build_memory_mirror(
                _roster_entry("copy_u4_mib16_c170_w8", "memory", "copy_kernel", "calibration", {"size_mib": 16, "vec_bytes": 16, "ctas": 170, "warps": 8}, "bandwidth_gbps", "GB/s"),
                prof_launch,
            )
            res_cp16 = mirror_memory.predict_mirror(m_cp16, prof_launch)
            cp_cyc = (
                res_cp16["predictions"][0]["grids"][1]["end"]
                - res_cp16["predictions"][0]["grids"][1]["start"]
            ) + res_cp16["predictions"][1]["grids"][0]["start"]
            self.assertAlmostEqual(
                res_cp16["predicted"],
                (m_cp16["useful_bytes"] / cp_cyc) * 2000.0 / 1000.0,
                places=6,
            )

            m_rd16 = mirror_memory.build_memory_mirror(
                _roster_entry("read_cg_mib16_c170_w4", "memory", "read_stream", "calibration", {"size_mib": 16, "vec_bytes": 16, "ctas": 170, "warps": 4, "rounds": 16}, "bandwidth_gbps", "GB/s"),
                prof_launch,
            )
            res_rd16 = mirror_memory.predict_mirror(m_rd16, prof_launch)
            rd_diff = res_rd16["predictions"][1]["cycles"] - res_rd16["predictions"][0]["cycles"]
            rd_cyc = rd_diff * (16.0 / 2.0) + res_rd16["predictions"][2]["grids"][0]["start"]
            self.assertAlmostEqual(
                res_rd16["predicted"],
                (m_rd16["useful_bytes"] / rd_cyc) * 2000.0 / 1000.0,
                places=6,
            )

            # L2 hash discrimination check: xor7 spreads evenly while linear serializes into p0.
            m_lin = mirror_memory.build_memory_mirror(
                _roster_entry("l2hash_linear_p0", "memory", "l2_partition_conflict", "calibration", {"pattern": "linear_p0", "ctas": 8, "warps": 8, "rounds": 64}, "cycles_per_round", "cycles"),
                prof,
            )
            prof_lin = _make_v2_profile(adm_path, l2_hash="linear")
            res_xor7 = mirror_memory.predict_mirror(m_lin, prof)
            res_lin = mirror_memory.predict_mirror(m_lin, prof_lin)
            self.assertGreater(res_lin["predicted"], res_xor7["predicted"] * 5.0)

            m_corun = mirror_memory.build_memory_mirror(
                _roster_entry("corun_stream_ffma_solo_c85", "memory", "corun_compute_memory", "held_out", {"mode": "stream_solo_compute", "compute_unit": "FFMA", "ctas": 85, "warps": 8}, "elapsed_us", "us"),
                prof,
            )
            res_corun = mirror_memory.predict_mirror(m_corun, prof)
            self.assertAlmostEqual(res_corun["predicted"], res_corun["predictions"][0]["cycles"] / 2000.0, places=6)

    def test_fit_memory_split_guard_and_synthetic_fit(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            adm_path = root / "adm.json"
            common.write_json(adm_path, _make_admission_profile())
            synth_pin_floor_q16 = int(round(0.98 * (16 * 32.0 * 2000) / (1000.0 * (14.0 * 2.0 * 64.0)) * 65536))
            gt_prof = _make_v2_profile(
                adm_path,
                rop_cycles=50,
                return_cycles=50,
                dram_latency_q16=200 * 65536,
                dram_service_q16=synth_pin_floor_q16,
                l2_mhz=2000,
                l2_mshrs=192,
                l2_merge_limit=96,
                l2_lookup_queue=32,
                sm_queue_sectors=64,
                l2_hash="xor7",
            )

            # Tiny fast synthetic calibration + held-out memory roster
            roster_entries = [
                _roster_entry("clock_single_cta_compute", "clock", "single_cta_compute", "calibration", {"blocks": 1, "threads": 256, "duration_s": 1}, "sustained_sm_mhz", "MHz"),
                _roster_entry("clock_full_sm_compute", "clock", "full_sm_compute", "calibration", {"blocks": 170, "threads": 256, "duration_s": 1}, "sustained_sm_mhz", "MHz"),
                _roster_entry("clock_full_sm_memory", "clock", "full_sm_memory", "calibration", {"blocks": 170, "threads": 256, "duration_s": 1}, "sustained_sm_mhz", "MHz"),
                _roster_entry("chase_kib64_b1_w1_d1", "memory", "ptr_chase_unloaded", "calibration", {"footprint_kib": 64, "blocks": 1, "warps": 1, "burst": 1}, "cycles_per_load", "cycles"),
                _roster_entry("chase_kib131072_b1_w1_d1", "memory", "ptr_chase_unloaded", "calibration", {"footprint_kib": 131072, "blocks": 1, "warps": 1, "burst": 1}, "cycles_per_load", "cycles"),
                _roster_entry("chase_mib16_b1_w1_d1", "memory", "ptr_chase_loaded", "calibration", {"footprint_mib": 16, "blocks": 1, "warps": 1, "burst": 1}, "cycles_per_step", "cycles"),
                _roster_entry("chase_mib16_b1_w1_d4", "memory", "ptr_chase_loaded", "calibration", {"footprint_mib": 16, "blocks": 1, "warps": 1, "burst": 4}, "cycles_per_step", "cycles"),
                _roster_entry("l2hash_spread_all", "memory", "l2_partition_conflict", "calibration", {"pattern": "spread_all", "ctas": 8, "warps": 8, "rounds": 64}, "cycles_per_round", "cycles"),
                _roster_entry("l2hash_linear_p0", "memory", "l2_partition_conflict", "calibration", {"pattern": "linear_p0", "ctas": 8, "warps": 8, "rounds": 64}, "cycles_per_round", "cycles"),
                _roster_entry("merge_same_sector_w4", "memory", "l2_mshr_merge", "calibration", {"mode": "same_sector", "warps": 4, "blocks": 1, "backing_mib": 256, "rounds": 32}, "cycles_per_round", "cycles"),
                _roster_entry("merge_distinct_sectors_w4", "memory", "l2_mshr_merge", "calibration", {"mode": "distinct_sectors", "warps": 4, "blocks": 1, "backing_mib": 256, "rounds": 32}, "cycles_per_round", "cycles"),
                _roster_entry("chase_kib2048_b1_w1_d1", "memory", "ptr_chase_unloaded", "held_out", {"footprint_kib": 2048, "blocks": 1, "warps": 1, "burst": 1}, "cycles_per_load", "cycles"),
                _roster_entry("corun_stream_ffma_solo_c85", "memory", "corun_compute_memory", "held_out", {"mode": "stream_solo_compute", "compute_unit": "FFMA", "ctas": 85, "warps": 8}, "elapsed_us", "us"),
            ]
            roster_doc = {
                "schema": "andante.sm120.service-probe-roster.v1",
                "description": "synthetic memory calibration roster",
                "counts": {"total": len(roster_entries), "calibration": len(roster_entries) - 2, "held_out": 2},
                "entries": roster_entries,
            }
            roster_path = root / "roster.json"
            common.write_json(roster_path, roster_doc, overwrite=True)
            roster_sha = common.sha256_file(roster_path)

            # Generate ground-truth synthetic measurements from gt_prof
            entries = []
            for r in roster_entries:
                if r["probe"] == "clock":
                    val = 2000.0
                else:
                    m = mirror_memory.build_memory_mirror(r, gt_prof)
                    val = float(mirror_memory.predict_mirror(m, gt_prof)["predicted"])
                entries.append(_summary_entry(r, val))

            run_dir = root / "synth-mem-run"
            run_dir.mkdir(parents=True)
            summary_doc = {
                "schema": common.SUMMARY_SCHEMA,
                "roster_sha256": roster_sha,
                "coverage": {"expected": len(roster_entries), "matched": len(roster_entries), "missing": 0},
                "clock_regime": {
                    "device_clock_mhz": {},
                    "nvsmi": {
                        "present": True,
                        "active_samples_summary": {"mem_mhz": {"median": 14000.0}},
                    },
                },
                "entries": entries,
                "auxiliary_metrics": [],
            }
            common.write_json(run_dir / "summary.json", summary_doc, overwrite=True)

            # Poison held-out rows in a copy to verify split guard / non-leakage
            sum_poison = copy.deepcopy(summary_doc)
            for e in sum_poison["entries"]:
                if e["role"] == "held_out":
                    e["median"] = 1e9
            run_poison = root / "poison" / run_dir.name
            run_poison.mkdir(parents=True)
            common.write_json(run_poison / "summary.json", sum_poison, overwrite=True)

            old_roster = common.ROSTER_PATH
            common.ROSTER_PATH = roster_path
            try:
                comp_fit = {
                    "schema": common.FIT_SCHEMA,
                    "domain": "compute",
                    "run_id": run_dir.name,
                    "entries": {
                        "core_mhz": {"value": 2000, "unit": "MHz", "source": "probe", "evidence": "synth"},
                        "arbitration": {"value": "round_robin", "unit": "policy", "source": "probe", "evidence": "synth"},
                    },
                    "sweeps": [],
                }
                comp_path = root / "fit_compute.json"
                common.write_json(comp_path, comp_fit, overwrite=True)

                out_a = root / "fit_a"
                out_b = root / "fit_b"
                res_a = fit_memory.fit_memory(
                    run_dir, adm_path, compute_fit_path=comp_path, out_dir=out_a, overwrite=True, jobs=1
                )
                res_b = fit_memory.fit_memory(
                    run_poison, adm_path, compute_fit_path=comp_path, out_dir=out_b, overwrite=True, jobs=4
                )

                # Held-out poisoning and jobs=1 vs jobs=4 must produce identical fitted entries & residuals.
                self.assertEqual(res_a["fit"]["entries"], res_b["fit"]["entries"])
                self.assertEqual(res_a["fit"]["sweeps"], res_b["fit"]["sweeps"])
                self.assertEqual(res_a["residuals"]["overall_mape_pct"], res_b["residuals"]["overall_mape_pct"])
                self.assertEqual(res_a["fit"]["entries"]["l2_hash"]["value"], "xor7")
                for req_key in ("l2_writeback_entries", "dram_banks", "dram_row_bytes", "dram_row_miss_q16"):
                    self.assertIn(req_key, res_a["fit"]["entries"])
                if fit_memory.USES_SM_PORT_Q16:
                    self.assertIn("sm_sector_q16", res_a["fit"]["entries"])
                    self.assertIn("sm_line_q16", res_a["fit"]["entries"])
                if fit_memory.USES_DRAM_ROW_WINDOW:
                    self.assertIn("dram_row_window", res_a["fit"]["entries"])
                wb_sweep = next(sw for sw in res_a["fit"]["sweeps"] if sw["param"] == "l2_writeback_entries")
                for expected_wb in (128, 192, 256, 384, 512):
                    self.assertIn(expected_wb, wb_sweep["values"])
                self.assertEqual(
                    res_a["fit"]["entries"]["rop_cycles"]["value"]
                    + res_a["fit"]["entries"]["return_cycles"]["value"],
                    100,
                )
                self.assertAlmostEqual(res_a["residuals"]["overall_mape_pct"], 0.0, places=3)
                self.assertTrue((out_a / "fit_memory.json").is_file())
                self.assertTrue((out_a / "memory_calibration_residuals.csv").is_file())
                self.assertTrue((out_a / "memory-RUN-section.md").is_file())

                # Verify assembled profile with compute fit stub passes validation
                assembled = assemble.assemble_profile(adm_path, comp_fit, res_a["fit"])
                vp = validate_profile(assembled)
                self.assertEqual(vp.raw["schema"], PROFILE_SCHEMA)
                self.assertEqual(vp.l2_hash, "xor7")
                self.assertEqual(vp.rop_cycles + vp.return_cycles, 100)

                # Held-out rows remain locked without freeze.json
                with self.assertRaises(common.SplitGuardError):
                    common.rows(run_dir, "held_out", roster_path=roster_path)
            finally:
                common.ROSTER_PATH = old_roster


if __name__ == "__main__":
    unittest.main()

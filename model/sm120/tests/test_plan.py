"""Unit tests for SM120 v3 board profile, execution plan, lowering, occupancy and prediction."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from .. import (
    ENGINE_OUTPUT_SCHEMA,
    LOWERED_SCHEMA,
    MAX_ADDR,
    PLAN_SCHEMA,
    PREDICTION_SCHEMA,
    PROFILE_SCHEMA,
    EngineError,
    LowerError,
    PlanError,
    ProfileError,
    ensure_engine_binary,
    format_lowered,
    load_plan,
    load_profile,
    lower,
    lower_to_plan,
    occupancy,
    plan_digest,
    predict_plan,
    profile_digest,
    read_lowered,
    validate_plan,
    validate_profile,
)
from .. import predict as predict_mod
from ..ir import (
    LOWERED_SCHEMA_V4,
    LOWERED_SCHEMA_V5,
    PLAN_SCHEMA_V4,
    PLAN_SCHEMA_V5,
    PROFILE_SCHEMA_V4,
)
from ..predict import (
    DEFAULT_BUILD_SCRIPT,
    DEFAULT_ENGINE_PATH,
    ENGINE_OUTPUT_SCHEMA_V3,
    PREDICTION_SCHEMA_V3,
)


def _entry(value: object, unit: str, source: str = "assumption", evidence: str = "") -> dict[str, object]:
    return {"value": value, "unit": unit, "source": source, "evidence": evidence}


def make_test_profile() -> dict[str, object]:
    """Build a valid synthetic andante.sm120.profile.v3 dictionary."""
    return {
        "schema": PROFILE_SCHEMA,
        "core_mhz": _entry(2500, "MHz"),
        "sms": _entry(4, "count"),
        "partitions_per_sm": _entry(4, "count"),
        "warp_size": _entry(32, "threads"),
        "max_threads_per_block": _entry(1024, "threads"),
        "max_blocks_per_sm": _entry(16, "count"),
        "max_warps_per_sm": _entry(48, "count"),
        "regs_per_sm": _entry(65536, "registers"),
        "max_regs_per_thread": _entry(255, "registers"),
        "reg_alloc_unit": _entry(256, "registers"),
        "smem_per_sm": _entry(101376, "bytes"),
        "smem_per_block_optin": _entry(98304, "bytes"),
        "smem_reserved_per_block": _entry(1024, "bytes"),
        "smem_alloc_unit": _entry(128, "bytes"),
        "barriers_per_cta": _entry(16, "count"),
        "grid_launch_cycles": _entry(10, "cycles"),
        "cta_launch_cycles": _entry(5, "cycles"),
        "cta_dispatch_q16": _entry(32768, "q16_cycles"),
        "issue_per_partition": _entry(1, "count"),
        "barrier_release_cycles": _entry(3, "cycles"),
        "barrier_cycles_per_warp": _entry(2, "cycles"),
        "graph_launch_cycles": _entry(20, "cycles"),
        "arbitration": _entry("oldest", "policy"),
        "units": _entry(
            {
                "tensor": {"scope": "partition", "count": 1, "interval": 4, "latency": 16},
                "fma": {"scope": "partition", "count": 2, "interval": 1, "latency": 4},
                "special": {"scope": "sm", "count": 1, "interval": 2, "latency": 12},
            },
            "table",
        ),
        "l2_mhz": _entry(2000, "MHz"),
        "dram_mhz": _entry(14000, "MHz"),
        "l2_partitions": _entry(4, "count"),
        "l2_sets": _entry(16, "count"),
        "l2_ways": _entry(8, "count"),
        "l2_mshrs": _entry(16, "count"),
        "l2_merge_limit": _entry(8, "count"),
        "l2_lookup_queue": _entry(8, "count"),
        "l2_hash": _entry("linear", "policy"),
        "dram_channels": _entry(2, "count"),
        "rop_cycles": _entry(12, "cycles"),
        "return_cycles": _entry(8, "cycles"),
        "dram_latency_q16": _entry(6553600, "q16_cycles"),
        "dram_service_q16": _entry(131072, "q16_cycles"),
        "sm_sector_q16": _entry(32768, "q16_cycles"),
        "sm_line_q16": _entry(16384, "q16_cycles"),
        "sm_queue_sectors": _entry(64, "count"),
        "l2_writeback_entries": _entry(4, "count"),
        "dram_banks": _entry(16, "count"),
        "dram_row_bytes": _entry(1024, "bytes"),
        "dram_row_miss_q16": _entry(327680, "q16_cycles"),
        "dram_row_window": _entry(8, "count"),
    }


def make_test_plan() -> dict[str, object]:
    """Build a valid minimal andante.sm120.plan.v3 dictionary."""
    return {
        "schema": PLAN_SCHEMA,
        "labels": {"workload": "tiny", "note": "fixture"},
        "interval": {"graph_launch": False},
        "buffers": {},
        "templates": {
            "t_main": {
                "threads": 64,
                "regs_per_thread": 32,
                "static_smem": 1024,
                "dynamic_smem": 0,
                "roles": [
                    {
                        "warps": 1,
                        "program": [
                            {"op": "issue", "unit": "fma", "n": 2, "after": [], "token": "a"},
                            {"op": "wait", "tokens": ["a"]},
                            {"op": "barrier", "id": 0, "warps": 2},
                        ],
                    },
                    {
                        "warps": 1,
                        "program": [
                            {"op": "barrier", "id": 0, "warps": 2},
                            {"op": "issue", "unit": "tensor", "n": 1, "after": [], "token": None},
                        ],
                    },
                ],
            }
        },
        "grids": [
            {"id": "g0", "stream": 0, "after": [], "template": "t_main", "ctas": 4}
        ],
    }


def make_memory_plan() -> dict[str, object]:
    """Build a valid minimal plan.v3 exercising buffers, load, store and loop depth."""
    return {
        "schema": PLAN_SCHEMA,
        "labels": {"workload": "tiny-mem"},
        "interval": {"graph_launch": False},
        "buffers": {
            "dst": {"base": 8192, "bytes": 1024},
            "src": {"base": 4096, "bytes": 1024},
        },
        "templates": {
            "t_mem": {
                "threads": 64,
                "regs_per_thread": 32,
                "static_smem": 0,
                "dynamic_smem": 0,
                "roles": [
                    {
                        "warps": 1,
                        "program": [
                            {
                                "op": "loop",
                                "count": 2,
                                "body": [
                                    {
                                        "op": "load",
                                        "unit": "fma",
                                        "buffer": "src",
                                        "bytes": 4,
                                        "lanes": 32,
                                        "address": {
                                            "offset": 0,
                                            "cta": 256,
                                            "warp": 128,
                                            "lane": 4,
                                            "loop": [512],
                                        },
                                        "after": [],
                                        "token": "ld",
                                    },
                                    {
                                        "op": "store",
                                        "unit": "fma",
                                        "buffer": "dst",
                                        "bytes": 4,
                                        "lanes": 32,
                                        "address": {
                                            "offset": 0,
                                            "cta": 256,
                                            "warp": 128,
                                            "lane": 4,
                                            "loop": [512],
                                        },
                                        "after": ["ld"],
                                        "token": None,
                                    },
                                ],
                            }
                        ],
                    },
                    {
                        "warps": 1,
                        "program": [
                            {
                                "op": "load",
                                "unit": "special",
                                "buffer": "src",
                                "bytes": 8,
                                "lanes": 16,
                                "address": {
                                    "offset": 0,
                                    "cta": 256,
                                    "warp": 128,
                                    "lane": 8,
                                    "loop": [],
                                },
                                "after": [],
                                "token": None,
                            }
                        ],
                    },
                ],
            }
        },
        "grids": [
            {"id": "g_mem", "stream": 0, "after": [], "template": "t_mem", "ctas": 2}
        ],
    }


class TestProfileValidation(unittest.TestCase):
    def test_valid_profile_and_canonical_digest(self):
        p1 = make_test_profile()
        p2 = dict(reversed(list(p1.items())))
        prof1 = validate_profile(p1)
        prof2 = validate_profile(p2)
        self.assertEqual(prof1.core_mhz, 2500)
        self.assertEqual(prof1.l2_mhz, 2000)
        self.assertEqual(prof1.dram_mhz, 14000)
        self.assertEqual(prof1.sorted_unit_names(), ("fma", "special", "tensor"))
        self.assertEqual(prof1.unit_indices(), {"fma": 0, "special": 1, "tensor": 2})
        self.assertEqual(prof1.digest, prof2.digest)
        self.assertEqual(profile_digest(p1), prof1.digest)

    def test_wrong_clock_unit_and_non_mhz_values(self):
        bad_ghz_unit = make_test_profile()
        bad_ghz_unit["core_mhz"] = _entry(2.4, "GHz")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_ghz_unit)
        msg = str(cm.exception)
        self.assertIn("core_mhz", msg)
        self.assertIn("GHz", msg)
        self.assertIn("MHz", msg)

        bad_float = make_test_profile()
        bad_float["core_mhz"] = _entry(2.4, "MHz")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_float)
        self.assertIn("core_mhz", str(cm.exception))
        self.assertIn("MHz", str(cm.exception))

        bad_hz = make_test_profile()
        bad_hz["core_mhz"] = _entry(2400000000, "MHz")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_hz)
        self.assertIn("core_mhz", str(cm.exception))
        self.assertIn("MHz", str(cm.exception))

        bad_low = make_test_profile()
        bad_low["core_mhz"] = _entry(2, "MHz")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_low)
        self.assertIn("core_mhz", str(cm.exception))
        self.assertIn("MHz", str(cm.exception))

    def test_missing_and_unknown_profile_entries_and_schema(self):
        missing_entry = make_test_profile()
        del missing_entry["sms"]
        with self.assertRaises(ProfileError) as cm:
            validate_profile(missing_entry)
        self.assertIn("sms", str(cm.exception))

        unknown_entry = make_test_profile()
        unknown_entry["extra_knob"] = _entry(1, "count")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(unknown_entry)
        self.assertIn("extra_knob", str(cm.exception))

        missing_schema = make_test_profile()
        del missing_schema["schema"]
        with self.assertRaises(ProfileError) as cm:
            validate_profile(missing_schema)
        self.assertIn("schema", str(cm.exception))

        bad_schema = make_test_profile()
        bad_schema["schema"] = "andante.sm120.profile.v2"
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_schema)
        self.assertIn("schema", str(cm.exception))

        for entry_name in ("barrier_cycles_per_warp", "graph_launch_cycles"):
            missing_v3 = make_test_profile()
            del missing_v3[entry_name]
            with self.assertRaises(ProfileError) as cm:
                validate_profile(missing_v3)
            self.assertIn(entry_name, str(cm.exception))

            bad_unit_v3 = make_test_profile()
            bad_unit_v3[entry_name] = _entry(1, "count")
            with self.assertRaises(ProfileError) as cm:
                validate_profile(bad_unit_v3)
            self.assertIn(entry_name, str(cm.exception))
            self.assertIn("cycles", str(cm.exception))

            neg_v3 = make_test_profile()
            neg_v3[entry_name] = _entry(-1, "cycles")
            with self.assertRaises(ProfileError) as cm:
                validate_profile(neg_v3)
            self.assertIn(entry_name, str(cm.exception))

            over_v3 = make_test_profile()
            over_v3[entry_name] = _entry(1 << 31, "cycles")
            with self.assertRaises(ProfileError) as cm:
                validate_profile(over_v3)
            self.assertIn(entry_name, str(cm.exception))

    def test_evidence_rule(self):
        for src in ("probe", "device_attribute", "fit"):
            bad = make_test_profile()
            bad["sms"] = _entry(4, "count", source=src, evidence="   ")
            with self.assertRaises(ProfileError) as cm:
                validate_profile(bad)
            self.assertIn("sms", str(cm.exception))
            self.assertIn(src, str(cm.exception))

            good = make_test_profile()
            good["sms"] = _entry(4, "count", source=src, evidence="probe_id=1 run_id=r0")
            self.assertEqual(validate_profile(good).sms, 4)

    def test_warp_size_units_and_types(self):
        bad_warp = make_test_profile()
        bad_warp["warp_size"] = _entry(16, "threads")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_warp)
        self.assertIn("warp_size", str(cm.exception))

        bad_bool = make_test_profile()
        bad_bool["sms"] = _entry(True, "count")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_bool)
        self.assertIn("sms", str(cm.exception))

        bad_arb = make_test_profile()
        bad_arb["arbitration"] = _entry("fifo", "policy")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_arb)
        self.assertIn("arbitration", str(cm.exception))

        bad_lat = make_test_profile()
        bad_lat["units"]["value"]["fma"]["latency"] = 0
        bad_lat["units"]["value"]["fma"]["interval"] = 2
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_lat)
        self.assertIn("latency", str(cm.exception))

        bad_iv = make_test_profile()
        bad_iv["units"]["value"]["fma"]["interval"] = 0
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_iv)
        self.assertIn("interval", str(cm.exception))

        bad_cnt = make_test_profile()
        bad_cnt["units"]["value"]["fma"]["count"] = 0
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_cnt)
        self.assertIn("count", str(cm.exception))

        bad_scope = make_test_profile()
        bad_scope["units"]["value"]["fma"]["scope"] = "device"
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_scope)
        self.assertIn("scope", str(cm.exception))

        bad_div = make_test_profile()
        bad_div["partitions_per_sm"] = _entry(3, "count")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_div)
        self.assertIn("regs_per_sm", str(cm.exception))
        self.assertIn("partitions_per_sm", str(cm.exception))

    def test_profile_int32_and_barrier_bounds(self):
        max_i32 = (1 << 31) - 1
        ok_prof = make_test_profile()
        ok_prof["barriers_per_cta"] = _entry(1024, "count")
        ok_prof["grid_launch_cycles"] = _entry(max_i32, "cycles")
        ok_prof["units"]["value"]["fma"]["latency"] = max_i32
        self.assertEqual(validate_profile(ok_prof).barriers_per_cta, 1024)

        bad_barriers = make_test_profile()
        bad_barriers["barriers_per_cta"] = _entry(1025, "count")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_barriers)
        self.assertIn("barriers_per_cta", str(cm.exception))

        bad_i32 = make_test_profile()
        bad_i32["grid_launch_cycles"] = _entry(max_i32 + 1, "cycles")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_i32)
        self.assertIn("grid_launch_cycles", str(cm.exception))

        bad_unit_i32 = make_test_profile()
        bad_unit_i32["units"]["value"]["fma"]["latency"] = max_i32 + 1
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_unit_i32)
        self.assertIn("latency", str(cm.exception))

    def test_profile_memory_entries_and_constraints(self):
        # Missing memory entry
        missing_mem = make_test_profile()
        del missing_mem["l2_mhz"]
        with self.assertRaises(ProfileError) as cm:
            validate_profile(missing_mem)
        self.assertIn("l2_mhz", str(cm.exception))

        # Wrong unit on q16_cycles
        bad_unit = make_test_profile()
        bad_unit["dram_latency_q16"] = _entry(100, "cycles")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_unit)
        self.assertIn("dram_latency_q16", str(cm.exception))
        self.assertIn("q16_cycles", str(cm.exception))

        # l2_mhz range
        bad_l2_mhz = make_test_profile()
        bad_l2_mhz["l2_mhz"] = _entry(5001, "MHz")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_l2_mhz)
        self.assertIn("l2_mhz", str(cm.exception))

        # dram_mhz >= 1 (may exceed 5000)
        bad_dram_mhz = make_test_profile()
        bad_dram_mhz["dram_mhz"] = _entry(0, "MHz")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_dram_mhz)
        self.assertIn("dram_mhz", str(cm.exception))

        # Powers of two for l2_partitions and l2_sets
        bad_part = make_test_profile()
        bad_part["l2_partitions"] = _entry(6, "count")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_part)
        self.assertIn("l2_partitions", str(cm.exception))

        bad_sets = make_test_profile()
        bad_sets["l2_sets"] = _entry(12, "count")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_sets)
        self.assertIn("l2_sets", str(cm.exception))

        # l2_ways 1..31, l2_mshrs 1..1024
        bad_ways = make_test_profile()
        bad_ways["l2_ways"] = _entry(32, "count")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_ways)
        self.assertIn("l2_ways", str(cm.exception))

        ok_mshrs = make_test_profile()
        ok_mshrs["l2_mshrs"] = _entry(1024, "count")
        self.assertEqual(validate_profile(ok_mshrs).l2_mshrs, 1024)

        bad_mshrs = make_test_profile()
        bad_mshrs["l2_mshrs"] = _entry(1025, "count")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_mshrs)
        self.assertIn("l2_mshrs", str(cm.exception))

        # l2_hash enum and xor7 constraint
        bad_hash = make_test_profile()
        bad_hash["l2_hash"] = _entry("crc32", "policy")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_hash)
        self.assertIn("l2_hash", str(cm.exception))

        bad_xor7 = make_test_profile()
        bad_xor7["l2_hash"] = _entry("xor7", "policy")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_xor7)
        self.assertIn("xor7", str(cm.exception))

        good_xor7 = make_test_profile()
        good_xor7["l2_hash"] = _entry("xor7", "policy")
        good_xor7["l2_partitions"] = _entry(128, "count")
        good_xor7["l2_sets"] = _entry(256, "count")
        self.assertEqual(validate_profile(good_xor7).l2_hash, "xor7")

        # sm_queue_sectors >= 32
        bad_queue = make_test_profile()
        bad_queue["sm_queue_sectors"] = _entry(31, "count")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_queue)
        self.assertIn("sm_queue_sectors", str(cm.exception))

        good_queue = make_test_profile()
        good_queue["sm_queue_sectors"] = _entry(32, "count")
        self.assertEqual(validate_profile(good_queue).sm_queue_sectors, 32)

        # Non-negative latencies / q16
        bad_rop = make_test_profile()
        bad_rop["rop_cycles"] = _entry(-1, "cycles")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_rop)
        self.assertIn("rop_cycles", str(cm.exception))

        # cta_dispatch_q16 (q16_cycles >= 1) and old cta_dispatch_per_cycle rejected
        bad_disp_unit = make_test_profile()
        bad_disp_unit["cta_dispatch_q16"] = _entry(32768, "count")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_disp_unit)
        self.assertIn("cta_dispatch_q16", str(cm.exception))
        self.assertIn("q16_cycles", str(cm.exception))

        bad_disp_zero = make_test_profile()
        bad_disp_zero["cta_dispatch_q16"] = _entry(0, "q16_cycles")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_disp_zero)
        self.assertIn("cta_dispatch_q16", str(cm.exception))

        old_disp = make_test_profile()
        del old_disp["cta_dispatch_q16"]
        old_disp["cta_dispatch_per_cycle"] = _entry(2, "count")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(old_disp)
        self.assertIn("cta_dispatch_q16", str(cm.exception))

        # New L2 writeback, SM port q16, and DRAM bank/row/window entries
        old_sm = make_test_profile()
        del old_sm["sm_sector_q16"]
        del old_sm["sm_line_q16"]
        old_sm["sm_sectors_per_cycle"] = _entry(2, "count")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(old_sm)
        self.assertIn("sm_sector_q16", str(cm.exception))

        for entry_name, bad_val, bad_unit in (
            ("sm_sector_q16", 0, "count"),
            ("sm_line_q16", -1, "count"),
            ("l2_writeback_entries", 3, "bytes"),
            ("dram_banks", 0, "bytes"),
            ("dram_row_bytes", 64, "count"),
            ("dram_row_bytes", 384, "count"),
            ("dram_row_miss_q16", -1, "cycles"),
            ("dram_row_window", -1, "cycles"),
            ("dram_row_window", 1025, "cycles"),
        ):
            bad_p = make_test_profile()
            bad_p[entry_name] = _entry(bad_val, bad_p[entry_name]["unit"])
            with self.assertRaises(ProfileError) as cm:
                validate_profile(bad_p)
            self.assertIn(entry_name, str(cm.exception))

            bad_u = make_test_profile()
            bad_u[entry_name] = _entry(bad_u[entry_name]["value"], bad_unit)
            with self.assertRaises(ProfileError) as cm:
                validate_profile(bad_u)
            self.assertIn(entry_name, str(cm.exception))

            missing_p = make_test_profile()
            del missing_p[entry_name]
            with self.assertRaises(ProfileError) as cm:
                validate_profile(missing_p)
            self.assertIn(entry_name, str(cm.exception))

        min_row = make_test_profile()
        min_row["sm_line_q16"] = _entry(0, "q16_cycles")
        min_row["dram_row_bytes"] = _entry(128, "bytes")
        min_row["dram_row_miss_q16"] = _entry(0, "q16_cycles")
        min_row["dram_row_window"] = _entry(0, "count")
        parsed_min = validate_profile(min_row)
        self.assertEqual(parsed_min.sm_line_q16, 0)
        self.assertEqual(parsed_min.dram_row_bytes, 128)
        self.assertEqual(parsed_min.dram_row_miss_q16, 0)
        self.assertEqual(parsed_min.dram_row_window, 0)

        max_win = make_test_profile()
        max_win["dram_row_window"] = _entry(1024, "count")
        self.assertEqual(validate_profile(max_win).dram_row_window, 1024)


class TestPlanValidationAndAdmission(unittest.TestCase):
    def test_unsupported_ops_exact_message(self):
        for bad_op in ("cp_async", "atomic", "shuffle", "shared_load", "shared_store"):
            plan = make_test_plan()
            plan["templates"]["t_main"]["roles"][1]["program"].append(
                {"op": bad_op, "addr": "x"}
            )
            with self.assertRaises(PlanError) as cm:
                validate_plan(plan)
            self.assertEqual(
                str(cm.exception),
                f"unsupported operation {bad_op} at template t_main role 1 op 2",
            )

        # Nested inside a loop includes op path
        nested = make_test_plan()
        nested["templates"]["t_main"]["roles"][0]["program"].append(
            {"op": "loop", "count": 2, "body": [{"op": "shared_load"}]}
        )
        with self.assertRaises(PlanError) as cm:
            validate_plan(nested)
        self.assertIn(
            "unsupported operation shared_load at template t_main role 0 op 3",
            str(cm.exception),
        )

    def test_interval_and_schema_validation(self):
        old_schema = make_test_plan()
        old_schema["schema"] = "andante.sm120.plan.v2"
        with self.assertRaises(PlanError) as cm:
            validate_plan(old_schema)
        self.assertIn("schema", str(cm.exception))

        missing_iv = make_test_plan()
        del missing_iv["interval"]
        with self.assertRaises(PlanError) as cm:
            validate_plan(missing_iv)
        self.assertIn("interval", str(cm.exception))

        extra_iv = make_test_plan()
        extra_iv["interval"] = {"graph_launch": False, "extra": True}
        with self.assertRaises(PlanError) as cm:
            validate_plan(extra_iv)
        self.assertIn("interval", str(cm.exception))

        for bad_val in (0, 1, "false", None):
            bad_iv = make_test_plan()
            bad_iv["interval"] = {"graph_launch": bad_val}
            with self.assertRaises(PlanError) as cm:
                validate_plan(bad_iv)
            self.assertIn("graph_launch", str(cm.exception))

        ok_true = make_test_plan()
        ok_true["interval"] = {"graph_launch": True}
        self.assertTrue(validate_plan(ok_true, profile=make_test_profile()).interval.graph_launch)

    def test_buffers_validation(self):
        missing_bufs = make_test_plan()
        del missing_bufs["buffers"]
        with self.assertRaises(PlanError) as cm:
            validate_plan(missing_bufs)
        self.assertIn("buffers", str(cm.exception))

        # Unaligned base
        unaligned = make_test_plan()
        unaligned["buffers"] = {"b0": {"base": 257, "bytes": 256}}
        with self.assertRaises(PlanError) as cm:
            validate_plan(unaligned)
        self.assertIn("256", str(cm.exception))
        self.assertIn("b0", str(cm.exception))

        # Base / bytes / end > 2^47 and bytes == 0
        zero_bytes = make_test_plan()
        zero_bytes["buffers"] = {"b0": {"base": 256, "bytes": 0}}
        with self.assertRaises(PlanError) as cm:
            validate_plan(zero_bytes)
        self.assertIn("b0", str(cm.exception))

        over_limit = make_test_plan()
        over_limit["buffers"] = {"b0": {"base": MAX_ADDR, "bytes": 256}}
        with self.assertRaises(PlanError) as cm:
            validate_plan(over_limit)
        self.assertIn("b0", str(cm.exception))

        at_limit = make_test_plan()
        at_limit["buffers"] = {"b0": {"base": MAX_ADDR - 256, "bytes": 256}}
        validate_plan(at_limit)

        # Overlapping vs adjacent buffers
        overlap = make_test_plan()
        overlap["buffers"] = {
            "b0": {"base": 256, "bytes": 1024},
            "b1": {"base": 1024, "bytes": 256},
        }
        with self.assertRaises(PlanError) as cm:
            validate_plan(overlap)
        self.assertIn("b0", str(cm.exception))
        self.assertIn("b1", str(cm.exception))
        self.assertIn("overlap", str(cm.exception))

        adjacent = make_test_plan()
        adjacent["buffers"] = {
            "b0": {"base": 256, "bytes": 1024},
            "b1": {"base": 1280, "bytes": 256},
        }
        validate_plan(adjacent)

    def test_load_and_store_validation(self):
        prof = make_test_profile()

        # Unknown buffer
        bad_buf = make_memory_plan()
        bad_buf["templates"]["t_mem"]["roles"][1]["program"][0]["buffer"] = "missing_buf"
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_buf, profile=prof)
        self.assertIn("missing_buf", str(cm.exception))
        self.assertIn("template t_mem role 1 op 0", str(cm.exception))

        # Unknown unit
        bad_unit = make_memory_plan()
        bad_unit["templates"]["t_mem"]["roles"][1]["program"][0]["unit"] = "no_unit"
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_unit, profile=prof)
        self.assertIn("no_unit", str(cm.exception))
        self.assertIn("template t_mem role 1 op 0", str(cm.exception))

        # Invalid bytes and lanes
        bad_bytes = make_memory_plan()
        bad_bytes["templates"]["t_mem"]["roles"][1]["program"][0]["bytes"] = 3
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_bytes)
        self.assertIn("bytes", str(cm.exception))

        bad_lanes = make_memory_plan()
        bad_lanes["templates"]["t_mem"]["roles"][1]["program"][0]["lanes"] = 33
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_lanes)
        self.assertIn("lanes", str(cm.exception))

        # Wrong address keys
        bad_addr_keys = make_memory_plan()
        del bad_addr_keys["templates"]["t_mem"]["roles"][1]["program"][0]["address"]["lane"]
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_addr_keys)
        self.assertIn("lane", str(cm.exception))

        # Loop depth mismatch
        bad_depth = make_memory_plan()
        bad_depth["templates"]["t_mem"]["roles"][0]["program"][0]["body"][0]["address"]["loop"] = []
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_depth)
        self.assertIn("loop depth", str(cm.exception))
        self.assertIn("template t_mem role 0 op 0.body[0]", str(cm.exception))

        # Unaligned coefficient / offset
        bad_align = make_memory_plan()
        bad_align["templates"]["t_mem"]["roles"][0]["program"][0]["body"][1]["address"]["offset"] = 2
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_align)
        self.assertIn("Unaligned", str(cm.exception))
        self.assertIn("template t_mem role 0 op 0.body[1]", str(cm.exception))

        # |coef| > 2^47
        bad_coef_mag = make_memory_plan()
        bad_coef_mag["templates"]["t_mem"]["roles"][1]["program"][0]["address"]["cta"] = -(MAX_ADDR + 8)
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_coef_mag)
        self.assertIn("template t_mem role 1 op 0", str(cm.exception))

        # Affine lower bound < base (negative coefficient)
        bad_low = make_memory_plan()
        bad_low["templates"]["t_mem"]["roles"][0]["program"][0]["body"][0]["address"]["lane"] = -4
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_low)
        msg = str(cm.exception)
        self.assertIn("template t_mem role 0 op 0.body[0]", msg)
        self.assertIn("below buffer 'src' base", msg)

        # Affine upper bound > base + bytes via max ctas across grids using the template
        bad_max_ctas = make_memory_plan()
        bad_max_ctas["grids"] = [
            {"id": "g0", "stream": 0, "after": [], "template": "t_mem", "ctas": 2},
            {"id": "g1", "stream": 0, "after": [], "template": "t_mem", "ctas": 3},
        ]
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_max_ctas)
        msg = str(cm.exception)
        self.assertIn("template t_mem role 0 op 0.body[0]", msg)
        self.assertIn("exceeds buffer 'src' end", msg)

        # Role warp range exactness: Role 1 (w=1) accesses offset=0 with warp=128 into 256-byte buffer
        # using negative offset -128 so Role 1 (w=1) maps to [0, 128), while Role 0 (w=0) would fail.
        role_range_ok = {
            "schema": PLAN_SCHEMA,
            "labels": {},
            "interval": {"graph_launch": False},
            "buffers": {"b": {"base": 256, "bytes": 256}},
            "templates": {
                "t": {
                    "threads": 64,
                    "regs_per_thread": 32,
                    "static_smem": 0,
                    "dynamic_smem": 0,
                    "roles": [
                        {"warps": 1, "program": []},
                        {
                            "warps": 1,
                            "program": [
                                {
                                    "op": "load",
                                    "unit": "fma",
                                    "buffer": "b",
                                    "bytes": 4,
                                    "lanes": 32,
                                    "address": {
                                        "offset": -128,
                                        "cta": 0,
                                        "warp": 128,
                                        "lane": 4,
                                        "loop": [],
                                    },
                                    "after": [],
                                    "token": None,
                                }
                            ],
                        },
                    ],
                }
            },
            "grids": [{"id": "g", "stream": 0, "after": [], "template": "t", "ctas": 1}],
        }
        validate_plan(role_range_ok, profile=prof)

        # And if Role 1 offset=132, max end = 132 + 128 + 124 + 4 = 388 > 256 -> fails!
        role_range_bad = copy.deepcopy(role_range_ok)
        role_range_bad["templates"]["t"]["roles"][1]["program"][0]["address"]["offset"] = 4
        with self.assertRaises(PlanError) as cm:
            validate_plan(role_range_bad, profile=prof)
        self.assertIn("template t role 1 op 0", str(cm.exception))

    def test_token_scoping_rules(self):
        bad_wait = make_test_plan()
        bad_wait["templates"]["t_main"]["roles"][0]["program"] = [
            {"op": "wait", "tokens": ["missing"]}
        ]
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_wait)
        self.assertIn("Undefined token 'missing'", str(cm.exception))
        self.assertIn("template t_main role 0 op 0", str(cm.exception))

        bad_self = make_test_plan()
        bad_self["templates"]["t_main"]["roles"][0]["program"] = [
            {"op": "issue", "unit": "fma", "n": 1, "after": ["x"], "token": "x"}
        ]
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_self)
        self.assertIn("Undefined token 'x'", str(cm.exception))

        after_loop = make_test_plan()
        after_loop["templates"]["t_main"]["roles"][0]["program"] = [
            {
                "op": "loop",
                "count": 2,
                "body": [
                    {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "inner"}
                ],
            },
            {"op": "wait", "tokens": ["inner"]},
        ]
        with self.assertRaises(PlanError) as cm:
            validate_plan(after_loop)
        self.assertIn("Undefined token 'inner'", str(cm.exception))
        self.assertIn("role 0 op 1", str(cm.exception))

        dup = make_test_plan()
        dup["templates"]["t_main"]["roles"][0]["program"] = [
            {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "dup"},
            {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "dup"},
        ]
        with self.assertRaises(PlanError) as cm:
            validate_plan(dup)
        self.assertIn("Duplicate token 'dup'", str(cm.exception))

        shadow = make_test_plan()
        shadow["templates"]["t_main"]["roles"][0]["program"] = [
            {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "outer"},
            {
                "op": "loop",
                "count": 2,
                "body": [
                    {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "outer"}
                ],
            },
        ]
        with self.assertRaises(PlanError) as cm:
            validate_plan(shadow)
        self.assertIn("Duplicate token 'outer'", str(cm.exception))
        self.assertIn("shadows", str(cm.exception))

        sibling = make_test_plan()
        sibling["templates"]["t_main"]["roles"][0]["program"] = [
            {
                "op": "loop",
                "count": 2,
                "body": [{"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "t"}],
            },
            {
                "op": "loop",
                "count": 3,
                "body": [{"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "t"}],
            },
        ]
        validate_plan(sibling, profile=make_test_profile())

        empty_prog = make_test_plan()
        empty_prog["templates"]["t_main"]["roles"][0]["program"] = [
            {"op": "loop", "count": 2, "body": []}
        ]
        empty_prog["templates"]["t_main"]["roles"][1]["program"] = []
        validate_plan(empty_prog, profile=make_test_profile())

        empty_wait = make_test_plan()
        empty_wait["templates"]["t_main"]["roles"][0]["program"] = [
            {"op": "wait", "tokens": []}
        ]
        with self.assertRaises(PlanError) as cm:
            validate_plan(empty_wait)
        self.assertIn("non-empty", str(cm.exception))

        dup_after_tok = make_test_plan()
        dup_after_tok["templates"]["t_main"]["roles"][0]["program"] = [
            {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "a"},
            {"op": "issue", "unit": "fma", "n": 1, "after": ["a", "a"], "token": None},
        ]
        with self.assertRaises(PlanError) as cm:
            validate_plan(dup_after_tok)
        self.assertIn("Duplicate token 'a'", str(cm.exception))

        dup_wait_tok = make_test_plan()
        dup_wait_tok["templates"]["t_main"]["roles"][0]["program"] = [
            {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "a"},
            {"op": "wait", "tokens": ["a", "a"]},
        ]
        with self.assertRaises(PlanError) as cm:
            validate_plan(dup_wait_tok)
        self.assertIn("Duplicate token 'a'", str(cm.exception))

    def test_barrier_validation(self):
        mismatch = make_test_plan()
        mismatch["templates"]["t_main"]["roles"][1]["program"][0]["warps"] = 1
        with self.assertRaises(PlanError) as cm:
            validate_plan(mismatch)
        self.assertIn("barrier 0", str(cm.exception).lower())
        self.assertIn("warps", str(cm.exception))

        prof = make_test_profile()
        too_many_warps = make_test_plan()
        too_many_warps["templates"]["t_main"]["roles"][0]["program"][2]["warps"] = 3
        too_many_warps["templates"]["t_main"]["roles"][1]["program"][0]["warps"] = 3
        with self.assertRaises(PlanError) as cm:
            validate_plan(too_many_warps, profile=prof)
        self.assertIn("exceeds CTA warps", str(cm.exception))

        bad_id = make_test_plan()
        bad_id["templates"]["t_main"]["roles"][0]["program"][2]["id"] = 16
        bad_id["templates"]["t_main"]["roles"][1]["program"][0]["id"] = 16
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_id, profile=prof)
        self.assertIn("Barrier id 16", str(cm.exception))
        self.assertIn("out of range", str(cm.exception))

    def test_unknown_unit_and_forward_after_and_role_warps(self):
        prof = make_test_profile()

        bad_unit = make_test_plan()
        bad_unit["templates"]["t_main"]["roles"][0]["program"][0]["unit"] = "warp_magic"
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_unit, profile=prof)
        self.assertIn("Unknown unit 'warp_magic'", str(cm.exception))
        self.assertIn("template t_main role 0 op 0", str(cm.exception))

        fwd_after = make_test_plan()
        fwd_after["grids"] = [
            {"id": "g0", "stream": 0, "after": ["g1"], "template": "t_main", "ctas": 1},
            {"id": "g1", "stream": 1, "after": [], "template": "t_main", "ctas": 1},
        ]
        with self.assertRaises(PlanError) as cm:
            validate_plan(fwd_after)
        self.assertIn("g0", str(cm.exception))
        self.assertIn("g1", str(cm.exception))
        self.assertIn("earlier grid", str(cm.exception))

        bad_role_sum = make_test_plan()
        bad_role_sum["templates"]["t_main"]["threads"] = 96
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_role_sum, profile=prof)
        self.assertIn("role warps sum", str(cm.exception))

        unused = make_test_plan()
        unused["templates"]["unused_t"] = copy.deepcopy(unused["templates"]["t_main"])
        with self.assertRaises(PlanError) as cm:
            validate_plan(unused)
        self.assertIn("unused_t", str(cm.exception))

    def test_unlaunchable_templates_for_every_limit(self):
        prof = make_test_profile()

        p_threads = make_test_plan()
        p_threads["templates"]["t_main"]["threads"] = 1025
        with self.assertRaises(PlanError) as cm:
            validate_plan(p_threads, profile=prof)
        self.assertIn("t_main", str(cm.exception))
        self.assertIn("max_threads_per_block", str(cm.exception))

        p_regs_thread = make_test_plan()
        p_regs_thread["templates"]["t_main"]["regs_per_thread"] = 256
        with self.assertRaises(PlanError) as cm:
            validate_plan(p_regs_thread, profile=prof)
        self.assertIn("t_main", str(cm.exception))
        self.assertIn("max_regs_per_thread", str(cm.exception))

        p_regs_sm = make_test_plan()
        p_regs_sm["templates"]["t_main"]["threads"] = 320
        p_regs_sm["templates"]["t_main"]["regs_per_thread"] = 192
        p_regs_sm["templates"]["t_main"]["roles"] = [{"warps": 10, "program": []}]
        with self.assertRaises(PlanError) as cm:
            validate_plan(p_regs_sm, profile=prof)
        self.assertIn("t_main", str(cm.exception))
        self.assertIn("regs_per_partition", str(cm.exception))

        prof_small_part = make_test_profile()
        prof_small_part["regs_per_sm"] = _entry(16384, "registers")
        p_single_warp = make_test_plan()
        p_single_warp["templates"]["t_main"]["threads"] = 32
        p_single_warp["templates"]["t_main"]["regs_per_thread"] = 129
        p_single_warp["templates"]["t_main"]["roles"] = [{"warps": 1, "program": []}]
        with self.assertRaises(PlanError) as cm:
            validate_plan(p_single_warp, profile=prof_small_part)
        self.assertIn("t_main", str(cm.exception))
        self.assertIn("regs_per_partition", str(cm.exception))

        p_optin = make_test_plan()
        p_optin["templates"]["t_main"]["static_smem"] = 98305
        with self.assertRaises(PlanError) as cm:
            validate_plan(p_optin, profile=prof)
        self.assertIn("t_main", str(cm.exception))
        self.assertIn("smem_per_block_optin", str(cm.exception))

        prof_tight_smem = make_test_profile()
        prof_tight_smem["smem_per_sm"] = _entry(99000, "bytes")
        p_sm_smem = make_test_plan()
        p_sm_smem["templates"]["t_main"]["static_smem"] = 98304
        with self.assertRaises(PlanError) as cm:
            validate_plan(p_sm_smem, profile=prof_tight_smem)
        self.assertIn("t_main", str(cm.exception))
        self.assertIn("smem_per_sm", str(cm.exception))

        prof_tight_warps = make_test_profile()
        prof_tight_warps["max_warps_per_sm"] = _entry(16, "count")
        p_warps = make_test_plan()
        p_warps["templates"]["t_main"]["threads"] = 544
        p_warps["templates"]["t_main"]["roles"] = [{"warps": 17, "program": []}]
        with self.assertRaises(PlanError) as cm:
            validate_plan(p_warps, profile=prof_tight_warps)
        self.assertIn("t_main", str(cm.exception))
        self.assertIn("max_warps_per_sm", str(cm.exception))

    def test_plan_int32_bounds(self):
        max_i32 = (1 << 31) - 1
        ok_plan = make_test_plan()
        ok_plan["templates"]["t_main"]["roles"][0]["program"][0]["n"] = max_i32
        ok_plan["grids"][0]["ctas"] = max_i32
        validate_plan(ok_plan, profile=make_test_profile())

        for field_name, mutator in (
            ("threads", lambda p: p["templates"]["t_main"].__setitem__("threads", max_i32 + 1)),
            ("ctas", lambda p: p["grids"][0].__setitem__("ctas", max_i32 + 1)),
            ("stream", lambda p: p["grids"][0].__setitem__("stream", max_i32 + 1)),
            ("issue.n", lambda p: p["templates"]["t_main"]["roles"][0]["program"][0].__setitem__("n", max_i32 + 1)),
            ("loop.count", lambda p: p["templates"]["t_main"]["roles"][0]["program"].append({"op": "loop", "count": max_i32 + 1, "body": []})),
        ):
            bad_plan = make_test_plan()
            mutator(bad_plan)
            with self.assertRaises(PlanError, msg=f"expected failure for {field_name} > 2^31-1"):
                validate_plan(bad_plan)


class TestOccupancyArithmetic(unittest.TestCase):
    def test_hand_computed_occupancy_cases(self):
        prof = make_test_profile()

        t_regs = {"threads": 64, "regs_per_thread": 65, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_regs, prof), (14, "regs"))

        t_regs_tie = {"threads": 64, "regs_per_thread": 64, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_regs_tie, prof), (16, "blocks"))

        t_smem = {"threads": 64, "regs_per_thread": 16, "static_smem": 19000, "dynamic_smem": 500}
        self.assertEqual(occupancy(t_smem, prof), (4, "smem"))

        t_blocks = {"threads": 32, "regs_per_thread": 16, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_blocks, prof), (16, "blocks"))

        t_warps = {"threads": 256, "regs_per_thread": 16, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_warps, prof), (6, "warps"))

        t_tie_wrs = {"threads": 384, "regs_per_thread": 33, "static_smem": 24320, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_tie_wrs, prof), (4, "warps"))

        t_tie_rs = {"threads": 128, "regs_per_thread": 100, "static_smem": 24320, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_tie_rs, prof), (4, "regs"))

        prof_no_res = make_test_profile()
        prof_no_res["smem_reserved_per_block"] = _entry(0, "bytes")
        prof_no_res["smem_per_sm"] = _entry(0, "bytes")
        prof_no_res["smem_per_block_optin"] = _entry(0, "bytes")
        t_zero_smem = {"threads": 32, "regs_per_thread": 16, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_zero_smem, prof_no_res), (16, "blocks"))

        t_bad = {"threads": 1025, "regs_per_thread": 16, "static_smem": 0, "dynamic_smem": 0}
        with self.assertRaises(PlanError) as cm:
            occupancy(t_bad, prof)
        self.assertIn("max_threads_per_block", str(cm.exception))

    def test_per_partition_registers_distinguish_sm_wide_pool(self):
        prof = make_test_profile()
        prof["max_blocks_per_sm"] = _entry(32, "count")

        t1 = {"threads": 96, "regs_per_thread": 96, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t1, prof), (6, "regs"))

        t2 = {"threads": 32, "regs_per_thread": 112, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t2, prof), (16, "regs"))
        self.assertEqual(occupancy(t2, make_test_profile()), (16, "blocks"))

        def simulate_greedy_ctas(threads: int, rpt: int, p_dict: dict[str, object]) -> int:
            loaded = load_profile(p_dict)
            warps = (threads + 31) // 32
            rpw = ((rpt * 32 + loaded.reg_alloc_unit - 1) // loaded.reg_alloc_unit) * loaded.reg_alloc_unit
            part_free = [loaded.regs_per_partition] * loaded.partitions_per_sm
            ctas = 0
            while ctas < loaded.max_blocks_per_sm and (ctas + 1) * warps <= loaded.max_warps_per_sm:
                trial = list(part_free)
                ok = True
                for _ in range(warps):
                    best = max(range(len(trial)), key=lambda i: (trial[i], -i))
                    if trial[best] < rpw:
                        ok = False
                        break
                    trial[best] -= rpw
                if not ok:
                    break
                part_free = trial
                ctas += 1
            return ctas

        for threads in (32, 64, 96, 128, 160, 256, 384):
            for rpt in (32, 65, 96, 112, 128):
                sim_ctas = simulate_greedy_ctas(threads, rpt, prof)
                if sim_ctas == 0:
                    with self.assertRaises(PlanError):
                        occupancy(
                            {"threads": threads, "regs_per_thread": rpt, "static_smem": 0, "dynamic_smem": 0},
                            prof,
                        )
                else:
                    got_ctas, _ = occupancy(
                        {"threads": threads, "regs_per_thread": rpt, "static_smem": 0, "dynamic_smem": 0},
                        prof,
                    )
                    self.assertEqual(got_ctas, sim_ctas, f"mismatch for threads={threads}, rpt={rpt}")


class TestLoweringAndRoundTrip(unittest.TestCase):
    def test_lowering_golden_tiny_plan(self):
        prof = make_test_profile()
        plan = {
            "schema": PLAN_SCHEMA,
            "labels": {"name": "golden-tiny"},
            "interval": {"graph_launch": False},
            "buffers": {},
            "templates": {
                "tmpl_second_in_dict_used_first": {
                    "threads": 64,
                    "regs_per_thread": 32,
                    "static_smem": 512,
                    "dynamic_smem": 256,
                    "roles": [
                        {
                            "warps": 1,
                            "program": [
                                {"op": "issue", "unit": "tensor", "n": 2, "after": [], "token": "t0"},
                                {
                                    "op": "loop",
                                    "count": 3,
                                    "body": [
                                        {"op": "issue", "unit": "fma", "n": 4, "after": ["t0"], "token": "t1"},
                                        {
                                            "op": "loop",
                                            "count": 2,
                                            "body": [
                                                {"op": "issue", "unit": "special", "n": 1, "after": ["t1"], "token": "t2"},
                                                {"op": "wait", "tokens": ["t2"]},
                                            ],
                                        },
                                    ],
                                },
                                {
                                    "op": "loop",
                                    "count": 2,
                                    "body": [
                                        {"op": "issue", "unit": "fma", "n": 1, "after": ["t0"], "token": "t1"},
                                    ],
                                },
                                {"op": "barrier", "id": 1, "warps": 2},
                            ],
                        },
                        {
                            "warps": 1,
                            "program": [
                                {"op": "barrier", "id": 1, "warps": 2},
                                {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": None},
                            ],
                        },
                    ],
                },
                "tmpl_first_in_dict_used_second": {
                    "threads": 32,
                    "regs_per_thread": 16,
                    "static_smem": 0,
                    "dynamic_smem": 0,
                    "roles": [
                        {
                            "warps": 1,
                            "program": [
                                {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": None}
                            ],
                        }
                    ],
                },
            },
            "grids": [
                {"id": "grid_a", "stream": 0, "after": [], "template": "tmpl_second_in_dict_used_first", "ctas": 2},
                {"id": "grid_b", "stream": 1, "after": ["grid_a"], "template": "tmpl_first_in_dict_used_second", "ctas": 3},
            ],
        }

        actual = lower(plan, prof)
        expected = "\n".join(
            [
                "andante.sm120.lowered.v3",
                "profile 2500 4 4 32 1024 16 48 65536 255 256 101376 98304 1024 128 16 10 5 32768 1 3 0 2 20",
                "memory 2000 4 16 8 16 8 8 0 2 12 8 6553600 131072 32768 16384 64 4 16 1024 327680 8",
                "interval 0",
                "units 3",
                "unit 0 2 1 4",
                "unit 1 1 2 12",
                "unit 0 1 4 16",
                "buffers 0",
                "templates 2",
                "template 64 32 512 256 2 11",
                "role 1 0 9",
                "role 1 9 2",
                "op 0 2 2 0 0 0",
                "op 3 3 4 -1 0 0",
                "op 0 0 4 1 0 1 0",
                "op 3 2 2 -1 0 0",
                "op 0 1 1 2 0 1 1",
                "op 1 0 0 -1 0 1 2",
                "op 3 2 1 -1 0 0",
                "op 0 0 1 3 0 1 0",
                "op 2 1 2 -1 0 0",
                "op 2 1 2 -1 0 0",
                "op 0 0 1 -1 0 0",
                "template 32 16 0 0 1 1",
                "role 1 0 1",
                "op 0 0 1 -1 0 0",
                "grids 2",
                "grid 0 0 2 0",
                "grid 1 1 3 1 0",
                "end",
            ]
        ) + "\n"
        self.assertEqual(actual, expected)

        parsed = read_lowered(actual)
        self.assertEqual(parsed.schema, LOWERED_SCHEMA)
        self.assertEqual(format_lowered(parsed), expected)

    def test_lowering_golden_memory_plan(self):
        prof = make_test_profile()
        plan = make_memory_plan()
        actual = lower(plan, prof)
        # Sorted units: fma=0, special=1, tensor=2
        # Sorted buffers: dst=0 (base 8192, bytes 1024), src=1 (base 4096, bytes 1024)
        expected = "\n".join(
            [
                "andante.sm120.lowered.v3",
                "profile 2500 4 4 32 1024 16 48 65536 255 256 101376 98304 1024 128 16 10 5 32768 1 3 0 2 20",
                "memory 2000 4 16 8 16 8 8 0 2 12 8 6553600 131072 32768 16384 64 4 16 1024 327680 8",
                "interval 0",
                "units 3",
                "unit 0 2 1 4",
                "unit 1 1 2 12",
                "unit 0 1 4 16",
                "buffers 2",
                "buffer 8192 1024",
                "buffer 4096 1024",
                "templates 1",
                "template 64 32 0 0 2 4",
                "role 1 0 3",
                "role 1 3 1",
                "op 3 2 2 -1 0 0",
                "op 4 0 1 0 0 0",
                "mem 4 32 0 256 128 4 1 512",
                "op 5 0 0 -1 0 1 0",
                "mem 4 32 0 256 128 4 1 512",
                "op 4 1 1 -1 0 0",
                "mem 8 16 0 256 128 8 0",
                "grids 1",
                "grid 0 0 2 0",
                "end",
            ]
        ) + "\n"
        self.assertEqual(actual, expected)
        parsed = read_lowered(actual)
        self.assertEqual(format_lowered(parsed), expected)

        plan_gl = copy.deepcopy(plan)
        plan_gl["interval"] = {"graph_launch": True}
        lowered_gl = lower(plan_gl, prof)
        self.assertIn("\ninterval 1\n", lowered_gl)
        self.assertEqual(read_lowered(lowered_gl).interval.graph_launch, 1)

    def test_label_and_id_permutation_invariance(self):
        prof = make_test_profile()
        plan_a = {
            "schema": PLAN_SCHEMA,
            "labels": {"workload": "csa", "seed": 1, "tags": ["a", "b"]},
            "interval": {"graph_launch": True},
            "buffers": {
                "buf_a": {"base": 256, "bytes": 1024},
                "buf_b": {"base": 2048, "bytes": 1024},
            },
            "templates": {
                "alpha": {
                    "threads": 64,
                    "regs_per_thread": 24,
                    "static_smem": 0,
                    "dynamic_smem": 128,
                    "roles": [
                        {
                            "warps": 2,
                            "program": [
                                {
                                    "op": "load",
                                    "unit": "fma",
                                    "buffer": "buf_a",
                                    "bytes": 4,
                                    "lanes": 32,
                                    "address": {"offset": 0, "cta": 256, "warp": 128, "lane": 4, "loop": []},
                                    "after": [],
                                    "token": "tok_x",
                                },
                                {"op": "barrier", "id": 0, "warps": 2},
                                {"op": "wait", "tokens": ["tok_x"]},
                            ],
                        }
                    ],
                },
                "beta": {
                    "threads": 32,
                    "regs_per_thread": 16,
                    "static_smem": 0,
                    "dynamic_smem": 0,
                    "roles": [{"warps": 1, "program": []}],
                },
            },
            "grids": [
                {"id": "first_grid", "stream": 0, "after": [], "template": "beta", "ctas": 1},
                {"id": "second_grid", "stream": 1, "after": ["first_grid"], "template": "alpha", "ctas": 2},
            ],
        }
        plan_b = {
            "schema": PLAN_SCHEMA,
            "labels": {"tags": ["z"], "different": 999},
            "interval": {"graph_launch": True},
            "buffers": {
                "m_second": {"base": 2048, "bytes": 1024},
                "a_first": {"base": 256, "bytes": 1024},
            },
            "templates": {
                "zzz_renamed_alpha": copy.deepcopy(plan_a["templates"]["alpha"]),
                "aaa_renamed_beta": copy.deepcopy(plan_a["templates"]["beta"]),
            },
            "grids": [
                {"id": "g_one", "stream": 0, "after": [], "template": "aaa_renamed_beta", "ctas": 1},
                {"id": "g_two", "stream": 1, "after": ["g_one"], "template": "zzz_renamed_alpha", "ctas": 2},
            ],
        }
        plan_b["templates"]["zzz_renamed_alpha"]["roles"][0]["program"][0]["buffer"] = "a_first"
        plan_b["templates"]["zzz_renamed_alpha"]["roles"][0]["program"][0]["token"] = "renamed_tok"
        plan_b["templates"]["zzz_renamed_alpha"]["roles"][0]["program"][2]["tokens"] = ["renamed_tok"]

        low_a = lower(plan_a, prof)
        low_b = lower(plan_b, prof)
        self.assertEqual(low_a, low_b)
        self.assertNotEqual(plan_digest(plan_a), plan_digest(plan_b))

    def test_read_lowered_rejects_malformed_inputs(self):
        valid_text = lower(make_test_plan(), make_test_profile())
        mem_text = lower(make_memory_plan(), make_test_profile())

        # Missing / misordered header / old v2 header
        with self.assertRaises(LowerError):
            read_lowered("\n".join(valid_text.splitlines()[1:]) + "\n")
        with self.assertRaises(LowerError):
            read_lowered("profile 1\nandante.sm120.lowered.v3\n")
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("andante.sm120.lowered.v3\n", "andante.sm120.lowered.v2\n"))

        # Unknown tag / wrong field count
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("end\n", "bogus 1\nend\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("units 3\n", "units 3 9\n"))

        # Out-of-range template/unit/buffer indices
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("grid 0 0 4 0\n", "grid 0 1 4 0\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("op 0 0 2 0 0 0\n", "op 0 9 2 0 0 0\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace("op 4 0 1 0 0 0\n", "op 4 0 5 0 0 0\n"))

        # Loop body overflow & trailing text & non-LF/spacing
        bad_loop = valid_text.replace("op 0 2 1 -1 0 0\n", "op 3 2 5 -1 0 0\n")
        with self.assertRaises(LowerError):
            read_lowered(bad_loop)
        with self.assertRaises(LowerError):
            read_lowered(valid_text + "extra 1\n")
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("end\n", "end\r\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("units 3\n", "units  3\n"))

        # Reused token slot / out-of-scope token slot / leading zero
        golden_like = lower(
            {
                "schema": PLAN_SCHEMA,
                "labels": {},
                "interval": {"graph_launch": False},
                "buffers": {},
                "templates": {
                    "t": {
                        "threads": 32,
                        "regs_per_thread": 16,
                        "static_smem": 0,
                        "dynamic_smem": 0,
                        "roles": [
                            {
                                "warps": 1,
                                "program": [
                                    {
                                        "op": "loop",
                                        "count": 2,
                                        "body": [
                                            {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "a"}
                                        ],
                                    },
                                    {
                                        "op": "loop",
                                        "count": 2,
                                        "body": [
                                            {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "a"}
                                        ],
                                    },
                                ],
                            }
                        ],
                    }
                },
                "grids": [{"id": "g", "stream": 0, "after": [], "template": "t", "ctas": 1}],
            },
            make_test_profile(),
        )
        with self.assertRaises(LowerError):
            read_lowered(golden_like.replace("op 0 0 1 1 0 0", "op 0 0 1 0 0 0"))
        with self.assertRaises(LowerError):
            read_lowered(golden_like.replace("op 0 0 1 1 0 0", "op 0 0 1 1 0 1 0"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("units 3\n", "units 03\n"))

        # Non-divisible regs_per_sm / partitions and per-partition register budget
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("profile 2500 4 4 32 ", "profile 2500 4 3 32 "))
        bad_part_lowered = valid_text.replace(
            "template 64 32 1024 0 2 5\nrole 1 0 3\nrole 1 3 2\n",
            "template 320 192 1024 0 2 5\nrole 5 0 3\nrole 5 3 2\n",
        ).replace(
            "op 2 0 2 -1 0 0\n",
            "op 2 0 10 -1 0 0\n",
        )
        with self.assertRaises(LowerError):
            read_lowered(bad_part_lowered)

        # Lowered integers > 2^31 - 1, barriers_per_cta > 1024, v3 profile & interval checks
        over_i32 = str(1 << 31)
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace(" 16 10 5 32768 1 3 0 2 20\n", " 1025 10 5 32768 1 3 0 2 20\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace(" 16 10 5 32768 1 3 0 2 20\n", " 16 10 5 0 1 3 0 2 20\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace(" 16 10 5 32768 1 3 0 2 20\n", " 16 10 5 32768 1 3 0 -1 20\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace(" 16 10 5 32768 1 3 0 2 20\n", f" 16 10 5 32768 1 3 0 2 {over_i32}\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace(" 16 10 5 32768 1 3 0 2 20\n", " 16 10 5 32768 1 3 0\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("interval 0\n", ""))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("interval 0\n", "interval 2\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("interval 0\n", "interval -1\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("interval 0\n", "interval 0 1\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("grid 0 0 4 0\n", f"grid 0 0 {over_i32} 0\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("op 0 0 2 0 0 0\n", f"op 0 0 {over_i32} 0 0 0\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("unit 0 2 1 4\n", f"unit 0 2 1 {over_i32}\n"))

        # Memory line bounds/alignment/xor7/writeback/SM-q16/DRAM row-bank/window checks in read_lowered
        self.assertEqual(read_lowered(mem_text.replace(" 16 8 8 0 ", " 1024 8 8 0 ")).memory.l2_mshrs, 1024)
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 16 8 8 0 ", " 1025 8 8 0 "))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 32768 16384 64 4 16 1024 327680 8\n", " 0 16384 64 4 16 1024 327680 8\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 32768 16384 64 4 16 1024 327680 8\n", " 32768 -1 64 4 16 1024 327680 8\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 32768 16384 64 4 16 1024 327680 8\n", " 32768 16384 31 4 16 1024 327680 8\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 8 0 2 12 ", " 8 1 2 12 "))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace("memory 2000 4 16 ", "memory 2000 6 16 "))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 131072 32768 16384 64 ", f" {over_i32} 32768 16384 64 "))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 32768 16384 64 4 16 1024 327680 8\n", " 2 64 4 16 1024 327680\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 32768 16384 64 4 16 1024 327680 8\n", " 32768 16384 64 3 16 1024 327680 8\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 32768 16384 64 4 16 1024 327680 8\n", " 32768 16384 64 4 0 1024 327680 8\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 32768 16384 64 4 16 1024 327680 8\n", " 32768 16384 64 4 16 64 327680 8\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 32768 16384 64 4 16 1024 327680 8\n", " 32768 16384 64 4 16 384 327680 8\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 32768 16384 64 4 16 1024 327680 8\n", " 32768 16384 64 4 16 1024 -1 8\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 32768 16384 64 4 16 1024 327680 8\n", f" 32768 16384 64 4 16 1024 {over_i32} 8\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 32768 16384 64 4 16 1024 327680 8\n", " 32768 16384 64 4 16 1024 327680 -1\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace(" 32768 16384 64 4 16 1024 327680 8\n", " 32768 16384 64 4 16 1024 327680 1025\n"))

        # Buffer 2^47 allowed, > 2^47 rejected, unaligned/overlapping rejected
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace("buffer 4096 1024\n", "buffer 4097 1024\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace("buffer 4096 1024\n", "buffer 8192 256\n"))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace("buffer 8192 1024\n", f"buffer {MAX_ADDR + 256} 256\n"))

        # mem missing, wrong depth, unaligned coef, > 2^47 coef, out-of-bounds affine
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace("mem 4 32 0 256 128 4 1 512\n", "", 1))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace("mem 4 32 0 256 128 4 1 512\n", "mem 4 32 0 256 128 4 0\n", 1))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace("mem 4 32 0 256 128 4 1 512\n", "mem 4 32 2 256 128 4 1 512\n", 1))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace("mem 4 32 0 256 128 4 1 512\n", f"mem 4 32 0 256 128 4 1 {MAX_ADDR + 4}\n", 1))
        with self.assertRaises(LowerError):
            read_lowered(mem_text.replace("mem 4 32 0 256 128 4 1 512\n", "mem 4 32 512 256 128 4 1 512\n", 1))
        # Unused template in lowered text rejected
        with self.assertRaises(LowerError):
            read_lowered(
                mem_text.replace(
                    "templates 1\n",
                    "templates 2\n",
                ).replace(
                    "grids 1\n",
                    "template 32 16 0 0 1 0\nrole 1 0 0\ngrids 1\n",
                )
            )


class TestPredictAndCLI(unittest.TestCase):
    def test_predict_with_stub_engine_and_label_invariance(self):
        prof = make_test_profile()
        plan_a = make_memory_plan()
        plan_b = copy.deepcopy(plan_a)
        plan_b["labels"] = {"renamed": True}
        plan_b["templates"]["renamed_tmpl"] = plan_b["templates"].pop("t_mem")
        plan_b["grids"][0]["id"] = "renamed_grid"
        plan_b["grids"][0]["template"] = "renamed_tmpl"

        engine_out = {
            "schema": ENGINE_OUTPUT_SCHEMA,
            "cycles": 125,
            "grids": [{"start": 10, "end": 125}],
            "templates": [
                {
                    "occupancy": 16,
                    "limit": "blocks",
                    "stalls": {
                        "launch": 40,
                        "issued": 24,
                        "dependency": 12,
                        "barrier": 8,
                        "memory_queue": 4,
                        "unit_busy": 0,
                        "issue_slot": 4,
                    },
                }
            ],
            "ctas_per_sm": [1, 1, 0, 0],
            "peak_resident_ctas": 2,
            "memory": {
                "useful_bytes": 1280,
                "load_sectors": 40,
                "store_sectors": 16,
                "l2_hits": 8,
                "l2_merges": 4,
                "l2_misses": 28,
                "retries": 2,
                "dram_read_sectors": 28,
                "dram_write_sectors": 0,
            },
        }

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stub_ok = tmp_path / "stub-engine-ok"
            stub_ok.write_text(
                f"#!{sys.executable}\n"
                f"import json\n"
                f"print(json.dumps({engine_out!r}))\n",
                encoding="utf-8",
            )
            stub_ok.chmod(stub_ok.stat().st_mode | stat.S_IXUSR)

            pred_a = predict_plan(plan_a, prof, engine_path=stub_ok)
            pred_b = predict_plan(plan_b, prof, engine_path=stub_ok)

            expected_keys = [
                "schema",
                "plan_sha256",
                "profile_sha256",
                "lowered_sha256",
                "engine_sha256",
                "cycles",
                "microseconds",
                "grids",
                "templates",
                "ctas_per_sm",
                "peak_resident_ctas",
                "memory",
            ]
            self.assertEqual(list(pred_a.keys()), expected_keys)
            self.assertEqual(pred_a["schema"], PREDICTION_SCHEMA)
            self.assertEqual(pred_a["cycles"], 125)
            self.assertEqual(pred_a["microseconds"], 125 / 2500)
            self.assertEqual(pred_a["memory"], engine_out["memory"])
            self.assertEqual(pred_a["engine_sha256"], hashlib.sha256(stub_ok.read_bytes()).hexdigest())
            self.assertEqual(pred_a["lowered_sha256"], hashlib.sha256(lower(plan_a, prof).encode("ascii")).hexdigest())

            self.assertNotEqual(pred_a["plan_sha256"], pred_b["plan_sha256"])
            for k in expected_keys:
                if k != "plan_sha256":
                    self.assertEqual(pred_a[k], pred_b[k])

            stub_fail = tmp_path / "stub-engine-fail"
            stub_fail.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "sys.stderr.write('deadlock at cycle 42: barrier 0\\n')\n"
                "sys.exit(2)\n",
                encoding="utf-8",
            )
            stub_fail.chmod(stub_fail.stat().st_mode | stat.S_IXUSR)
            with self.assertRaises(EngineError) as cm:
                predict_plan(plan_a, prof, engine_path=stub_fail)
            self.assertIn("deadlock at cycle 42", str(cm.exception))

    def test_cli_lower_and_occupancy(self):
        repo_root = Path(__file__).resolve().parents[3]
        cli = [sys.executable, "-B", "-m", "model.sm120"]
        prof = make_test_profile()
        plan = make_test_plan()

        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            plan_path = tmp_path / "plan.json"
            prof_path = tmp_path / "profile.json"
            lowered_path = tmp_path / "lowered.txt"
            occ_path = tmp_path / "occupancy.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            prof_path.write_text(json.dumps(prof), encoding="utf-8")

            subprocess.run(
                [*cli, "lower", str(plan_path), str(prof_path), str(lowered_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(lowered_path.read_text(encoding="utf-8"), lower(plan, prof))

            dup = subprocess.run(
                [*cli, "lower", str(plan_path), str(prof_path), str(lowered_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(dup.returncode, 0)

            stdout_lower = subprocess.run(
                [*cli, "lower", str(plan_path), str(prof_path), "-"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(stdout_lower.stdout, lowered_path.read_text(encoding="utf-8"))

            occ_run = subprocess.run(
                [*cli, "occupancy", str(plan_path), str(prof_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            occ_json = json.loads(occ_run.stdout)
            self.assertEqual(
                occ_json,
                {"templates": [{"id": "t_main", "occupancy": 16, "limit": "blocks"}]},
            )
            subprocess.run(
                [*cli, "occupancy", str(plan_path), str(prof_path), str(occ_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(occ_path.read_text(encoding="utf-8")), occ_json)

    def test_ensure_engine_binary_rebuilds_when_missing_or_stale(self):
        with TemporaryDirectory() as tmp:
            rt_dir = Path(tmp) / "runtime"
            (rt_dir / "tests").mkdir(parents=True)
            (rt_dir / "build").mkdir(parents=True)
            cpp = rt_dir / "engine.cpp"
            hpp = rt_dir / "engine.hpp"
            test_cpp = rt_dir / "tests" / "test_main.cpp"
            build_sh = rt_dir / "build.sh"
            bin_path = rt_dir / "build" / "sm120-engine"
            count_file = rt_dir / "build_count.txt"

            cpp.write_text("// engine\n", encoding="utf-8")
            hpp.write_text("// header\n", encoding="utf-8")
            test_cpp.write_text("// test\n", encoding="utf-8")
            build_dir = rt_dir / "build"
            build_sh.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                f"echo build >> '{count_file}'\n"
                f"mkdir -p '{build_dir}'\n"
                f"printf '#!/bin/sh\\necho ok\\n' > '{bin_path}'\n"
                f"chmod +x '{bin_path}'\n",
                encoding="utf-8",
            )

            with mock.patch.object(predict_mod, "DEFAULT_RUNTIME_DIR", rt_dir), mock.patch.object(
                predict_mod, "DEFAULT_ENGINE_PATH", bin_path
            ), mock.patch.object(predict_mod, "DEFAULT_BUILD_SCRIPT", build_sh):
                self.assertEqual(ensure_engine_binary(), bin_path)
                self.assertEqual(len(count_file.read_text(encoding="utf-8").splitlines()), 1)

                base_ns = max(p.stat().st_mtime_ns for p in (cpp, hpp, test_cpp, build_sh)) + 2_000_000_000
                os.utime(bin_path, ns=(base_ns, base_ns))
                self.assertEqual(ensure_engine_binary(), bin_path)
                self.assertEqual(len(count_file.read_text(encoding="utf-8").splitlines()), 1)

                os.utime(cpp, ns=(base_ns + 1_000_000_000, base_ns + 1_000_000_000))
                ensure_engine_binary()
                self.assertEqual(len(count_file.read_text(encoding="utf-8").splitlines()), 2)

                base_ns += 4_000_000_000
                os.utime(bin_path, ns=(base_ns, base_ns))
                os.utime(hpp, ns=(base_ns + 1_000_000_000, base_ns + 1_000_000_000))
                ensure_engine_binary()
                self.assertEqual(len(count_file.read_text(encoding="utf-8").splitlines()), 3)

                base_ns += 4_000_000_000
                os.utime(bin_path, ns=(base_ns, base_ns))
                os.utime(build_sh, ns=(base_ns + 1_000_000_000, base_ns + 1_000_000_000))
                ensure_engine_binary()
                self.assertEqual(len(count_file.read_text(encoding="utf-8").splitlines()), 4)

    def test_predict_native_smoke(self):
        if not DEFAULT_ENGINE_PATH.is_file() and not DEFAULT_BUILD_SCRIPT.is_file():
            self.skipTest(
                f"SM120 C++ engine binary ({DEFAULT_ENGINE_PATH}) and build script "
                f"({DEFAULT_BUILD_SCRIPT}) are not present"
            )
        try:
            ensure_engine_binary()
        except EngineError as exc:
            self.skipTest(f"SM120 C++ engine binary could not be built: {exc}")

        pred = predict_plan(make_test_plan(), make_test_profile())
        self.assertEqual(pred["schema"], PREDICTION_SCHEMA)
        self.assertGreater(pred["cycles"], 0)
        self.assertEqual(pred["microseconds"], pred["cycles"] / 2500)


class TestV4ProfileAndV5PlanValidation(unittest.TestCase):
    def _make_v4_profile(self) -> dict[str, object]:
        prof = copy.deepcopy(make_test_profile())
        prof["schema"] = PROFILE_SCHEMA_V4
        prof["l1_smem_total_bytes"] = _entry(131072, "bytes")
        prof["l1_sets"] = _entry(64, "count")
        prof["l1_ways"] = _entry(4, "count")
        prof["l1_hit_cycles"] = _entry(28, "cycles")
        units = prof["units"]["value"]
        units["ldst"] = {
            "scope": "partition",
            "count": 1,
            "interval": 1,
            "latency": 4,
            "resource": "lsu",
        }
        units["smem"] = {
            "scope": "partition",
            "count": 1,
            "interval": 2,
            "latency": 8,
            "resource": "lsu",
        }
        return prof

    def _make_v4_plan(self) -> dict[str, object]:
        plan = copy.deepcopy(make_memory_plan())
        plan["schema"] = PLAN_SCHEMA_V4
        plan["arrays"] = {}
        plan["templates"]["t_mem"]["panel_slots"] = 0
        for role in plan["templates"]["t_mem"]["roles"]:
            for op in role["program"]:
                if op["op"] == "loop":
                    for sub in op["body"]:
                        sub["address"]["gather"] = None
                elif op["op"] in ("load", "store"):
                    op["address"]["gather"] = None
        return plan

    def _make_v5_plan(self, *, cache: str = "cg") -> dict[str, object]:
        return {
            "schema": PLAN_SCHEMA_V5,
            "labels": {"workload": "v5-check"},
            "interval": {"graph_launch": False},
            "arrays": {},
            "buffers": {"src": {"base": 4096, "bytes": 4096}},
            "templates": {
                "t_v5": {
                    "threads": 64,
                    "regs_per_thread": 32,
                    "static_smem": 256,
                    "dynamic_smem": 0,
                    "panel_slots": 0,
                    "roles": [
                        {
                            "warps": 1,
                            "program": [
                                {
                                    "op": "load",
                                    "unit": "fma",
                                    "buffer": "src",
                                    "bytes": 4,
                                    "cache": cache,
                                    "lanes": 32,
                                    "address": {
                                        "offset": 0,
                                        "cta": 256,
                                        "warp": 128,
                                        "lane": 4,
                                        "loop": [],
                                        "gather": None,
                                    },
                                    "after": [],
                                    "token": "gld",
                                },
                                {
                                    "op": "shuffle",
                                    "unit": "fma",
                                    "n": 2,
                                    "after": ["gld"],
                                    "token": "shf",
                                },
                                {
                                    "op": "shared_load",
                                    "unit": "fma",
                                    "bytes": 4,
                                    "lanes": 32,
                                    "n": 1,
                                    "address": {
                                        "offset": 0,
                                        "warp": 128,
                                        "lane": 4,
                                        "loop": [],
                                    },
                                    "after": ["shf"],
                                    "token": "sld",
                                },
                                {
                                    "op": "atomic",
                                    "unit": "special",
                                    "bytes": 8,
                                    "lanes": 4,
                                    "n": 1,
                                    "address": {
                                        "offset": 64,
                                        "warp": 0,
                                        "lane": 8,
                                        "loop": [],
                                    },
                                    "after": ["sld"],
                                    "token": None,
                                },
                            ],
                        },
                        {"warps": 1, "program": []},
                    ],
                }
            },
            "grids": [{"id": "g0", "stream": 0, "after": [], "template": "t_v5", "ctas": 2}],
        }

    def test_profile_v4_shared_resource_and_l1_validation(self):
        prof_v4 = self._make_v4_profile()
        parsed = validate_profile(prof_v4)
        self.assertEqual(parsed.schema, PROFILE_SCHEMA_V4)
        self.assertEqual(parsed.resource_indices(), {"fma": 0, "lsu": 1, "special": 2, "tensor": 3})

        bad_scope = copy.deepcopy(prof_v4)
        bad_scope["units"]["value"]["smem"]["scope"] = "sm"
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_scope)
        self.assertIn("lsu", str(cm.exception))
        self.assertIn("scope", str(cm.exception))

        bad_count = copy.deepcopy(prof_v4)
        bad_count["units"]["value"]["smem"]["count"] = 2
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_count)
        self.assertIn("lsu", str(cm.exception))
        self.assertIn("count", str(cm.exception))

        bad_v3_res = copy.deepcopy(make_test_profile())
        bad_v3_res["units"]["value"]["fma"]["resource"] = "alu"
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_v3_res)
        self.assertIn("resource", str(cm.exception))

        bad_v4_sets = copy.deepcopy(prof_v4)
        bad_v4_sets["l1_sets"] = _entry(63, "count")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_v4_sets)
        self.assertIn("l1_sets", str(cm.exception))

    def test_six_plan_profile_lowering_combinations_and_contiguous_resource_ids(self):
        prof_v3 = make_test_profile()
        prof_v4 = self._make_v4_profile()
        plan_v3 = make_memory_plan()
        plan_v4 = self._make_v4_plan()
        plan_v5_cg = self._make_v5_plan(cache="cg")
        plan_v5_ca = self._make_v5_plan(cache="ca")

        combos = (
            (plan_v3, prof_v3, LOWERED_SCHEMA),
            (plan_v4, prof_v3, LOWERED_SCHEMA_V4),
            (plan_v5_cg, prof_v3, LOWERED_SCHEMA_V5),
            (plan_v3, prof_v4, LOWERED_SCHEMA_V5),
            (plan_v4, prof_v4, LOWERED_SCHEMA_V5),
            (plan_v5_ca, prof_v4, LOWERED_SCHEMA_V5),
        )
        for plan, prof, expected_schema in combos:
            text = lower(plan, prof)
            self.assertTrue(text.startswith(expected_schema + "\n"), expected_schema)
            parsed = read_lowered(text)
            self.assertEqual(parsed.schema, expected_schema)
            self.assertEqual(format_lowered(parsed), text)

        l_53 = lower(plan_v5_cg, prof_v3)
        self.assertIn("\nl1 0 1 1 1\n", l_53)

        l_34 = lower(plan_v3, prof_v4)
        self.assertIn("\nl1 131072 64 4 28\n", l_34)
        self.assertIn("\narrays 0\n", l_34)
        self.assertIn("\nunit 0 1 1 4 1\nunit 0 1 2 8 1\n", l_34)

        l_54 = lower(plan_v5_ca, prof_v4)
        self.assertIn("\nop 4 0 0 0 1 0\n", l_54)

        # Reject non-contiguous resource_id gap (e.g. resource_id 2 skipped when max_rid=4)
        gap_text = l_34.replace("\nunit 1 1 2 12 2\n", "\nunit 1 1 2 12 4\n")
        with self.assertRaises(LowerError) as cm:
            read_lowered(gap_text)
        self.assertIn("contiguous", str(cm.exception))

    def test_v5_validation_rejections_and_unsupported_op_messages(self):
        prof_v3 = make_test_profile()
        prof_v4 = self._make_v4_profile()
        plan_v5_ca = self._make_v5_plan(cache="ca")

        with self.assertRaises(PlanError) as cm:
            validate_plan(plan_v5_ca, profile=prof_v3)
        self.assertIn(PROFILE_SCHEMA_V4, str(cm.exception))

        prof_zero_l1 = copy.deepcopy(prof_v4)
        prof_zero_l1["l1_smem_total_bytes"] = _entry(0, "bytes")
        with self.assertRaises(PlanError) as cm:
            validate_plan(plan_v5_ca, profile=prof_zero_l1)
        self.assertIn("l1_smem_total_bytes", str(cm.exception))

        # cache key rejected on v5 store, v5 cp_async, and v4 load
        bad_store = self._make_v5_plan(cache="cg")
        bad_store["templates"]["t_v5"]["roles"][0]["program"].append(
            {
                "op": "store",
                "unit": "fma",
                "buffer": "src",
                "bytes": 4,
                "cache": "cg",
                "lanes": 1,
                "address": {"offset": 0, "cta": 0, "warp": 0, "lane": 0, "loop": [], "gather": None},
                "after": [],
                "token": None,
            }
        )
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_store)
        self.assertIn("cache", str(cm.exception))

        bad_cp = self._make_v5_plan(cache="cg")
        bad_cp["templates"]["t_v5"]["panel_slots"] = 1
        bad_cp["templates"]["t_v5"]["roles"][0]["program"].append(
            {
                "op": "cp_async",
                "unit": "fma",
                "buffer": "src",
                "bytes": 4,
                "cache": "cg",
                "lanes": 1,
                "address": {"offset": 0, "cta": 0, "warp": 0, "lane": 0, "loop": [], "gather": None},
                "slot": {"base": 0, "warp": 0, "loop": -1, "offset": 0, "mod": 1},
                "after": [],
                "token": None,
            }
        )
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_cp)
        self.assertIn("cache", str(cm.exception))

        bad_v4_load = self._make_v4_plan()
        bad_v4_load["templates"]["t_mem"]["roles"][1]["program"][0]["cache"] = "cg"
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_v4_load)
        self.assertIn("cache", str(cm.exception))

        # atomic bytes=16, unaligned smem, negative reachable smem address
        bad_atomic = self._make_v5_plan(cache="cg")
        bad_atomic["templates"]["t_v5"]["roles"][0]["program"][3]["bytes"] = 16
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_atomic)
        self.assertIn("bytes=16", str(cm.exception))

        bad_smem_align = self._make_v5_plan(cache="cg")
        bad_smem_align["templates"]["t_v5"]["roles"][0]["program"][2]["address"]["offset"] = 2
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_smem_align)
        self.assertIn("Unaligned", str(cm.exception))

        bad_smem_neg = self._make_v5_plan(cache="cg")
        bad_smem_neg["templates"]["t_v5"]["roles"][0]["program"][2]["address"]["offset"] = -4
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_smem_neg)
        self.assertIn("negative", str(cm.exception))

        # Exact unsupported operation errors in v3 and v4
        for bad_op in ("cp_async", "panel_acquire", "panel_commit", "panel_wait", "panel_release", "shuffle", "shared_load", "shared_store", "atomic"):
            v3_bad = make_test_plan()
            v3_bad["templates"]["t_main"]["roles"][1]["program"].append({"op": bad_op})
            with self.assertRaises(PlanError) as cm:
                validate_plan(v3_bad)
            self.assertEqual(
                str(cm.exception),
                f"unsupported operation {bad_op} at template t_main role 1 op 2",
            )

        for bad_op in ("shuffle", "shared_load", "shared_store", "atomic"):
            v4_bad = self._make_v4_plan()
            v4_bad["templates"]["t_mem"]["roles"][1]["program"].append({"op": bad_op})
            with self.assertRaises(PlanError) as cm:
                validate_plan(v4_bad)
            self.assertEqual(
                str(cm.exception),
                f"unsupported operation {bad_op} at template t_mem role 1 op 1",
            )

    def test_prediction_v3_schema_dispatch(self):
        prof_v4 = self._make_v4_profile()
        plan_v5 = self._make_v5_plan(cache="ca")
        out_v3 = {
            "schema": ENGINE_OUTPUT_SCHEMA_V3,
            "cycles": 40,
            "grids": [{"start": 0, "end": 40}],
            "templates": [
                {
                    "occupancy": 16,
                    "limit": "blocks",
                    "stalls": {
                        "launch": 0,
                        "issued": 10,
                        "dependency": 0,
                        "barrier": 0,
                        "memory_queue": 0,
                        "unit_busy": 0,
                        "issue_slot": 0,
                    },
                }
            ],
            "ctas_per_sm": [2, 0, 0, 0],
            "peak_resident_ctas": 2,
            "memory": {
                "l1_hits": 2,
                "l1_merges": 1,
                "l1_misses": 1,
                "useful_bytes": 128,
                "load_sectors": 1,
                "store_sectors": 0,
                "l2_hits": 0,
                "l2_merges": 0,
                "l2_misses": 1,
                "retries": 0,
                "dram_read_sectors": 1,
                "dram_write_sectors": 0,
            },
        }
        with TemporaryDirectory() as tmp:
            stub = Path(tmp) / "stub-v3"
            stub.write_text(
                f"#!{sys.executable}\nimport json\nprint(json.dumps({out_v3!r}))\n",
                encoding="utf-8",
            )
            stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
            pred = predict_plan(plan_v5, prof_v4, engine_path=stub)
            self.assertEqual(pred["schema"], PREDICTION_SCHEMA_V3)
            self.assertEqual(
                list(pred["memory"])[:3],
                ["l1_hits", "l1_merges", "l1_misses"],
            )
            with self.assertRaises(EngineError):
                predict_plan(make_test_plan(), make_test_profile(), engine_path=stub)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for SM120 board profile, execution plan, lowering, occupancy and prediction."""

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
from ..predict import DEFAULT_BUILD_SCRIPT, DEFAULT_ENGINE_PATH


def _entry(value: object, unit: str, source: str = "assumption", evidence: str = "") -> dict[str, object]:
    return {"value": value, "unit": unit, "source": source, "evidence": evidence}


def make_test_profile() -> dict[str, object]:
    """Build a valid synthetic andante.sm120.profile.v1 dictionary."""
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
        "cta_dispatch_per_cycle": _entry(2, "count"),
        "issue_per_partition": _entry(1, "count"),
        "barrier_release_cycles": _entry(3, "cycles"),
        "arbitration": _entry("oldest", "policy"),
        "units": _entry(
            {
                "tensor": {"scope": "partition", "count": 1, "interval": 4, "latency": 16},
                "fma": {"scope": "partition", "count": 2, "interval": 1, "latency": 4},
                "special": {"scope": "sm", "count": 1, "interval": 2, "latency": 12},
            },
            "table",
        ),
    }


def make_test_plan() -> dict[str, object]:
    """Build a valid minimal andante.sm120.plan.v1 dictionary."""
    return {
        "schema": PLAN_SCHEMA,
        "labels": {"workload": "tiny", "note": "fixture"},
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


class TestProfileValidation(unittest.TestCase):
    def test_valid_profile_and_canonical_digest(self):
        p1 = make_test_profile()
        p2 = dict(reversed(list(p1.items())))
        prof1 = validate_profile(p1)
        prof2 = validate_profile(p2)
        self.assertEqual(prof1.core_mhz, 2500)
        self.assertEqual(prof1.sorted_unit_names(), ("fma", "special", "tensor"))
        self.assertEqual(prof1.unit_indices(), {"fma": 0, "special": 1, "tensor": 2})
        self.assertEqual(prof1.digest, prof2.digest)
        self.assertEqual(profile_digest(p1), prof1.digest)

    def test_wrong_clock_unit_and_non_mhz_values(self):
        # GHz float value with unit GHz
        bad_ghz_unit = make_test_profile()
        bad_ghz_unit["core_mhz"] = _entry(2.4, "GHz")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_ghz_unit)
        msg = str(cm.exception)
        self.assertIn("core_mhz", msg)
        self.assertIn("GHz", msg)
        self.assertIn("MHz", msg)

        # GHz float value with unit MHz
        bad_float = make_test_profile()
        bad_float["core_mhz"] = _entry(2.4, "MHz")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_float)
        self.assertIn("core_mhz", str(cm.exception))
        self.assertIn("MHz", str(cm.exception))

        # Hz integer value out of [100, 5000]
        bad_hz = make_test_profile()
        bad_hz["core_mhz"] = _entry(2400000000, "MHz")
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_hz)
        self.assertIn("core_mhz", str(cm.exception))
        self.assertIn("MHz", str(cm.exception))

        # Low integer out of [100, 5000]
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
        bad_schema["schema"] = "andante.sm120.profile.v0"
        with self.assertRaises(ProfileError) as cm:
            validate_profile(bad_schema)
        self.assertIn("schema", str(cm.exception))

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

        # Unit table validations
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

        # regs_per_sm must divide evenly by partitions_per_sm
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


class TestPlanValidationAndAdmission(unittest.TestCase):
    def test_unsupported_memory_ops_exact_message(self):
        for mem_op in ("load", "store", "cp_async", "atomic", "shuffle"):
            plan = make_test_plan()
            plan["templates"]["t_main"]["roles"][1]["program"].append(
                {"op": mem_op, "addr": "x"}
            )
            with self.assertRaises(PlanError) as cm:
                validate_plan(plan)
            self.assertEqual(
                str(cm.exception),
                f"unsupported operation {mem_op} at template t_main role 1 op 2",
            )

        # Nested inside a loop includes op path
        nested = make_test_plan()
        nested["templates"]["t_main"]["roles"][0]["program"].append(
            {"op": "loop", "count": 2, "body": [{"op": "load"}]}
        )
        with self.assertRaises(PlanError) as cm:
            validate_plan(nested)
        self.assertIn("unsupported operation load at template t_main role 0 op 3", str(cm.exception))

    def test_token_scoping_rules(self):
        # Undefined token in wait
        bad_wait = make_test_plan()
        bad_wait["templates"]["t_main"]["roles"][0]["program"] = [
            {"op": "wait", "tokens": ["missing"]}
        ]
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_wait)
        self.assertIn("Undefined token 'missing'", str(cm.exception))
        self.assertIn("template t_main role 0 op 0", str(cm.exception))

        # Undefined token in issue.after (and self-reference)
        bad_self = make_test_plan()
        bad_self["templates"]["t_main"]["roles"][0]["program"] = [
            {"op": "issue", "unit": "fma", "n": 1, "after": ["x"], "token": "x"}
        ]
        with self.assertRaises(PlanError) as cm:
            validate_plan(bad_self)
        self.assertIn("Undefined token 'x'", str(cm.exception))

        # Token defined in loop used after loop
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

        # Duplicate token in same scope
        dup = make_test_plan()
        dup["templates"]["t_main"]["roles"][0]["program"] = [
            {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "dup"},
            {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "dup"},
        ]
        with self.assertRaises(PlanError) as cm:
            validate_plan(dup)
        self.assertIn("Duplicate token 'dup'", str(cm.exception))

        # Shadowing outer token inside loop rejected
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

        # Sibling loops reusing the same token name ARE allowed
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

        # Empty program and empty loop body are allowed; wait.tokens must be non-empty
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

        # Duplicate tokens in issue.after and wait.tokens rejected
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
        # Barrier warps mismatch across roles
        mismatch = make_test_plan()
        mismatch["templates"]["t_main"]["roles"][1]["program"][0]["warps"] = 1
        with self.assertRaises(PlanError) as cm:
            validate_plan(mismatch)
        self.assertIn("barrier 0", str(cm.exception).lower())
        self.assertIn("warps", str(cm.exception))

        # Barrier warps > CTA warps
        prof = make_test_profile()
        too_many_warps = make_test_plan()
        too_many_warps["templates"]["t_main"]["roles"][0]["program"][2]["warps"] = 3
        too_many_warps["templates"]["t_main"]["roles"][1]["program"][0]["warps"] = 3
        with self.assertRaises(PlanError) as cm:
            validate_plan(too_many_warps, profile=prof)
        self.assertIn("exceeds CTA warps", str(cm.exception))

        # Barrier ID >= barriers_per_cta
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
        bad_role_sum["templates"]["t_main"]["threads"] = 96  # ceil(96/32) = 3 warps != 2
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

        # 1. max_threads_per_block
        p_threads = make_test_plan()
        p_threads["templates"]["t_main"]["threads"] = 1025
        with self.assertRaises(PlanError) as cm:
            validate_plan(p_threads, profile=prof)
        self.assertIn("t_main", str(cm.exception))
        self.assertIn("max_threads_per_block", str(cm.exception))

        # 2a. max_regs_per_thread
        p_regs_thread = make_test_plan()
        p_regs_thread["templates"]["t_main"]["regs_per_thread"] = 256
        with self.assertRaises(PlanError) as cm:
            validate_plan(p_regs_thread, profile=prof)
        self.assertIn("t_main", str(cm.exception))
        self.assertIn("max_regs_per_thread", str(cm.exception))

        # 2b. regs_per_sm / regs_per_partition (exceeds per-partition budget even when <= regs_per_sm)
        p_regs_sm = make_test_plan()
        p_regs_sm["templates"]["t_main"]["threads"] = 320  # 10 warps
        p_regs_sm["templates"]["t_main"]["regs_per_thread"] = 192  # rpw=6144; cta_regs=61440 <= 65536, but 4*(16384//6144)=8 < 10
        p_regs_sm["templates"]["t_main"]["roles"] = [{"warps": 10, "program": []}]
        with self.assertRaises(PlanError) as cm:
            validate_plan(p_regs_sm, profile=prof)
        self.assertIn("t_main", str(cm.exception))
        self.assertIn("regs_per_partition", str(cm.exception))

        # 2c. single-warp CTA where reg_per_warp > regs_per_partition
        prof_small_part = make_test_profile()
        prof_small_part["regs_per_sm"] = _entry(16384, "registers")  # 4096 per partition
        p_single_warp = make_test_plan()
        p_single_warp["templates"]["t_main"]["threads"] = 32  # 1 warp
        p_single_warp["templates"]["t_main"]["regs_per_thread"] = 129  # rpw=4352 > 4096
        p_single_warp["templates"]["t_main"]["roles"] = [{"warps": 1, "program": []}]
        with self.assertRaises(PlanError) as cm:
            validate_plan(p_single_warp, profile=prof_small_part)
        self.assertIn("t_main", str(cm.exception))
        self.assertIn("regs_per_partition", str(cm.exception))

        # 3. smem_per_block_optin
        p_optin = make_test_plan()
        p_optin["templates"]["t_main"]["static_smem"] = 98305
        with self.assertRaises(PlanError) as cm:
            validate_plan(p_optin, profile=prof)
        self.assertIn("t_main", str(cm.exception))
        self.assertIn("smem_per_block_optin", str(cm.exception))

        # 4. smem_per_sm including smem_reserved_per_block
        # optin=98304, reserved=1024 -> total 99328 <= 101376. Bump smem_per_sm to 99000 so reserved pushes CTA over SM limit.
        prof_tight_smem = make_test_profile()
        prof_tight_smem["smem_per_sm"] = _entry(99000, "bytes")
        p_sm_smem = make_test_plan()
        p_sm_smem["templates"]["t_main"]["static_smem"] = 98304
        with self.assertRaises(PlanError) as cm:
            validate_plan(p_sm_smem, profile=prof_tight_smem)
        self.assertIn("t_main", str(cm.exception))
        self.assertIn("smem_per_sm", str(cm.exception))

        # 5. max_warps_per_sm
        prof_tight_warps = make_test_profile()
        prof_tight_warps["max_warps_per_sm"] = _entry(16, "count")
        p_warps = make_test_plan()
        p_warps["templates"]["t_main"]["threads"] = 544  # 17 warps > 16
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
        # Base profile: max_blocks=16, max_warps=48, regs_per_sm=65536, reg_alloc_unit=256,
        # smem_per_sm=101376, smem_reserved_per_block=1024, smem_alloc_unit=128

        # 1. Register rounding to reg_alloc_unit per warp:
        # threads=64 (2 warps), regs_per_thread=65 -> raw=65*32=2080 -> ceil(2080/256)*256 = 2304 regs/warp -> 4608 regs/CTA
        # by_blocks=16, by_warps=48//2=24, by_regs=65536//4608=14, by_smem=101376//1024=99 -> (14, "regs")
        t_regs = {"threads": 64, "regs_per_thread": 65, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_regs, prof), (14, "regs"))

        # Contrast with regs_per_thread=64 -> raw=2048 (exact multiple of 256) -> 4096 regs/CTA
        # by_regs = 65536 // 4096 = 16 -> ties with by_blocks=16 -> "blocks" wins tie!
        t_regs_tie = {"threads": 64, "regs_per_thread": 64, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_regs_tie, prof), (16, "blocks"))

        # 2. Shared memory reserved per block + alloc unit rounding:
        # static=19000, dynamic=500 -> req=19500 + reserved=1024 = 20524 -> ceil(20524/128)*128 = 161*128 = 20608
        # by_smem = 101376 // 20608 = 4
        t_smem = {"threads": 64, "regs_per_thread": 16, "static_smem": 19000, "dynamic_smem": 500}
        self.assertEqual(occupancy(t_smem, prof), (4, "smem"))

        # 3. Blocks limit strictly smallest:
        # threads=32 (1 warp), regs=16 (512/CTA -> 128), smem=0+1024=1024 (-> 99) -> by_blocks=16
        t_blocks = {"threads": 32, "regs_per_thread": 16, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_blocks, prof), (16, "blocks"))

        # 4. Warps limit strictly smallest:
        # threads=256 (8 warps) -> by_warps=48//8=6; regs=16 -> 512*8=4096 -> 16; smem=1024 -> 99
        t_warps = {"threads": 256, "regs_per_thread": 16, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_warps, prof), (6, "warps"))

        # 5. Tie-break order: blocks -> warps -> regs -> smem
        # warps == regs == smem = 4 < blocks=16 -> "warps"
        # 12 warps -> by_warps=48//12=4.
        # regs=42 -> 42*32=1344 -> round256=1536 -> *12=18432 -> 65536//18432=3 (Wait: use regs=33 -> 1056->1280*12=15360 -> 65536//15360=4!)
        # smem: 101376//4=25344 -> static=24320 + reserved=1024 = 25344 -> by_smem=4
        t_tie_wrs = {"threads": 384, "regs_per_thread": 33, "static_smem": 24320, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_tie_wrs, prof), (4, "warps"))

        # regs == smem = 4 < warps=12 < blocks=16 -> "regs"
        # 4 warps (128 threads) -> by_warps=12; regs=100 -> 3200->3328*4=13312 -> 65536//13312=4; smem=24320+1024 -> 4
        t_tie_rs = {"threads": 128, "regs_per_thread": 100, "static_smem": 24320, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_tie_rs, prof), (4, "regs"))

        # Zero smem and zero reserved: smem cannot constrain occupancy
        prof_no_res = make_test_profile()
        prof_no_res["smem_reserved_per_block"] = _entry(0, "bytes")
        prof_no_res["smem_per_sm"] = _entry(0, "bytes")
        prof_no_res["smem_per_block_optin"] = _entry(0, "bytes")
        t_zero_smem = {"threads": 32, "regs_per_thread": 16, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t_zero_smem, prof_no_res), (16, "blocks"))

        # Unlaunchable template raises PlanError directly from occupancy()
        t_bad = {"threads": 1025, "regs_per_thread": 16, "static_smem": 0, "dynamic_smem": 0}
        with self.assertRaises(PlanError) as cm:
            occupancy(t_bad, prof)
        self.assertIn("max_threads_per_block", str(cm.exception))

    def test_per_partition_registers_distinguish_sm_wide_pool(self):
        # RTX 5090 sweep cases: 65536 regs / 4 partitions = 16384 regs/partition
        prof = make_test_profile()
        prof["max_blocks_per_sm"] = _entry(32, "count")

        # Case 1: threads=96 (3 warps), regs_per_thread=96 (rpw=3072)
        # Per-partition: floor(4 * floor(16384 / 3072) / 3) = floor(20 / 3) = 6 (SM-wide would give 7)
        t1 = {"threads": 96, "regs_per_thread": 96, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t1, prof), (6, "regs"))

        # Case 2: threads=32 (1 warp), regs_per_thread=112 (rpw=3584)
        # Per-partition: floor(4 * floor(16384 / 3584) / 1) = 16 (SM-wide would give 18)
        t2 = {"threads": 32, "regs_per_thread": 112, "static_smem": 0, "dynamic_smem": 0}
        self.assertEqual(occupancy(t2, prof), (16, "regs"))
        # With max_blocks_per_sm=16, blocks ties regs at 16 -> "blocks" wins tie
        self.assertEqual(occupancy(t2, make_test_profile()), (16, "blocks"))

        # Cross-check against direct greedy per-partition warp placement simulation on an empty SM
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
        # Note units keys in prof are ("tensor", "fma", "special") -> sorted indices: fma=0, special=1, tensor=2
        plan = {
            "schema": PLAN_SCHEMA,
            "labels": {"name": "golden-tiny"},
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
                "andante.sm120.lowered.v1",
                "profile 2500 4 4 32 1024 16 48 65536 255 256 101376 98304 1024 128 16 10 5 2 1 3 0",
                "units 3",
                "unit 0 2 1 4",
                "unit 1 1 2 12",
                "unit 0 1 4 16",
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

        # Round trip through read_lowered -> format_lowered
        parsed = read_lowered(actual)
        self.assertEqual(parsed.schema, LOWERED_SCHEMA)
        self.assertEqual(format_lowered(parsed), expected)

    def test_label_and_id_permutation_invariance(self):
        prof = make_test_profile()
        plan_a = {
            "schema": PLAN_SCHEMA,
            "labels": {"workload": "csa", "seed": 1, "tags": ["a", "b"]},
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
                                {"op": "issue", "unit": "fma", "n": 2, "after": [], "token": "tok_x"},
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
            "templates": {
                "zzz_renamed_alpha": copy.deepcopy(plan_a["templates"]["alpha"]),
                "aaa_renamed_beta": copy.deepcopy(plan_a["templates"]["beta"]),
            },
            "grids": [
                {"id": "g_one", "stream": 0, "after": [], "template": "aaa_renamed_beta", "ctas": 1},
                {"id": "g_two", "stream": 1, "after": ["g_one"], "template": "zzz_renamed_alpha", "ctas": 2},
            ],
        }
        # Also rename token IDs inside role 0
        plan_b["templates"]["zzz_renamed_alpha"]["roles"][0]["program"][0]["token"] = "renamed_tok"
        plan_b["templates"]["zzz_renamed_alpha"]["roles"][0]["program"][2]["tokens"] = ["renamed_tok"]

        low_a = lower(plan_a, prof)
        low_b = lower(plan_b, prof)
        self.assertEqual(low_a, low_b)
        self.assertNotEqual(plan_digest(plan_a), plan_digest(plan_b))

    def test_read_lowered_rejects_malformed_inputs(self):
        valid_text = lower(make_test_plan(), make_test_profile())

        # Missing / misordered header
        with self.assertRaises(LowerError):
            read_lowered("\n".join(valid_text.splitlines()[1:]) + "\n")
        with self.assertRaises(LowerError):
            read_lowered("profile 1\nandante.sm120.lowered.v1\n")

        # Unknown tag
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("end\n", "bogus 1\nend\n"))

        # Wrong field count
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("units 3\n", "units 3 9\n"))

        # Out-of-range template index in grid
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("grid 0 0 4 0\n", "grid 0 1 4 0\n"))

        # Out-of-range unit index in op
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("op 0 0 2 0 0 0\n", "op 0 9 2 0 0 0\n"))

        # Loop body overflow
        lines = valid_text.splitlines()
        # Replace second role's non-loop op with a loop whose body_count=5 (exceeds op_count=2)
        bad_loop = valid_text.replace("op 0 2 1 -1 0 0\n", "op 3 2 5 -1 0 0\n")
        with self.assertRaises(LowerError):
            read_lowered(bad_loop)

        # Trailing text after end
        with self.assertRaises(LowerError):
            read_lowered(valid_text + "extra 1\n")

        # Non-ASCII, CRLF, double spaces
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("end\n", "end\r\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("units 3\n", "units  3\n"))

        # Reused token slot within a role, and out-of-scope token slot after a loop
        golden_like = lower(
            {
                "schema": PLAN_SCHEMA,
                "labels": {},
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
        # Reusing slot 0 in second loop must fail
        with self.assertRaises(LowerError):
            read_lowered(golden_like.replace("op 0 0 1 1 0 0", "op 0 0 1 0 0 0"))
        # Referencing slot 0 (defined inside first loop) from second loop must fail
        with self.assertRaises(LowerError):
            read_lowered(golden_like.replace("op 0 0 1 1 0 0", "op 0 0 1 1 0 1 0"))
        # Leading zero integer token must fail
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("units 3\n", "units 03\n"))

        # Non-divisible regs_per_sm / partitions must fail in read_lowered
        with self.assertRaises(LowerError):
            read_lowered(
                valid_text.replace(
                    "profile 2500 4 4 32 ",
                    "profile 2500 4 3 32 ",
                )
            )

        # Template fitting SM-wide registers (61440 <= 65536) but exceeding per-partition budget (8 < 10 warps) fails
        bad_part_lowered = valid_text.replace(
            "template 64 32 1024 0 2 5\nrole 1 0 3\nrole 1 3 2\n",
            "template 320 192 1024 0 2 5\nrole 5 0 3\nrole 5 3 2\n",
        ).replace(
            "op 2 0 2 -1 0 0\n",
            "op 2 0 10 -1 0 0\n",
        )
        with self.assertRaises(LowerError):
            read_lowered(bad_part_lowered)

        # Lowered integers > 2^31 - 1 and barriers_per_cta > 1024 must fail in read_lowered
        over_i32 = str(1 << 31)
        with self.assertRaises(LowerError):
            read_lowered(
                valid_text.replace(
                    " 16 10 5 2 1 3 0\n",
                    " 1025 10 5 2 1 3 0\n",
                )
            )
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("grid 0 0 4 0\n", f"grid 0 0 {over_i32} 0\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("op 0 0 2 0 0 0\n", f"op 0 0 {over_i32} 0 0 0\n"))
        with self.assertRaises(LowerError):
            read_lowered(valid_text.replace("unit 0 2 1 4\n", f"unit 0 2 1 {over_i32}\n"))


class TestPredictAndCLI(unittest.TestCase):
    def test_predict_with_stub_engine_and_label_invariance(self):
        prof = make_test_profile()
        plan_a = make_test_plan()
        plan_b = copy.deepcopy(plan_a)
        plan_b["labels"] = {"renamed": True}
        plan_b["templates"]["renamed_tmpl"] = plan_b["templates"].pop("t_main")
        plan_b["grids"][0]["id"] = "renamed_grid"
        plan_b["grids"][0]["template"] = "renamed_tmpl"

        engine_out = {
            "schema": "andante.sm120.engine-output.v1",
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
                        "unit_busy": 0,
                        "issue_slot": 4,
                    },
                }
            ],
            "ctas_per_sm": [1, 1, 1, 1],
            "peak_resident_ctas": 4,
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
            ]
            self.assertEqual(list(pred_a.keys()), expected_keys)
            self.assertEqual(pred_a["schema"], PREDICTION_SCHEMA)
            self.assertEqual(pred_a["cycles"], 125)
            self.assertEqual(pred_a["microseconds"], 125 / 2500)
            self.assertEqual(pred_a["engine_sha256"], hashlib.sha256(stub_ok.read_bytes()).hexdigest())
            self.assertEqual(pred_a["lowered_sha256"], hashlib.sha256(lower(plan_a, prof).encode("ascii")).hexdigest())

            # Label/ID renaming changes plan_sha256 and nothing else
            self.assertNotEqual(pred_a["plan_sha256"], pred_b["plan_sha256"])
            for k in expected_keys:
                if k != "plan_sha256":
                    self.assertEqual(pred_a[k], pred_b[k])

            # Engine nonzero exit propagates stderr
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

            # lower to file and stdout
            subprocess.run(
                [*cli, "lower", str(plan_path), str(prof_path), str(lowered_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(lowered_path.read_text(encoding="utf-8"), lower(plan, prof))

            # mode "x" refuses overwrite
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

            # occupancy CLI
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
                # 1. Missing binary triggers build
                self.assertEqual(ensure_engine_binary(), bin_path)
                self.assertEqual(len(count_file.read_text(encoding="utf-8").splitlines()), 1)

                # Pin binary mtime ahead of all sources -> no rebuild
                base_ns = max(p.stat().st_mtime_ns for p in (cpp, hpp, test_cpp, build_sh)) + 2_000_000_000
                os.utime(bin_path, ns=(base_ns, base_ns))
                self.assertEqual(ensure_engine_binary(), bin_path)
                self.assertEqual(len(count_file.read_text(encoding="utf-8").splitlines()), 1)

                # 2. Newer .cpp triggers rebuild
                os.utime(cpp, ns=(base_ns + 1_000_000_000, base_ns + 1_000_000_000))
                ensure_engine_binary()
                self.assertEqual(len(count_file.read_text(encoding="utf-8").splitlines()), 2)

                # Reset binary newer again, then touch .hpp -> triggers rebuild
                base_ns += 4_000_000_000
                os.utime(bin_path, ns=(base_ns, base_ns))
                os.utime(hpp, ns=(base_ns + 1_000_000_000, base_ns + 1_000_000_000))
                ensure_engine_binary()
                self.assertEqual(len(count_file.read_text(encoding="utf-8").splitlines()), 3)

                # Reset binary newer again, then touch build.sh -> triggers rebuild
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

        # CLI predict round-trip to file and mode 'x' protection
        repo_root = Path(__file__).resolve().parents[3]
        cli = [sys.executable, "-B", "-m", "model.sm120"]
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            plan_path = tmp_path / "plan.json"
            prof_path = tmp_path / "profile.json"
            pred_path = tmp_path / "prediction.json"
            plan_path.write_text(json.dumps(make_test_plan()), encoding="utf-8")
            prof_path.write_text(json.dumps(make_test_profile()), encoding="utf-8")
            subprocess.run(
                [*cli, "predict", str(plan_path), str(prof_path), str(pred_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            cli_pred = json.loads(pred_path.read_text(encoding="utf-8"))
            self.assertEqual(cli_pred, pred)
            dup = subprocess.run(
                [*cli, "predict", str(plan_path), str(prof_path), str(pred_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(dup.returncode, 0)


if __name__ == "__main__":
    unittest.main()

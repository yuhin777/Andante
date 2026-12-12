"""Unit, C++/reference parity, admission wave-break, and locality control tests for CSA consumer schedules."""

from __future__ import annotations

import array
import copy
import hashlib
import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from typing import Any
import unittest

from ..frontend import (
    CSAConsumerConfig,
    build_csa_consumer_plan,
    check_csa,
    compile_csa_consumer_bundle,
)
from ..ir.bundle import CaptureError, read_bundle, write_bundle
from ..ir.lower import lower
from ..ir.plan import PlanError, load_plan
from ..predict import PREDICTION_SCHEMA, predict_plan
from .engine_fixtures import make_profile
from .fixtures import build_csa_spec
from .reference_engine import run as ref_run

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_DIR = REPO_ROOT / "model" / "sm120" / "runtime"
BUILD_SCRIPT = RUNTIME_DIR / "build.sh"
ENGINE_BIN = RUNTIME_DIR / "build" / "sm120-engine"

_CPP_BUILT: bool | None = None
_CPP_SKIP_REASON: str | None = None


def _has_cpp_compiler() -> bool:
    for compiler in ("c++", "g++", "clang++"):
        if shutil.which(compiler) is not None:
            return True
    return False


def _build_cpp_engine() -> None:
    global _CPP_BUILT, _CPP_SKIP_REASON
    if _CPP_BUILT is not None:
        return
    if not BUILD_SCRIPT.is_file():
        raise RuntimeError(f"Missing C++ build script at {BUILD_SCRIPT}")
    if not _has_cpp_compiler():
        _CPP_BUILT = False
        _CPP_SKIP_REASON = "No C++ compiler available to build sm120-engine"
        return
    proc = subprocess.run(
        ["bash", str(BUILD_SCRIPT)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not ENGINE_BIN.is_file():
        raise RuntimeError(
            f"Failed to build sm120-engine (exit {proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    _CPP_BUILT = True
    _CPP_SKIP_REASON = None


def _require_cpp(test: unittest.TestCase) -> None:
    _build_cpp_engine()
    if not _CPP_BUILT:
        test.skipTest(_CPP_SKIP_REASON or "sm120-engine not built")


def _synthetic_csa_profile(*, sms: int = 4) -> dict[str, Any]:
    """Build a synthetic assumption-only board profile that admits 1 CSA CTA per SM."""
    units = {
        "lsu": {"scope": "sm", "count": 1, "interval": 2, "latency": 8},
        "fma": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
        "imad": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
        "sfu": {"scope": "partition", "count": 1, "interval": 2, "latency": 8},
        "tensor_bf16": {"scope": "partition", "count": 1, "interval": 4, "latency": 16},
        "tensor_fp8": {"scope": "partition", "count": 1, "interval": 2, "latency": 12},
        "uniform": {"scope": "partition", "count": 1, "interval": 1, "latency": 2},
        "branch": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
    }
    return make_profile(
        core_mhz=1000,
        sms=sms,
        partitions_per_sm=4,
        warp_size=32,
        max_threads_per_block=1024,
        max_blocks_per_sm=24,
        max_warps_per_sm=48,
        regs_per_sm=65536,
        max_regs_per_thread=255,
        reg_alloc_unit=256,
        smem_per_sm=102400,
        smem_per_block_optin=101376,
        smem_reserved_per_block=1024,
        smem_alloc_unit=128,
        barriers_per_cta=16,
        grid_launch_cycles=100,
        cta_launch_cycles=10,
        cta_dispatch_q16=16384,
        issue_per_partition=1,
        barrier_release_cycles=4,
        barrier_cycles_per_warp=1,
        graph_launch_cycles=50,
        arbitration="oldest",
        units=units,
        l2_mhz=1000,
        dram_mhz=1000,
        l2_partitions=8,
        l2_sets=32,
        l2_ways=4,
        l2_mshrs=32,
        l2_merge_limit=8,
        l2_lookup_queue=16,
        l2_hash="linear",
        dram_channels=4,
        rop_cycles=4,
        return_cycles=4,
        dram_latency_q16=40 * 65536,
        dram_service_q16=1 * 65536,
        sm_sector_q16=16384,
        sm_line_q16=0,
        sm_queue_sectors=64,
        l2_writeback_entries=32,
        dram_banks=4,
        dram_row_bytes=2048,
        dram_row_miss_q16=4 * 65536,
        dram_row_window=8,
    )


def _expected_useful_bytes(lens: list[int], counts: list[int]) -> int:
    """Closed-form useful bytes for REPLICATE_H=2 CSA consumer schedule.

    Per CTA:
      - Prologue init: 12 warps * (4 B lens + 4 B counts) = 96 B
      - Prologue Q stage: 8 warps * 64 loads * 32 lanes * 2 B = 32,768 B
      - Per active KV token: 4 B (IO idx) + 8 B (scale) + 448 B (NoPE cp_async)
                             + 4 B (math idx) + 128 B (QK RoPE) + 128 B (PV RoPE) = 720 B
      - Epilogue: 1,024 B (attn_sink) + 32,768 B (out) + 128 B (out_lse) = 33,920 B
    """
    n_rows = len(lens)
    total_tokens = sum(lens) + sum(counts)
    return 2 * (66784 * n_rows + 720 * total_tokens)


def _run_cpp_and_ref_parity(
    test: unittest.TestCase,
    plan: dict[str, Any],
    profile: dict[str, Any],
    arrays_dir: Path,
) -> dict[str, Any]:
    """Validate, lower, and assert exact JSON equality between sm120-engine and reference_engine."""
    _require_cpp(test)
    lowered_text = lower(plan, profile, arrays_dir=arrays_dir)
    ref_out = ref_run(lowered_text, arrays_dir=arrays_dir)
    pred = predict_plan(plan, profile, engine_path=ENGINE_BIN, arrays_dir=arrays_dir)

    cpp_engine_view = {
        "schema": "andante.sm120.engine-output.v2",
        "cycles": pred["cycles"],
        "grids": pred["grids"],
        "templates": pred["templates"],
        "ctas_per_sm": pred["ctas_per_sm"],
        "peak_resident_ctas": pred["peak_resident_ctas"],
        "memory": pred["memory"],
    }
    test.assertEqual(
        json.dumps(cpp_engine_view, separators=(",", ":")),
        json.dumps(ref_out, separators=(",", ":")),
    )
    return pred


class TestCSAScheduleParity(unittest.TestCase):
    """Tiny CSA end-to-end C++ vs Python reference parity and edge cases."""

    def test_tiny_partial_tile_and_zero_valid_ids_parity(self) -> None:
        profile = _synthetic_csa_profile(sms=4)
        window = 16
        top_k = 16

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a = root / "with_extra"
            local_a = list(range(8)) + [-1] * (window - 8)
            extra_a = [64 + i for i in range(4)] + [-1] * (top_k - 4)
            plan_a = build_csa_consumer_plan(
                local_slots=local_a,
                extra_slots=extra_a,
                lens=[8],
                counts=[4],
                num_rows=1,
                window=window,
                top_k=top_k,
                pool_main_pages=2,
                pool_extra_pages=2,
                out_arrays_dir=dir_a,
            )
            pred_a = _run_cpp_and_ref_parity(self, plan_a, profile, dir_a)
            self.assertEqual(pred_a["templates"][0]["occupancy"], 1)
            self.assertEqual(pred_a["peak_resident_ctas"], 2)
            self.assertEqual(
                pred_a["memory"]["useful_bytes"],
                _expected_useful_bytes([8], [4]),
            )

            # Zero valid extra IDs: Loop 2 is skipped completely at zero cost.
            dir_b = root / "zero_extra"
            extra_b = [-1] * top_k
            plan_b = build_csa_consumer_plan(
                local_slots=local_a,
                extra_slots=extra_b,
                lens=[8],
                counts=[0],
                num_rows=1,
                window=window,
                top_k=top_k,
                pool_main_pages=2,
                pool_extra_pages=2,
                out_arrays_dir=dir_b,
            )
            pred_b = _run_cpp_and_ref_parity(self, plan_b, profile, dir_b)
            self.assertEqual(
                pred_b["memory"]["useful_bytes"],
                _expected_useful_bytes([8], [0]),
            )
            self.assertEqual(
                pred_a["memory"]["useful_bytes"] - pred_b["memory"]["useful_bytes"],
                2 * 720 * 4,
            )
            self.assertLess(pred_b["cycles"], pred_a["cycles"])

            # Both local and extra zero tokens: both loops skipped cleanly.
            dir_c = root / "zero_both"
            plan_c = build_csa_consumer_plan(
                local_slots=[-1] * window,
                extra_slots=[-1] * top_k,
                lens=[0],
                counts=[0],
                num_rows=1,
                window=window,
                top_k=top_k,
                pool_main_pages=1,
                pool_extra_pages=1,
                out_arrays_dir=dir_c,
            )
            pred_c = _run_cpp_and_ref_parity(self, plan_c, profile, dir_c)
            self.assertEqual(
                pred_c["memory"]["useful_bytes"],
                _expected_useful_bytes([0], [0]),
            )
            self.assertLess(pred_c["cycles"], pred_b["cycles"])

            # Single-token case (lens=[1], counts=[1]): rope_pre == 0, rope_tail == 1.
            dir_d = root / "single_tok"
            plan_d = build_csa_consumer_plan(
                local_slots=[3] + [-1] * (window - 1),
                extra_slots=[7] + [-1] * (top_k - 1),
                lens=[1],
                counts=[1],
                num_rows=1,
                window=window,
                top_k=top_k,
                pool_main_pages=1,
                pool_extra_pages=1,
                out_arrays_dir=dir_d,
            )
            pred_d = _run_cpp_and_ref_parity(self, plan_d, profile, dir_d)
            self.assertEqual(
                pred_d["memory"]["useful_bytes"],
                _expected_useful_bytes([1], [1]),
            )

    def test_full_10_tile_sass_instruction_conservation(self) -> None:
        """Verify 100%-conserved compiled SASS non-BAR instruction counts on a full 10-tile CTA."""
        _require_cpp(self)
        profile = _synthetic_csa_profile(sms=4)
        window = 128
        top_k = 512

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = build_csa_consumer_plan(
                local_slots=list(range(window)),
                extra_slots=list(range(top_k)),
                lens=[window],
                counts=[top_k],
                num_rows=1,
                window=window,
                top_k=top_k,
                pool_main_pages=2,
                pool_extra_pages=8,
                out_arrays_dir=root,
            )
            pred = predict_plan(plan, profile, engine_path=ENGINE_BIN, arrays_dir=root)

            # 1 row = 2 CTAs (REPLICATE_H = 2), each running 2 local + 8 extra = 10 full tiles.
            self.assertEqual(pred["templates"][0]["occupancy"], 1)
            self.assertEqual(
                pred["memory"]["useful_bytes"],
                _expected_useful_bytes([window], [top_k]),
            )

            # Static per-unit instruction count audit for 1 full 10-tile CTA.
            unit_totals: dict[str, int] = {}

            def _tally(ops: list[dict[str, Any]], warps: int, mult: int) -> None:
                for op in ops:
                    kind = op["op"]
                    if kind == "issue":
                        u = op["unit"]
                        unit_totals[u] = unit_totals.get(u, 0) + warps * mult * op["n"]
                    elif kind in ("load", "store", "cp_async"):
                        u = op["unit"]
                        unit_totals[u] = unit_totals.get(u, 0) + warps * mult
                    elif kind == "loop":
                        cnt = op["count"]
                        if isinstance(cnt, int):
                            iters = cnt
                        else:
                            arr_name = cnt["array"]
                            iters = {
                                "local_tiles": 2,
                                "extra_tiles": 8,
                                "local_io_tokens": 32,
                                "extra_io_tokens": 32,
                                "local_math_rope_pre": 7,
                                "extra_math_rope_pre": 7,
                                "local_math_rope_tail": 1,
                                "extra_math_rope_tail": 1,
                            }[arr_name]
                        _tally(op["body"], warps, mult * iters)

            for role in plan["templates"]["csa_consumer"]["roles"]:
                _tally(role["program"], role["warps"], 1)

            expected_units = {
                "lsu": 39008,
                "imad": 53112,
                "fma": 42196,
                "sfu": 2960,
                "tensor_bf16": 5760,
                "tensor_fp8": 2240,
                "uniform": 5180,
                "branch": 3936,
            }
            self.assertEqual(unit_totals, expected_units)
            expected_per_cta = sum(expected_units.values())
            self.assertEqual(expected_per_cta, 154392)

            # Engine-executed issued warp-instructions match static conservation bit-for-bit.
            issued_total = pred["templates"][0]["stalls"]["issued"]
            self.assertEqual(issued_total, 2 * expected_per_cta)

    def test_uniform_odd_local_tiles_continuous_panel_ring(self) -> None:
        """Uniform odd local_tiles continues the 2-stage panel ring across local->extra without stalling."""
        profile = _synthetic_csa_profile(sms=4)

        def _find_extra_loop(program: list[dict[str, Any]]) -> dict[str, Any]:
            matches = [
                op
                for op in program
                if op["op"] == "loop"
                and isinstance(op["count"], dict)
                and op["count"]["array"] == "extra_tiles"
            ]
            self.assertEqual(len(matches), 1)
            return matches[0]

        def _collect_slot_offsets(ops: list[dict[str, Any]], out: list[int]) -> None:
            for op in ops:
                if "slot" in op:
                    out.append(op["slot"]["offset"])
                if op["op"] == "loop":
                    _collect_slot_offsets(op["body"], out)

        def _extract_loop2_slot_offsets(plan: dict[str, Any]) -> list[int]:
            offsets: list[int] = []
            for role in plan["templates"]["csa_consumer"]["roles"]:
                loop2 = _find_extra_loop(role["program"])
                _collect_slot_offsets(loop2["body"], offsets)
            return offsets

        def _force_loop2_slot_offset_zero(plan: dict[str, Any]) -> dict[str, Any]:
            mut = copy.deepcopy(plan)

            def _zero_slots(ops: list[dict[str, Any]]) -> None:
                for op in ops:
                    if "slot" in op:
                        op["slot"]["offset"] = 0
                    if op["op"] == "loop":
                        _zero_slots(op["body"])

            for role in mut["templates"]["csa_consumer"]["roles"]:
                loop2 = _find_extra_loop(role["program"])
                _zero_slots(loop2["body"])
            return mut

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Case A: lens=[64], counts=[64] (uniform odd local_tiles=1, extra_tiles=1).
            dir_64_64 = root / "p64_64"
            plan_64_64 = build_csa_consumer_plan(
                local_slots=list(range(64)),
                extra_slots=list(range(64)),
                lens=[64],
                counts=[64],
                num_rows=1,
                window=64,
                top_k=64,
                pool_main_pages=2,
                pool_extra_pages=2,
                out_arrays_dir=dir_64_64,
            )
            self.assertEqual(set(_extract_loop2_slot_offsets(plan_64_64)), {1})
            pred_64_64 = _run_cpp_and_ref_parity(self, plan_64_64, profile, dir_64_64)

            # Compare against lens=[128], counts=[0] (2 local tiles, continuous ring by construction).
            dir_128_0 = root / "p128_0"
            plan_128_0 = build_csa_consumer_plan(
                local_slots=list(range(128)),
                extra_slots=[-1] * 64,
                lens=[128],
                counts=[0],
                num_rows=1,
                window=128,
                top_k=64,
                pool_main_pages=2,
                pool_extra_pages=2,
                out_arrays_dir=dir_128_0,
            )
            pred_128_0 = predict_plan(plan_128_0, profile, engine_path=ENGINE_BIN, arrays_dir=dir_128_0)

            # Compare against resetting Loop 2 offset=0 (artificial 1-tile serialization bubble).
            plan_reset = _force_loop2_slot_offset_zero(plan_64_64)
            pred_reset = predict_plan(plan_reset, profile, engine_path=ENGINE_BIN, arrays_dir=dir_64_64)

            # Continuous ring overlaps Loop 2 tile 0 with Loop 1 tile 0 -> matches 128+0 closely
            # and avoids the serialization penalty seen when resetting offset=0.
            self.assertLess(pred_64_64["cycles"], pred_reset["cycles"])
            rel_diff = abs(pred_64_64["cycles"] - pred_128_0["cycles"]) / pred_128_0["cycles"]
            self.assertLess(rel_diff, 0.02)

            # Mixed-parity rows (local_tiles=[1, 2]) must safely reset Loop 2 offset=0.
            dir_mixed = root / "mixed_parity"
            plan_mixed = build_csa_consumer_plan(
                local_slots=list(range(64)) + [-1] * 64 + list(range(128)),
                extra_slots=list(range(64)) + list(range(64, 128)),
                lens=[64, 128],
                counts=[64, 64],
                num_rows=2,
                window=128,
                top_k=64,
                pool_main_pages=4,
                pool_extra_pages=4,
                out_arrays_dir=dir_mixed,
            )
            self.assertEqual(set(_extract_loop2_slot_offsets(plan_mixed)), {0})
            pred_mixed = predict_plan(plan_mixed, profile, engine_path=ENGINE_BIN, arrays_dir=dir_mixed)
            self.assertEqual(
                pred_mixed["memory"]["useful_bytes"],
                _expected_useful_bytes([64, 128], [64, 64]),
            )

    def test_mixed_multi_tile_partial_tail_and_zero_row_parity(self) -> None:
        profile = _synthetic_csa_profile(sms=4)
        window = 64
        top_k = 70  # Non-multiple of 64; 2nd tile has 6 valid tokens for row 1.

        local_slots = list(range(64)) + list(range(64, 74)) + [-1] * (window - 10)
        extra_slots = [-1] * top_k + list(range(70))
        lens = [64, 10]
        counts = [0, 70]

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = build_csa_consumer_plan(
                local_slots=local_slots,
                extra_slots=extra_slots,
                lens=lens,
                counts=counts,
                num_rows=2,
                window=window,
                top_k=top_k,
                pool_main_pages=3,
                pool_extra_pages=3,
                out_arrays_dir=root,
                capacity_rows=8,
            )
            pred = _run_cpp_and_ref_parity(self, plan, profile, root)
            self.assertEqual(pred["templates"][0]["occupancy"], 1)
            self.assertEqual(pred["peak_resident_ctas"], 4)
            self.assertEqual(
                pred["memory"]["useful_bytes"],
                _expected_useful_bytes(lens, counts),
            )


class TestCSAWaveBreakAndLocality(unittest.TestCase):
    """Admission-driven wave quantization, fixed-useful-bytes locality, and sealing."""

    def test_wave_break_purely_from_admission_on_4_sms(self) -> None:
        _require_cpp(self)
        profile = _synthetic_csa_profile(sms=4)
        window = 64
        top_k = 64

        cycles_by_rows: dict[int, int] = {}
        peak_by_rows: dict[int, int] = {}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for num_rows in (1, 2, 3, 4):
                run_dir = root / f"r{num_rows}"
                local_slots = [r * 64 + i for r in range(num_rows) for i in range(64)]
                extra_slots = [r * 64 + i for r in range(num_rows) for i in range(64)]
                plan = build_csa_consumer_plan(
                    local_slots=local_slots,
                    extra_slots=extra_slots,
                    lens=[64] * num_rows,
                    counts=[64] * num_rows,
                    num_rows=num_rows,
                    window=window,
                    top_k=top_k,
                    pool_main_pages=num_rows,
                    pool_extra_pages=num_rows,
                    out_arrays_dir=run_dir,
                    capacity_rows=4,
                )
                pred = predict_plan(plan, profile, engine_path=ENGINE_BIN, arrays_dir=run_dir)
                self.assertEqual(pred["templates"][0]["occupancy"], 1)
                cycles_by_rows[num_rows] = pred["cycles"]
                peak_by_rows[num_rows] = pred["peak_resident_ctas"]

        # 4 SMs x occupancy 1 = 4 CTAs/wave (2 rows/wave since REPLICATE_H = 2).
        self.assertEqual(peak_by_rows[1], 2)
        self.assertEqual(peak_by_rows[2], 4)
        self.assertEqual(peak_by_rows[3], 4)
        self.assertEqual(peak_by_rows[4], 4)

        # Within wave 1 (rows 1 -> 2): nearly flat.
        r12 = cycles_by_rows[2] / cycles_by_rows[1]
        self.assertGreaterEqual(r12, 0.99)
        self.assertLess(r12, 1.25)

        # Crossing wave boundary (rows 2 -> 3, 4 CTAs -> 6 CTAs = 2 waves): ~2x jump.
        r23 = cycles_by_rows[3] / cycles_by_rows[2]
        self.assertGreater(r23, 1.80)
        self.assertLess(r23, 2.15)

        # Within wave 2 (rows 3 -> 4, 6 CTAs -> 8 CTAs): nearly flat.
        r34 = cycles_by_rows[4] / cycles_by_rows[3]
        self.assertGreaterEqual(r34, 0.99)
        self.assertLess(r34, 1.25)

    def test_fixed_useful_bytes_locality_controls(self) -> None:
        _require_cpp(self)
        profile = _synthetic_csa_profile(sms=4)
        num_rows = 2
        window = 64
        top_k = 64
        pool_pages = 8

        page_assignments: dict[str, tuple[list[int], list[int]]] = {
            "shared": ([0, 0], [0, 0]),
            "contiguous": ([0, 1], [0, 1]),
            "permuted": ([1, 0], [1, 0]),
            "disjoint": ([0, 5], [0, 5]),
        }

        preds: dict[str, dict[str, Any]] = {}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, (main_pages_rows, extra_pages_rows) in page_assignments.items():
                case_dir = root / name
                local_slots = [
                    p * 64 + i for p in main_pages_rows for i in range(64)
                ]
                extra_slots = [
                    p * 64 + i for p in extra_pages_rows for i in range(64)
                ]
                plan = build_csa_consumer_plan(
                    local_slots=local_slots,
                    extra_slots=extra_slots,
                    lens=[64, 64],
                    counts=[64, 64],
                    num_rows=num_rows,
                    window=window,
                    top_k=top_k,
                    pool_main_pages=pool_pages,
                    pool_extra_pages=pool_pages,
                    out_arrays_dir=case_dir,
                )
                preds[name] = _run_cpp_and_ref_parity(self, plan, profile, case_dir)

        expected_useful = _expected_useful_bytes([64, 64], [64, 64])
        useful_set = {preds[name]["memory"]["useful_bytes"] for name in page_assignments}
        load_sec_set = {preds[name]["memory"]["load_sectors"] for name in page_assignments}
        store_sec_set = {preds[name]["memory"]["store_sectors"] for name in page_assignments}

        self.assertEqual(useful_set, {expected_useful})
        self.assertEqual(len(load_sec_set), 1)
        self.assertEqual(len(store_sec_set), 1)

        shared_mem = preds["shared"]["memory"]
        disjoint_mem = preds["disjoint"]["memory"]
        self.assertGreater(
            shared_mem["l2_hits"] + shared_mem["l2_merges"],
            disjoint_mem["l2_hits"] + disjoint_mem["l2_merges"],
        )
        self.assertLess(
            shared_mem["dram_read_sectors"],
            disjoint_mem["dram_read_sectors"],
        )

    def test_label_permutation_invariance_and_seal(self) -> None:
        _require_cpp(self)
        profile = _synthetic_csa_profile(sms=4)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_a = root / "a"
            dir_b = root / "b"
            common_kwargs = dict(
                local_slots=list(range(12)) + [-1] * 52,
                extra_slots=list(range(6)) + [-1] * 58,
                lens=[12],
                counts=[6],
                num_rows=1,
                window=64,
                top_k=64,
                pool_main_pages=2,
                pool_extra_pages=2,
            )
            plan_a = build_csa_consumer_plan(
                **common_kwargs,
                out_arrays_dir=dir_a,
                labels={"tag": "alpha", "note": "first"},
                template_id="tmpl_alpha",
                grid_id="grid_alpha",
            )
            plan_b = build_csa_consumer_plan(
                **common_kwargs,
                out_arrays_dir=dir_b,
                labels={"tag": "beta", "extra_label": 999},
                template_id="tmpl_beta",
                grid_id="grid_beta",
            )
            pred_a = predict_plan(plan_a, profile, engine_path=ENGINE_BIN, arrays_dir=dir_a)
            pred_b = predict_plan(plan_b, profile, engine_path=ENGINE_BIN, arrays_dir=dir_b)

            self.assertEqual(pred_a["schema"], PREDICTION_SCHEMA)
            self.assertEqual(pred_b["schema"], PREDICTION_SCHEMA)
            self.assertNotEqual(pred_a["plan_sha256"], pred_b["plan_sha256"])

            for field in (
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
            ):
                self.assertEqual(pred_a[field], pred_b[field], f"Mismatch on sealed field {field}")


class TestCSABundleRoundTripAndValidation(unittest.TestCase):
    """capture.v1 CSA bundle compilation round-trip and strict input validation."""

    def test_compile_csa_consumer_bundle_round_trip(self) -> None:
        profile = _synthetic_csa_profile(sms=4)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_dir = root / "csa_bundle"
            spec = build_csa_spec(
                batch=1,
                rows=4,
                first=8,
                page_tokens=64,
                window=64,
                top_k=64,
                ratio=4,
                slot_bytes=576,
                scale_bytes=8,
                endpoint="consumer_only",
                seed=77,
                include_scores=False,
                include_out=False,
            )
            write_bundle(bundle_dir, **spec)
            bundle = read_bundle(bundle_dir)
            report = check_csa(bundle)
            self.assertEqual(report["rows"], 4)

            plan_dir = root / "compiled_plan"
            plan_path = compile_csa_consumer_bundle(
                bundle_dir,
                plan_dir,
                num_rows=2,
                capacity_rows=4,
            )
            self.assertEqual(plan_path, plan_dir / "plan.json")
            self.assertTrue(plan_path.is_file())

            exec_plan = load_plan(plan_path, profile=profile)
            self.assertEqual(exec_plan.grids[0].ctas, 4)

            pred = _run_cpp_and_ref_parity(self, exec_plan.raw, profile, plan_dir)
            lens = list(bundle.array("lens")[:2])
            counts = list(bundle.array("counts")[:2])
            self.assertEqual(
                pred["memory"]["useful_bytes"],
                _expected_useful_bytes(lens, counts),
            )

    def test_input_validation_rejects_bad_slots_and_layouts(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Active slot out of pool bounds.
            with self.assertRaises(PlanError):
                build_csa_consumer_plan(
                    local_slots=[64] + [-1] * 63,
                    extra_slots=[-1] * 64,
                    lens=[1],
                    counts=[0],
                    num_rows=1,
                    window=64,
                    top_k=64,
                    pool_main_pages=1,
                    pool_extra_pages=1,
                    out_arrays_dir=root / "bad_active",
                )

            # Non--1 padding beyond lens[r].
            with self.assertRaises(PlanError):
                build_csa_consumer_plan(
                    local_slots=[0, 1] + [-1] * 62,
                    extra_slots=[-1] * 64,
                    lens=[1],
                    counts=[0],
                    num_rows=1,
                    window=64,
                    top_k=64,
                    pool_main_pages=1,
                    pool_extra_pages=1,
                    out_arrays_dir=root / "bad_pad",
                )

            # lens[r] > window.
            with self.assertRaises(PlanError):
                build_csa_consumer_plan(
                    local_slots=list(range(64)),
                    extra_slots=[-1] * 64,
                    lens=[65],
                    counts=[0],
                    num_rows=1,
                    window=64,
                    top_k=64,
                    pool_main_pages=2,
                    pool_extra_pages=1,
                    out_arrays_dir=root / "bad_len",
                )

            # capacity_rows < num_rows.
            with self.assertRaises(PlanError):
                build_csa_consumer_plan(
                    local_slots=list(range(64)) * 2,
                    extra_slots=[-1] * 128,
                    lens=[64, 64],
                    counts=[0, 0],
                    num_rows=2,
                    window=64,
                    top_k=64,
                    pool_main_pages=2,
                    pool_extra_pages=1,
                    capacity_rows=1,
                    out_arrays_dir=root / "bad_cap",
                )

            # Unaligned page_tokens (page_bytes not 32-byte aligned).
            with self.assertRaises(PlanError):
                CSAConsumerConfig(page_tokens=3)

            # Non-CSA bundle rejected by compile_csa_consumer_bundle.
            non_csa_dir = root / "non_csa_bundle"
            write_bundle(
                non_csa_dir,
                workload="synthetic_other",
                endpoint="consumer_only",
                backend={"name": "synthetic", "revision": "test"},
                source={"revision": "test", "driver": "synthetic", "command": "synthetic"},
                device={"name": "synthetic", "sms": 1},
                case={"rows": 1},
                layout={},
                stages=[],
                arrays={},
            )
            with self.assertRaises(CaptureError):
                compile_csa_consumer_bundle(non_csa_dir, root / "non_csa_out")

            # Mismatched bundle page_tokens rejected.
            csa_small_page = root / "csa_small_page"
            write_bundle(
                csa_small_page,
                **build_csa_spec(
                    batch=1,
                    rows=4,
                    first=4,
                    page_tokens=8,
                    window=16,
                    top_k=16,
                    ratio=4,
                    slot_bytes=576,
                    scale_bytes=8,
                    endpoint="consumer_only",
                    include_scores=False,
                    include_out=False,
                ),
            )
            with self.assertRaises(PlanError):
                compile_csa_consumer_bundle(csa_small_page, root / "small_page_out")

    def test_bundle_validation_edge_cases_and_overwrite(self) -> None:
        profile = _synthetic_csa_profile(sms=4)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. include_out=True with valid 64 heads succeeds; 32 heads rejected loudly.
            bun_64 = root / "bun_h64"
            write_bundle(
                bun_64,
                **build_csa_spec(
                    batch=1,
                    rows=4,
                    first=4,
                    page_tokens=64,
                    window=64,
                    top_k=64,
                    ratio=4,
                    slot_bytes=576,
                    scale_bytes=8,
                    endpoint="consumer_only",
                    include_scores=False,
                    include_out=True,
                    heads=64,
                ),
            )
            out_64 = root / "plan_h64"
            p64 = compile_csa_consumer_bundle(bun_64, out_64, num_rows=1)
            self.assertTrue(p64.is_file())

            # overwrite=False (default) refuses to clobber existing plan.json; overwrite=True succeeds.
            with self.assertRaises(FileExistsError):
                compile_csa_consumer_bundle(bun_64, out_64, num_rows=1)
            compile_csa_consumer_bundle(bun_64, out_64, num_rows=1, overwrite=True)

            bun_32 = root / "bun_h32"
            write_bundle(
                bun_32,
                **build_csa_spec(
                    batch=1,
                    rows=4,
                    first=4,
                    page_tokens=64,
                    window=64,
                    top_k=64,
                    ratio=4,
                    slot_bytes=576,
                    scale_bytes=8,
                    endpoint="consumer_only",
                    include_scores=False,
                    include_out=True,
                    heads=32,
                ),
            )
            with self.assertRaises(PlanError):
                compile_csa_consumer_bundle(bun_32, root / "plan_h32")
            with self.assertRaises(PlanError):
                compile_csa_consumer_bundle(bun_32, root / "plan_h32_noval", validate_bundle=False)

            # 2. validate_bundle=False with missing case/layout keys raises CaptureError (not KeyError).
            bun_missing = root / "bun_missing_key"
            write_bundle(
                bun_missing,
                **build_csa_spec(
                    batch=1,
                    rows=4,
                    first=4,
                    page_tokens=64,
                    window=64,
                    top_k=64,
                    ratio=4,
                    slot_bytes=576,
                    scale_bytes=8,
                    endpoint="consumer_only",
                    include_scores=False,
                    include_out=False,
                ),
            )
            mpath = bun_missing / "manifest.json"
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            del manifest["layout"]["window"]
            mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            with self.assertRaises(CaptureError):
                compile_csa_consumer_bundle(bun_missing, root / "plan_missing", validate_bundle=False)

            # 3. Multi-request batch=2 bundle compiles cleanly and matches C++/ref parity.
            bun_b2 = root / "bun_b2"
            write_bundle(
                bun_b2,
                **build_csa_spec(
                    batch=2,
                    rows=4,
                    first=4,
                    page_tokens=64,
                    window=64,
                    top_k=64,
                    ratio=4,
                    slot_bytes=576,
                    scale_bytes=8,
                    endpoint="consumer_only",
                    include_scores=False,
                    include_out=False,
                ),
            )
            out_b2 = root / "plan_b2"
            p_b2 = compile_csa_consumer_bundle(bun_b2, out_b2, num_rows=6)
            exec_b2 = load_plan(p_b2, profile=profile)
            self.assertEqual(exec_b2.grids[0].ctas, 12)
            pred_b2 = predict_plan(exec_b2.raw, profile, engine_path=ENGINE_BIN, arrays_dir=out_b2)
            b2 = read_bundle(bun_b2)
            self.assertEqual(
                pred_b2["memory"]["useful_bytes"],
                _expected_useful_bytes(list(b2.array("lens")[:6]), list(b2.array("counts")[:6])),
            )

            # 4. page_tokens=4 (smallest 32B-aligned page_bytes = 2336 B) compiles & matches parity.
            bun_p4 = root / "bun_p4"
            write_bundle(
                bun_p4,
                **build_csa_spec(
                    batch=1,
                    rows=4,
                    first=4,
                    page_tokens=4,
                    window=16,
                    top_k=16,
                    ratio=4,
                    slot_bytes=576,
                    scale_bytes=8,
                    endpoint="consumer_only",
                    include_scores=False,
                    include_out=False,
                ),
            )
            out_p4 = root / "plan_p4"
            p_p4 = compile_csa_consumer_bundle(
                bun_p4, out_p4, num_rows=1, config=CSAConsumerConfig(page_tokens=4)
            )
            exec_p4 = load_plan(p_p4, profile=profile)
            _run_cpp_and_ref_parity(self, exec_p4.raw, profile, out_p4)

            # 5. arrays_subdir="" places .bin files directly in out_arrays_dir.
            dir_flat = root / "flat_arrays"
            plan_flat = build_csa_consumer_plan(
                local_slots=[0, 1] + [-1] * 62,
                extra_slots=[0] + [-1] * 63,
                lens=[2],
                counts=[1],
                num_rows=1,
                window=64,
                top_k=64,
                pool_main_pages=1,
                pool_extra_pages=1,
                out_arrays_dir=dir_flat,
                arrays_subdir="",
            )
            self.assertTrue((dir_flat / "row_ids.bin").is_file())
            self.assertEqual(plan_flat["arrays"]["row_ids"]["file"], "row_ids.bin")
            _run_cpp_and_ref_parity(self, plan_flat, profile, dir_flat)

            # 6. 2^47 virtual address buffer overflow rejected loudly.
            with self.assertRaises(PlanError):
                build_csa_consumer_plan(
                    local_slots=[0] + [-1] * 63,
                    extra_slots=[-1] * 64,
                    lens=[1],
                    counts=[0],
                    num_rows=1,
                    window=64,
                    top_k=64,
                    pool_main_pages=1,
                    pool_extra_pages=1,
                    capacity_rows=(1 << 31) - 1,
                    out_arrays_dir=root / "overflow_buf",
                )


def _load_eval_stage2_module() -> Any:
    script = (
        REPO_ROOT
        / "experiments"
        / "level2-sm120"
        / "e04-validation"
        / "native"
        / "eval_stage2_csa.py"
    )
    spec = importlib.util.spec_from_file_location("eval_stage2_csa_under_test", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestEvalStage2CSACLI(unittest.TestCase):
    """Automated unit tests for eval_stage2_csa.py subcommands and strict scoring."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_eval_stage2_module()

    def _run_cli(self, argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = self.mod.main(argv)
        return rc, buf.getvalue()

    def _write_synthetic_archive(self, arch: Path, rows: int = 3) -> None:
        arch.mkdir(parents=True, exist_ok=True)

        def _wb(name: str, vals: list[int], shape: list[int]) -> dict[str, Any]:
            raw = array.array("i", vals).tobytes()
            (arch / f"{name}.bin").write_bytes(raw)
            return {
                "shape": shape,
                "dtype": "torch.int32",
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }

        tensors = {
            "local": _wb("local", [r * 64 + i for r in range(rows) for i in range(64)], [rows, 64]),
            "extra": _wb("extra", [r * 64 + i for r in range(rows) for i in range(64)], [rows, 64]),
            "lens": _wb("lens", [64] * rows, [rows]),
            "counts": _wb("counts", [64] * rows, [rows]),
            "pool_main": {"shape": [rows + 1, 1, 64, 584], "dtype": "torch.uint8"},
            "pool_extra": {"shape": [rows + 1, 1, 64, 584], "dtype": "torch.uint8"},
        }
        (arch / "manifest.json").write_text(
            json.dumps({"shape": {"batch": 1, "rows": 8, "prefix": rows}, "tensors": tensors}),
            encoding="utf-8",
        )

    def test_predict_archived_bundle_and_locality_controls(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prof_path = root / "profile.json"
            prof_path.write_text(json.dumps(_synthetic_csa_profile(sms=4)), encoding="utf-8")

            # predict-archived valid + bad --capacity-rows + bad --page-tokens.
            arch = root / "arch"
            self._write_synthetic_archive(arch, rows=3)
            out_arch = root / "out_arch"
            rc, _ = self._run_cli(
                [
                    "predict-archived",
                    "--archive-dir",
                    str(arch),
                    "--profile",
                    str(prof_path),
                    "--rows",
                    "1,2,3",
                    "--engine",
                    str(ENGINE_BIN),
                    "--out-dir",
                    str(out_arch),
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_arch / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual([c["rows"] for c in summary["cases"]], [1, 2, 3])
            self.assertEqual(summary["cases"][0]["capacity_rows"], 8)

            with self.assertRaises(ValueError):
                self._run_cli(
                    [
                        "predict-archived",
                        "--archive-dir",
                        str(arch),
                        "--profile",
                        str(prof_path),
                        "--rows",
                        "1,3",
                        "--capacity-rows",
                        "2",
                        "--engine",
                        str(ENGINE_BIN),
                        "--out-dir",
                        str(root / "bad_cap"),
                    ]
                )
            with self.assertRaises(ValueError):
                self._run_cli(
                    [
                        "predict-archived",
                        "--archive-dir",
                        str(arch),
                        "--profile",
                        str(prof_path),
                        "--rows",
                        "1",
                        "--capacity-rows",
                        "0",
                        "--engine",
                        str(ENGINE_BIN),
                        "--out-dir",
                        str(root / "zero_cap"),
                    ]
                )
            with self.assertRaises(ValueError):
                self._run_cli(
                    [
                        "predict-archived",
                        "--archive-dir",
                        str(arch),
                        "--profile",
                        str(prof_path),
                        "--rows",
                        "1",
                        "--page-tokens",
                        "32",
                        "--engine",
                        str(ENGINE_BIN),
                        "--out-dir",
                        str(root / "bad_ptok"),
                    ]
                )

            # predict-bundle valid + wrong head count rejected even with --no-validate-bundle.
            bun = root / "bun"
            write_bundle(
                bun,
                **build_csa_spec(
                    batch=1,
                    rows=4,
                    first=8,
                    page_tokens=64,
                    window=64,
                    top_k=64,
                    ratio=4,
                    slot_bytes=576,
                    scale_bytes=8,
                    endpoint="consumer_only",
                    include_scores=False,
                    include_out=True,
                    heads=64,
                ),
            )
            out_bun = root / "out_bun"
            rc, _ = self._run_cli(
                [
                    "predict-bundle",
                    "--bundle",
                    str(bun),
                    "--profile",
                    str(prof_path),
                    "--rows",
                    "1,2",
                    "--engine",
                    str(ENGINE_BIN),
                    "--out-dir",
                    str(out_bun),
                ]
            )
            self.assertEqual(rc, 0)

            bun_bad_h = root / "bun_bad_h"
            write_bundle(
                bun_bad_h,
                **build_csa_spec(
                    batch=1,
                    rows=4,
                    first=8,
                    page_tokens=64,
                    window=64,
                    top_k=64,
                    ratio=4,
                    slot_bytes=576,
                    scale_bytes=8,
                    endpoint="consumer_only",
                    include_scores=False,
                    include_out=True,
                    heads=32,
                ),
            )
            with self.assertRaises(PlanError):
                self._run_cli(
                    [
                        "predict-bundle",
                        "--bundle",
                        str(bun_bad_h),
                        "--profile",
                        str(prof_path),
                        "--rows",
                        "1",
                        "--no-validate-bundle",
                        "--engine",
                        str(ENGINE_BIN),
                        "--out-dir",
                        str(root / "out_bun_bad"),
                    ]
                )

            # locality-controls end-to-end check + rejecting locality_controls.json as score input.
            out_loc = root / "out_loc"
            rc, _ = self._run_cli(
                [
                    "locality-controls",
                    "--profile",
                    str(prof_path),
                    "--rows",
                    "2",
                    "--window",
                    "64",
                    "--top-k",
                    "64",
                    "--engine",
                    str(ENGINE_BIN),
                    "--out-dir",
                    str(out_loc),
                ]
            )
            self.assertEqual(rc, 0)
            loc_doc = json.loads((out_loc / "locality_controls.json").read_text(encoding="utf-8"))
            self.assertTrue(loc_doc["useful_bytes_identical"])
            self.assertTrue(loc_doc["load_sectors_identical"])
            self.assertTrue(loc_doc["store_sectors_identical"])
            self.assertLess(
                loc_doc["comparison"]["shared"]["dram_read_sectors"],
                loc_doc["comparison"]["disjoint"]["dram_read_sectors"],
            )
            ref_one = root / "ref_one.json"
            ref_one.write_text(json.dumps({"2": 25.0}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self._run_cli(
                    [
                        "score",
                        "--predictions",
                        str(out_loc / "locality_controls.json"),
                        "--reference",
                        str(ref_one),
                    ]
                )

    def test_score_formats_and_error_cases(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pred_summary = root / "summary.json"
            pred_summary.write_text(
                json.dumps(
                    {
                        "cases": [
                            {"rows": 1, "cycles": 20000, "microseconds": 20.0},
                            {"rows": 2, "cycles": 40000, "microseconds": 40.0},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # Single-line JSONL parses cleanly.
            single_jsonl = root / "single.jsonl"
            single_jsonl.write_text(
                json.dumps({"rows": 1, "block": 1, "ns": [19800, 20000, 20200]}) + "\n",
                encoding="utf-8",
            )
            rc, stdout = self._run_cli(
                [
                    "score",
                    "--predictions",
                    str(pred_summary),
                    "--reference",
                    str(single_jsonl),
                    "--require-pass",
                ]
            )
            self.assertEqual(rc, 0)
            rep_single = json.loads(stdout)
            self.assertTrue(rep_single["overall_passed"])
            self.assertEqual(rep_single["missing_prediction_rows"], [])
            self.assertEqual(rep_single["extra_prediction_rows"], [2])

            # Multi-line JSONL parses cleanly.
            multi_jsonl = root / "multi.jsonl"
            multi_jsonl.write_text(
                "\n".join(
                    [
                        json.dumps({"rows": 1, "block": 1, "ns": [20000, 20000]}),
                        json.dumps({"rows": 2, "block": 1, "ns": [40000, 40000]}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rc, stdout = self._run_cli(
                [
                    "score",
                    "--predictions",
                    str(pred_summary),
                    "--reference",
                    str(multi_jsonl),
                    "--pair",
                    "1",
                    "2",
                    "--require-pass",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(stdout)["overall_passed"])

            # Keyed dict with nested hardware_us timing key works.
            hw_dict = root / "hw_dict.json"
            hw_dict.write_text(
                json.dumps({"q1": {"hardware_us": 20.0}, "2": {"hardware_us": 40.0}}),
                encoding="utf-8",
            )
            rc, stdout = self._run_cli(
                [
                    "score",
                    "--predictions",
                    str(pred_summary),
                    "--reference",
                    str(hw_dict),
                    "--require-pass",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(stdout)["overall_passed"])

            # Duplicate colliding keys ("q1" and "1") rejected loudly.
            dup_ref = root / "dup_ref.json"
            dup_ref.write_text(json.dumps({"q1": 20.0, "1": 21.0}), encoding="utf-8")
            with self.assertRaises(ValueError):
                self._run_cli(
                    ["score", "--predictions", str(pred_summary), "--reference", str(dup_ref)]
                )

            # Negative individual sample in JSONL ns rejected loudly even when median > 0.
            neg_ns = root / "neg_ns.jsonl"
            neg_ns.write_text(
                json.dumps({"rows": 1, "block": 1, "ns": [-100, 20000, 20000]}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                self._run_cli(
                    ["score", "--predictions", str(pred_summary), "--reference", str(neg_ns)]
                )

            # pred_us <= 0 rejected loudly in score_predictions.
            with self.assertRaises(ValueError):
                self.mod.score_predictions(
                    predictions_by_row={1: {"microseconds": 0.0}},
                    reference_us_by_row={1: 20.0},
                )

            # Missing reference row in predictions reports missing_prediction_rows and fails gate.
            ref_with_missing = root / "ref_missing.json"
            ref_with_missing.write_text(
                json.dumps({"1": 20.0, "2": 40.0, "3": 60.0}),
                encoding="utf-8",
            )
            rc, stdout = self._run_cli(
                [
                    "score",
                    "--predictions",
                    str(pred_summary),
                    "--reference",
                    str(ref_with_missing),
                    "--require-pass",
                ]
            )
            self.assertEqual(rc, 1)
            rep_miss = json.loads(stdout)
            self.assertFalse(rep_miss["overall_passed"])
            self.assertEqual(rep_miss["missing_prediction_rows"], [3])
            self.assertEqual(rep_miss["extra_prediction_rows"], [])


if __name__ == "__main__":
    unittest.main()

"""Unit tests for Stage 1 schedule template builders (copy_plan and mma_tile_plan)."""

from __future__ import annotations

import unittest

from .. import (
    LOWERED_SCHEMA,
    PLAN_SCHEMA,
    PROFILE_SCHEMA,
    PlanError,
    format_lowered,
    lower,
    lower_to_plan,
    read_lowered,
    validate_plan,
)
from ..frontend.templates import copy_plan, mma_tile_plan


def _entry(value: object, unit: str) -> dict[str, object]:
    return {"value": value, "unit": unit, "source": "assumption", "evidence": ""}


def _make_synthetic_profile() -> dict[str, object]:
    return {
        "schema": PROFILE_SCHEMA,
        "core_mhz": _entry(2400, "MHz"),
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
        "grid_launch_cycles": _entry(0, "cycles"),
        "cta_launch_cycles": _entry(0, "cycles"),
        "cta_dispatch_q16": _entry(16384, "q16_cycles"),
        "issue_per_partition": _entry(1, "count"),
        "barrier_release_cycles": _entry(0, "cycles"),
        "barrier_cycles_per_warp": _entry(0, "cycles"),
        "graph_launch_cycles": _entry(0, "cycles"),
        "arbitration": _entry("oldest", "policy"),
        "units": _entry(
            {
                "ldst": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
                "tensor": {"scope": "partition", "count": 1, "interval": 2, "latency": 16},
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
        "rop_cycles": _entry(10, "cycles"),
        "return_cycles": _entry(10, "cycles"),
        "dram_latency_q16": _entry(100 * 65536, "q16_cycles"),
        "dram_service_q16": _entry(2 * 65536, "q16_cycles"),
        "sm_sector_q16": _entry(32768, "q16_cycles"),
        "sm_line_q16": _entry(16384, "q16_cycles"),
        "sm_queue_sectors": _entry(64, "count"),
        "l2_writeback_entries": _entry(4, "count"),
        "dram_banks": _entry(16, "count"),
        "dram_row_bytes": _entry(1024, "bytes"),
        "dram_row_miss_q16": _entry(5 * 65536, "q16_cycles"),
        "dram_row_window": _entry(8, "count"),
    }


def _count_schedule_work(plan_dict: dict[str, object], prof_dict: dict[str, object]) -> dict[str, int]:
    """Compute exact dynamic useful_bytes, mem ops, and issue groups from a lowered plan."""
    lowered = lower_to_plan(plan_dict, prof_dict)
    useful_bytes = 0
    mem_ops = 0
    issue_groups = 0

    for grid in lowered.grids:
        tmpl = lowered.templates[grid.template]
        ctas = grid.ctas
        for role_idx, role in enumerate(tmpl.roles):
            # Walk ops inside role with loop multiplier
            def walk(start: int, end: int, mult: int) -> None:
                nonlocal useful_bytes, mem_ops, issue_groups
                idx = start
                while idx < end:
                    op = tmpl.ops[idx]
                    if op.kind == 0:
                        issue_groups += mult * role.warps * op.b
                        idx += 1
                    elif op.kind in (4, 5):
                        assert op.mem is not None
                        mem_ops += mult * role.warps
                        # Full-warp roles in copy_plan have 32 active threads per warp
                        useful_bytes += mult * role.warps * op.mem.lanes * op.mem.bytes
                        idx += 1
                    elif op.kind == 3:
                        walk(idx + 1, idx + 1 + op.b, mult * op.a)
                        idx += 1 + op.b
                    else:
                        idx += 1

            walk(role.first_op, role.first_op + role.op_count, ctas)

    return {
        "useful_bytes": useful_bytes,
        "mem_ops": mem_ops,
        "issue_groups": issue_groups,
    }


class TestFrontendTemplates(unittest.TestCase):
    def test_copy_plan_validates_lowers_and_counts_useful_bytes(self):
        prof = _make_synthetic_profile()
        # 4 CTAs * 128 threads * 16 bytes = 8192 bytes/iter -> 3 iterations for 24576 bytes
        plan = copy_plan(
            total_bytes=24576,
            ctas=4,
            threads=128,
            vector_bytes=16,
            src_base=4096,
            dst_base=4096 + 32768,
            load_unit="ldst",
            store_unit="ldst",
        )
        self.assertEqual(plan["schema"], PLAN_SCHEMA)
        self.assertEqual(plan["interval"], {"graph_launch": False})
        self.assertEqual(plan["labels"]["iterations"], 3)
        self.assertNotIn("core_mhz", plan["labels"])
        self.assertNotIn("latency", plan["labels"])

        validated = validate_plan(plan, profile=prof)
        self.assertFalse(validated.interval.graph_launch)
        self.assertEqual(validated.buffers["src"].bytes, 24576)
        self.assertEqual(validated.buffers["dst"].bytes, 24576)

        lowered_text = lower(plan, prof)
        parsed = read_lowered(lowered_text)
        self.assertEqual(parsed.schema, LOWERED_SCHEMA)
        self.assertEqual(parsed.interval.graph_launch, 0)
        self.assertEqual(format_lowered(parsed), lowered_text)

        plan_gl = copy_plan(
            total_bytes=24576,
            ctas=4,
            threads=128,
            vector_bytes=16,
            src_base=4096,
            dst_base=4096 + 32768,
            load_unit="ldst",
            store_unit="ldst",
            graph_launch=True,
        )
        self.assertEqual(plan_gl["interval"], {"graph_launch": True})
        self.assertEqual(read_lowered(lower(plan_gl, prof)).interval.graph_launch, 1)
        # Buffers sorted: dst (idx 0) before src (idx 1)
        self.assertEqual(len(parsed.buffers), 2)
        self.assertEqual(parsed.buffers[0].base, 4096 + 32768)
        self.assertEqual(parsed.buffers[1].base, 4096)

        work = _count_schedule_work(plan, prof)
        self.assertEqual(work["useful_bytes"], 2 * 24576)
        # 4 CTAs * 4 warps/CTA * 3 iters * 2 (load + store) = 96 mem ops
        self.assertEqual(work["mem_ops"], 4 * 4 * 3 * 2)
        self.assertEqual(work["issue_groups"], 0)

    def test_copy_plan_rejects_bad_geometry_and_overlap(self):
        # Non-divisible total_bytes
        with self.assertRaises(PlanError) as cm:
            copy_plan(
                total_bytes=4096,
                ctas=3,
                threads=64,
                vector_bytes=8,
                src_base=256,
                dst_base=8192,
                load_unit="ldst",
                store_unit="ldst",
            )
        self.assertIn("divisible", str(cm.exception))

        # Non-32-aligned thread count
        with self.assertRaises(PlanError) as cm:
            copy_plan(
                total_bytes=1024,
                ctas=1,
                threads=48,
                vector_bytes=4,
                src_base=256,
                dst_base=8192,
                load_unit="ldst",
                store_unit="ldst",
            )
        self.assertIn("32", str(cm.exception))

        # Explicit iterations mismatch
        with self.assertRaises(PlanError):
            copy_plan(
                total_bytes=8192,
                ctas=2,
                threads=64,
                vector_bytes=8,
                src_base=256,
                dst_base=16384,
                load_unit="ldst",
                store_unit="ldst",
                iterations=3,
            )

        # Overlapping buffers
        with self.assertRaises(PlanError) as cm:
            copy_plan(
                total_bytes=4096,
                ctas=2,
                threads=64,
                vector_bytes=16,
                src_base=1024,
                dst_base=2048,
                load_unit="ldst",
                store_unit="ldst",
            )
        self.assertIn("overlap", str(cm.exception))

    def test_mma_tile_plan_validates_lowers_and_counts_instructions(self):
        prof = _make_synthetic_profile()
        plan = mma_tile_plan(
            ctas=6,
            warps=4,
            k_steps=8,
            mma_unit="tensor",
            chain_ops=2,
            independent_ops=3,
            groups_per_op=4,
        )
        self.assertEqual(plan["schema"], PLAN_SCHEMA)
        self.assertEqual(plan["interval"], {"graph_launch": False})
        self.assertEqual(plan["buffers"], {})
        self.assertEqual(plan["labels"]["schedule"], "mma_tile")
        self.assertNotIn("core_mhz", plan["labels"])

        validate_plan(plan, profile=prof)
        lowered_text = lower(plan, prof)
        parsed = read_lowered(lowered_text)
        self.assertEqual(parsed.schema, LOWERED_SCHEMA)
        self.assertEqual(parsed.interval.graph_launch, 0)
        self.assertEqual(format_lowered(parsed), lowered_text)

        plan_gl = mma_tile_plan(
            ctas=6,
            warps=4,
            k_steps=8,
            mma_unit="tensor",
            graph_launch=True,
        )
        self.assertEqual(plan_gl["interval"], {"graph_launch": True})
        self.assertEqual(read_lowered(lower(plan_gl, prof)).interval.graph_launch, 1)

        with self.assertRaises(PlanError):
            mma_tile_plan(ctas=1, warps=1, k_steps=1, mma_unit="tensor", graph_launch=1)  # type: ignore[arg-type]
        with self.assertRaises(PlanError):
            copy_plan(
                total_bytes=1024,
                ctas=1,
                threads=32,
                vector_bytes=4,
                src_base=256,
                dst_base=4096,
                load_unit="ldst",
                store_unit="ldst",
                graph_launch="yes",  # type: ignore[arg-type]
            )
        self.assertEqual(len(parsed.buffers), 0)

        # Verify chain + independent + wait ops in lowered template
        tmpl = parsed.templates[0]
        # 1 loop + 2 chain issues + 3 indep issues + 1 wait = 7 ops
        self.assertEqual(len(tmpl.ops), 7)
        self.assertEqual(tmpl.ops[0].kind, 3)  # loop count=8, body=6
        self.assertEqual((tmpl.ops[0].a, tmpl.ops[0].b), (8, 6))
        self.assertEqual(tmpl.ops[1].deps, ())  # acc_0
        self.assertEqual(tmpl.ops[1].c, 0)
        self.assertEqual(tmpl.ops[2].deps, (0,))  # acc_1 depends on acc_0
        self.assertEqual(tmpl.ops[2].c, 1)
        self.assertEqual(tmpl.ops[3].deps, ())  # independent
        self.assertEqual(tmpl.ops[3].c, -1)
        self.assertEqual(tmpl.ops[6].kind, 1)  # wait on acc_1
        self.assertEqual(tmpl.ops[6].deps, (1,))

        work = _count_schedule_work(plan, prof)
        self.assertEqual(work["useful_bytes"], 0)
        self.assertEqual(work["mem_ops"], 0)
        # 6 CTAs * 4 warps * 8 steps * (2 + 3) ops * 4 groups/op = 3840 issue groups
        self.assertEqual(work["issue_groups"], 6 * 4 * 8 * (2 + 3) * 4)


if __name__ == "__main__":
    unittest.main()

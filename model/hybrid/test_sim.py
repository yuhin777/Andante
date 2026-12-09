"""Unit tests for DES primitives, services, DAG execution, and isolated stdlib CLI."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from . import Hardware, request
from .cache_sim import AccessPattern, L2WorkingSetState
from .hardware_model import BoardConfig
from .services import (
    alu_cycles,
    index_transform_cycles,
    launch_cycles,
    mma_cycles,
    selection_cycles,
    sfu_cycles,
    validate_calibration_card,
)
from .sim import (
    BoundedQueue,
    DESEngine,
    OperatorStage,
    ResourcePool,
    SharedBandwidthLink,
    TileWorkItem,
    execute_dag,
)


ROOT = Path(__file__).resolve().parent


def base_cal_card() -> dict:
    return {
        "dram_read_gbs": 1400.0,
        "dram_write_gbs": 1350.0,
        "dram_copy_gbs": 1300.0,
        "l2_bw_gbs": 4200.0,
        "l2_gather_gbs": 3000.0,
        "dram_gather_gbs": 700.0,
        "l2_latency_cycles": 200.0,
        "dram_latency_cycles": 350.0,
        "kernel_launch_cycles": 5500.0,
        "graph_launch_cycles": 1200.0,
        "mma_efficiency": {
            "bf16_k16": 0.85,
            "tf32_k16": 0.85,
            "fp16_k16": 0.85,
            "fp8_k32": 0.80,
            "mxfp4_k64": 0.90,
            "nvfp4_k64": 0.90,
            "int8_k32": 0.85,
            "int4_k64": 0.85,
        },
        "sfu_cycles_per_op": 1.0,
        "alu_cycles_per_op": 1.0,
        "topk_cycles_per_elem": 0.25,
        "csr_cycles_per_elem": 0.50,
    }


class TestDESPrimitives(unittest.TestCase):
    def test_resource_pool_arbitration_and_ii(self):
        eng = DESEngine()
        pool = ResourcePool(eng, "unit", capacity=1, policy="priority", min_grant_interval=5)
        order = []

        def req(tag: str, pri: int, hold: int) -> None:
            def granted() -> None:
                order.append((tag, eng.now))
                eng.schedule_after(hold, pool.release)

            pool.acquire(granted, priority=pri)

        req("first", pri=10, hold=2)
        req("low_pri", pri=20, hold=2)
        req("high_pri", pri=1, hold=2)
        eng.run()

        self.assertEqual(order[0], ("first", 0))
        # Waiters dispatched after min_grant_interval=5; high_pri wins over low_pri.
        self.assertEqual(order[1], ("high_pri", 5))
        self.assertEqual(order[2], ("low_pri", 10))
        self.assertEqual(pool.grants, 3)
        self.assertEqual(pool.peak_waiters, 2)
        self.assertAlmostEqual(pool.utilization(12), 6 / 12)

    def test_bounded_queue_backpressure_and_starvation(self):
        def run_case(cap: int) -> tuple[int | float, float, float]:
            eng = DESEngine()
            q = BoundedQueue(eng, "panels", capacity=cap)
            done_time = 0

            def produce(i: int) -> None:
                if i >= 4:
                    return
                eng.schedule_after(10, lambda: q.put(i, lambda: produce(i + 1)))

            def consume(i: int) -> None:
                nonlocal done_time
                if i >= 4:
                    done_time = eng.now
                    return

                def got(_item: int) -> None:
                    eng.schedule_after(20, lambda: consume(i + 1))

                q.get(got)

            produce(0)
            consume(0)
            eng.run()
            return done_time, q.producer_stall_cycles, q.empty_wait_cycles

        t1, stall1, empty1 = run_case(1)
        t2, stall2, empty2 = run_case(2)
        # Both wait 10 cy for panel 0, then consume 4 * 20 = 80 cy -> 90 cy total,
        # while cap=1 blocks producers much more than cap=2.
        self.assertEqual(t1, 90)
        self.assertEqual(t2, 90)
        self.assertGreater(stall1, stall2)
        self.assertEqual(empty1, 10)
        self.assertEqual(empty2, 10)

    def test_shared_bandwidth_link_processor_sharing_conservation(self):
        # Two simultaneous equal transfers finish at latency + 2*bytes/rate.
        eng = DESEngine()
        link = SharedBandwidthLink(eng, "dram", bytes_per_cycle=100.0, base_latency_cycles=10)
        finishes = []
        link.submit(1000, lambda: finishes.append(eng.now))
        link.submit(1000, lambda: finishes.append(eng.now))
        eng.run()
        self.assertEqual(finishes, [30, 30])
        self.assertAlmostEqual(link.delivered_bytes, 2000.0)
        self.assertAlmostEqual(link.active_time * link.bytes_per_cycle, 2000.0)

        # Staggered transfers conserve total bandwidth.
        eng2 = DESEngine()
        link2 = SharedBandwidthLink(eng2, "dram", bytes_per_cycle=100.0, base_latency_cycles=10)
        staggered = []
        link2.submit(1000, lambda: staggered.append(("A", eng2.now)))
        eng2.schedule_after(5, lambda: link2.submit(1000, lambda: staggered.append(("B", eng2.now))))
        eng2.run()
        self.assertEqual(staggered, [("A", 25), ("B", 30)])
        self.assertAlmostEqual(link2.delivered_bytes, 2000.0)
        self.assertAlmostEqual(link2.active_time * link2.bytes_per_cycle, 2000.0)

    def test_shared_bandwidth_link_terminates_when_size_does_not_divide_rate(self):
        # 20e6 bytes at the RTX 5090 DRAM rate (1400 GB/s, 2895 MHz) used to
        # leave a ~1e-9 byte residual and reschedule at the same timestamp forever.
        eng = DESEngine()
        rate = 1000.0 * 1400.0 / 2895.0
        link = SharedBandwidthLink(eng, "dram", bytes_per_cycle=rate)
        finishes = []
        link.submit(20_000_000, lambda: finishes.append(eng.now))
        eng.max_steps = 1000
        eng.run()
        self.assertEqual(len(finishes), 1)
        self.assertAlmostEqual(finishes[0], 20_000_000 / rate, places=3)
        self.assertLess(eng.steps, 10)
        self.assertAlmostEqual(link.delivered_bytes, 20_000_000.0, delta=1.0)


class TestServices(unittest.TestCase):
    def test_compute_card_needs_no_sparse_selection_keys(self):
        # A GEMM-style card carries memory, launch and MMA rates only.
        card = base_cal_card()
        del card["topk_cycles_per_elem"]
        del card["csr_cycles_per_elem"]
        validate_calibration_card(card)
        board = BoardConfig.from_profile("rtx5090_sm120")
        self.assertGreater(mma_cycles(board, card, 2 * 4096**3, "bf16_k16", 170), 0)
        self.assertGreater(index_transform_cycles(board, card, 8, 512, 128, "page_map", 170), 0)
        stage = OperatorStage(
            name="gemm",
            launch_mode="kernel",
            threads_per_cta=128,
            regs_per_thread=64,
            num_ctas=170,
            mma_flops=2 * 128 * 128 * 4096,
            mma_precision="bf16_k16",
            read_bytes=2 * 128 * 4096 * 2,
            write_bytes=128 * 128 * 2,
        )
        self.assertGreater(execute_dag(board, card, [stage], max_steps=100_000).complete_cycles, 0)

        # The sparse estimators still require their own parameter.
        with self.assertRaisesRegex(ValueError, "topk_cycles_per_elem"):
            selection_cycles(board, card, 8, 1024, 512, "radix_topk", 170)
        with self.assertRaisesRegex(ValueError, "csr_cycles_per_elem"):
            index_transform_cycles(board, card, 8, 512, 128, "invert_csr", 170)
    def test_reject_leakage_keys(self):
        for bad_key in ("target_ms", "measured_ms", "holdout_ms", "oracle_ms"):
            card = base_cal_card()
            card[bad_key] = 1.23
            with self.subTest(bad_key=bad_key), self.assertRaises(ValueError):
                validate_calibration_card(card)

    def test_service_estimators(self):
        board = BoardConfig.from_profile("rtx5090_sm120")
        card = base_cal_card()
        self.assertGreater(mma_cycles(board, card, 1024 * 1024, "mxfp4_k64", 170), 0)
        self.assertEqual(
            mma_cycles(board, card, 1024 * 1024, "mxfp4_k64", 170, tensor_partitions=2),
            2 * mma_cycles(board, card, 1024 * 1024, "mxfp4_k64", 170, tensor_partitions=4),
        )
        self.assertGreater(sfu_cycles(board, card, 100000, 170), 0)
        self.assertGreater(alu_cycles(board, card, 100000, 170), 0)
        self.assertEqual(launch_cycles(board, card, "graph_node"), 1200)
        self.assertEqual(launch_cycles(board, card, "kernel"), 5500)

        t_mask = selection_cycles(board, card, 1024, 4096, 512, "threshold_mask", 170)
        t_radix = selection_cycles(board, card, 1024, 4096, 512, "radix_topk", 170)
        t_two = selection_cycles(board, card, 1024, 4096, 512, "two_stage_topk", 170)
        t_hw = selection_cycles(board, card, 1024, 4096, 512, "hw_streaming_radix", 170)
        self.assertLess(t_mask, t_radix)
        self.assertLessEqual(t_radix, t_two)
        self.assertLess(t_hw, t_radix)

        self.assertGreater(index_transform_cycles(board, card, 1024, 512, 128, "page_map", 170), 0)
        self.assertGreater(index_transform_cycles(board, card, 1024, 512, 128, "tail_append", 170), 0)
        self.assertGreater(index_transform_cycles(board, card, 1024, 16, 4096, "invert_csr", 170), 0)

    def test_two_stage_topk_no_merge_when_single_chunk(self):
        # When n_cand <= 2*k, chunks=1 and stage-2 merge cost is zero.
        board = BoardConfig.from_profile("rtx5090_sm120")
        card = base_cal_card()

        # Single-chunk case: n_cand=100, k_select=64 -> 2*eff_k=128 >= 100 -> chunks=1.
        single = selection_cycles(board, card, 1024, 100, 64, "two_stage_topk", 170)

        # Multi-chunk case: n_cand=4096, k_select=512 -> 2*eff_k=1024 < 4096 -> chunks>1.
        multi = selection_cycles(board, card, 1024, 4096, 512, "two_stage_topk", 170)

        # Single-chunk has no stage-2 merge so it must be cheaper than multi-chunk.
        self.assertLess(single, multi)
        # Stage-1 is still counted, so the result must be positive.
        self.assertGreater(single, 0)


class TestDAGSimulation(unittest.TestCase):
    def test_double_buffering_and_determinism(self):
        board = BoardConfig.from_profile("rtx5090_sm120")
        card = base_cal_card()

        def make_stage(depth: int) -> list[OperatorStage]:
            return [
                OperatorStage(
                    name="attn",
                    launch_mode="none",
                    threads_per_cta=128,
                    regs_per_thread=64,
                    num_ctas=170,
                    read_bytes=1024 * 1024,
                    num_panels=4,
                    panel_buffer_depth=depth,
                    compute_cycles_override=2000,
                )
            ]

        s1 = execute_dag(board, card, make_stage(1))
        s2 = execute_dag(board, card, make_stage(2))
        s2_repeat = execute_dag(board, card, make_stage(2))

        self.assertEqual(s2, s2_repeat)
        self.assertLess(s2.complete_cycles, s1.complete_cycles)
        self.assertGreater(s1.backpressure_stall_cycles, s2.backpressure_stall_cycles)
        self.assertGreater(s2.overlap_cycles, s1.overlap_cycles)

    def test_heterogeneous_cta_load_balancing(self):
        board = BoardConfig.from_profile("rtx5090_sm120")
        card = base_cal_card()
        # 171 CTAs on 170 SMs (1 CTA/SM due to SMEM): CTA 0 is short (100 cy),
        # CTAs 1..169 are long (1000 cy), CTA 170 is 200 cy -> finishes on SM 0 at 300 cy.
        items = [TileWorkItem(item_id=0, compute_cycles_override=100)]
        items.extend(TileWorkItem(item_id=i, compute_cycles_override=1000) for i in range(1, 170))
        items.append(TileWorkItem(item_id=170, compute_cycles_override=200))

        stage = OperatorStage(
            name="causal",
            launch_mode="none",
            threads_per_cta=128,
            regs_per_thread=64,
            smem_bytes=60000,
            work_items=items,
        )
        summary = execute_dag(board, card, [stage])
        self.assertEqual(summary.complete_cycles, 1000)

    def test_andante_dedicated_k64_overlap_and_l2_working_set(self):
        card = base_cal_card()
        base_board = BoardConfig.from_profile("rtx5090_sm120")
        ext_board = BoardConfig.from_profile(
            "rtx5090_sm120",
            overrides={
                "extensions": {
                    "enabled": True,
                    "dedicated_k64": True,
                    "streaming_selector": True,
                    "k64_partitions": 4,
                }
            },
        )

        # Concurrent indexer (K64 + selector) and attention (BF16 K16) across 170 SMs.
        stages = [
            OperatorStage(
                name="indexer",
                launch_mode="none",
                threads_per_cta=128,
                regs_per_thread=64,
                num_ctas=170,
                mma_flops=8 * 64 * 1024 * 128 * 2,
                mma_precision="mxfp4_k64",
                selection_rows=8,
                selection_candidates=1024,
                selection_k=512,
                use_andante_k64=True,
                use_andante_selector=True,
            ),
            OperatorStage(
                name="attention",
                launch_mode="none",
                threads_per_cta=256,
                regs_per_thread=64,
                num_ctas=170,
                mma_flops=32 * 512 * 512 * 2,
                mma_precision="bf16_k16",
                sfu_ops=32 * 512,
            ),
        ]

        res_base = execute_dag(base_board, card, stages, max_steps=100_000)
        res_ext = execute_dag(ext_board, card, stages, max_steps=100_000)
        self.assertLess(res_ext.complete_cycles, res_base.complete_cycles)
        self.assertGreater(res_ext.resource_utilization["andante_k64"], 0.0)

        # Cross-stage L2 working-set retention vs eviction.
        prod_cons_fit = [
            OperatorStage(
                name="prod",
                launch_mode="none",
                num_ctas=1,
                write_bytes=1_000_000,
                write_buffer="idx",
                compute_cycles_override=100,
            ),
            OperatorStage(
                name="cons",
                after=("prod",),
                launch_mode="none",
                num_ctas=1,
                read_bytes=1_000_000,
                read_buffer="idx",
                compute_cycles_override=100,
            ),
        ]
        fit_summary = execute_dag(base_board, card, prod_cons_fit, max_steps=100_000)
        self.assertAlmostEqual(fit_summary.l2_hit_bytes, 1_000_000.0)
        self.assertAlmostEqual(fit_summary.dram_read_bytes, 0.0)

        # Evict "idx" with a huge intermediate buffer -> consumer falls back to DRAM.
        evict_l2 = L2WorkingSetState(l2_capacity_bytes=1_000_000)
        prod_cons_evict = [
            OperatorStage(
                name="prod",
                launch_mode="none",
                num_ctas=1,
                write_bytes=1_000_000,
                write_buffer="idx",
                compute_cycles_override=10,
            ),
            OperatorStage(
                name="thrash",
                after=("prod",),
                launch_mode="none",
                num_ctas=1,
                read_bytes=20_000_000,
                compute_cycles_override=10,
            ),
            OperatorStage(
                name="cons",
                after=("thrash",),
                launch_mode="none",
                num_ctas=1,
                read_bytes=1_000_000,
                read_buffer="idx",
                compute_cycles_override=10,
            ),
        ]
        evict_summary = execute_dag(
            base_board, card, prod_cons_evict, l2_state=evict_l2, max_steps=100_000
        )
        self.assertGreater(evict_summary.stages["cons"].dram_read_bytes, 999_000.0)

    def test_isolated_stdlib_only_execution(self):
        device = Hardware.load("rtx5090_sm120")
        cal = base_cal_card()
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dest = tmp_path / "model/hybrid"
            plugin = dest / "workloads/synthetic_des"
            plugin.mkdir(parents=True)
            for py_file in ROOT.glob("*.py"):
                if not py_file.name.startswith("test_"):
                    shutil.copy(py_file, dest / py_file.name)
            shutil.copy(ROOT / "workloads/__init__.py", dest / "workloads/__init__.py")
            (dest / "hardware").mkdir()
            for json_file in (ROOT / "hardware").glob("*.json"):
                shutil.copy(json_file, dest / "hardware" / json_file.name)

            (plugin / "__init__.py").write_text(
                "from ... import Prediction\n"
                "from ...cache_sim import AccessPattern\n"
                "from ...hardware_model import BoardConfig\n"
                "from ...services import validate_calibration_card\n"
                "from ...sim import OperatorStage, execute_dag\n"
                "def evaluate(device, calibration, inputs):\n"
                "    validate_calibration_card(calibration)\n"
                "    board = BoardConfig.from_hardware(device, inputs.get('overrides'))\n"
                "    pat = AccessPattern(entry_bytes=64, tokens_per_block=4, alignment_bytes=64, num_selected_blocks=16)\n"
                "    stages = [\n"
                "        OperatorStage(name='score', launch_mode='graph_node', num_ctas=4, mma_flops=65536, mma_precision='mxfp4_k64', write_bytes=4096, write_buffer='ids'),\n"
                "        OperatorStage(name='attn', after=('score',), launch_mode='graph_node', num_ctas=4, access_pattern=pat, mma_flops=65536, mma_precision='bf16_k16', num_panels=2, panel_buffer_depth=2),\n"
                "    ]\n"
                "    summary = execute_dag(board, calibration, stages)\n"
                "    return [Prediction('synth', 'baseline', 'des', {'complete': summary.complete_cycles})], {}\n"
            )

            job = request("synthetic_des", device, cal, {"overrides": {"extensions": {"enabled": True}}})
            (tmp_path / "job.json").write_text(json.dumps(job))
            cmd = [sys.executable, "-E", "-B", "-S", "-m", "model.hybrid", "predict", "job.json", "out.json"]
            subprocess.run(cmd, cwd=tmp_path, check=True)
            out = json.loads((tmp_path / "out.json").read_text())
            self.assertEqual(out["schema"], "andante.prediction.v1")
            self.assertEqual(out["workload"], "synthetic_des")
            self.assertGreater(out["results"][0]["cycles"]["complete"], 0)


if __name__ == "__main__":
    unittest.main()

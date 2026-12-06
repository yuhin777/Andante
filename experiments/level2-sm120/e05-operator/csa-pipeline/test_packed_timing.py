"""Tests for grouped kernel statistics, rank lifetimes and boundary labels."""
from pathlib import Path
import tempfile
import unittest

import packed_timing as p


class Timing(unittest.TestCase):
    def test_controller_accounting(self):
        prefix = """-gpgpu_n_mem 1
-gpgpu_n_mem_per_ctrlr 1
-gpgpu_simple_dram_model 0
"""
        block = """kernel_name = stock_select_v2_kernel
kernel_launch_uid = {uid}
gpu_tot_sim_cycle = {end}
gpu_tot_occupancy = 21.2%
total dram reads = 0
DRAM[0]: 16 bks, busW=4 BL=16 CL=24
n_cmd=12 n_rd={reads} n_rd_L2_A=1 n_write=2 n_wr_bk=1
L2_total_cache_accesses = 300
L2_total_cache_misses = 42
icnt_total_pkts_mem_to_simt=150
icnt_total_pkts_simt_to_mem=140
"""
        with tempfile.TemporaryDirectory() as out:
            f = Path(out) / "sim.log"
            data = prefix + block.format(uid=1, end=10, reads=3) + block.format(uid=2, end=20, reads=5)
            f.write_text(data)
            _, _, counts = p.parse_log(f)
            self.assertEqual(counts["dram_read_B"], 6*64)
            self.assertEqual(counts["dram_write_B"], 3*64)
            f.write_text(data.replace("n_mem 1", "n_mem 2"))
            with self.assertRaisesRegex(ValueError, "traffic"):
                p.parse_log(f)
            f.write_text(data + "observed_kernel_uid=1 first_issue=1 retired=9\n")
            with self.assertRaisesRegex(ValueError, "partial"):
                p.parse_log(f)

    def test_no_invented_retirement(self):
        blocks = [([1, 2, 3], ["prepare", "select", "map"], 70), ([4], ["attention"], 100)]
        w = dict(mode="shipping", rows=1024, group=1024, batch=1, prep=1)
        report = dict(workload=w, gpu_tot_sim_cycle=100)
        result = p.boundaries(report, p.stages(blocks, {}, False))
        self.assertEqual(result["C_cycles"], 100)
        self.assertIsNone(result["B_cycles"])
        self.assertIsNone(result["A_cycles"])
        measured = p.stages(blocks, {1: 10, 2: 60, 3: 68, 4: 98}, False)
        result = p.boundaries(report, measured)
        self.assertEqual((result["A_cycles"], result["B_cycles"]), (50, 90))
        self.assertEqual(result["attention_cycles"], 32)
        self.assertTrue(all(r[2] is None for r in p.stages(blocks, {}, True)[:3]))

    def test_early_and_prepared(self):
        w = dict(mode="pipeline", rows=2, group=2, batch=1, prep=3)
        row = dict(submit_cycle=14, first_dot_cycle=17, id_publish_cycle=45,
                   slot_release_cycle=51, final_writeback_cycle=93)
        report = dict(workload=w, groups=[row], gpu_tot_sim_cycle=100)
        kernels = [(1, "prepare", 10), (2, "submit", 16), (3, "prepare", 36),
                   (4, "map", 54), (5, "attention", 100)]
        result = p.boundaries(report, kernels)
        self.assertTrue(result["includes_late_preparation"])
        self.assertEqual((result["A_cycles"], result["B_cycles"], result["C_cycles"]), (35, 90, 100))
        w["prep"] = 0
        prepared = p.boundaries(report, [kernels[i] for i in (1, 3, 4)])
        self.assertIsNone(prepared["C_cycles"])
        self.assertEqual(prepared["first_dot_to_last_write_cycles"], 77)

    def test_scan_floor(self):
        groups = [dict(group_id=i, first_dot_cycle=1+i*50, last_dot_cycle=45+i*50,
                       id_publish_cycle=50+i*50, final_writeback_cycle=70+i*50)
                  for i in range(2)]
        events = [dict(group_id=i, domain=d, candidates=n)
                  for i in range(2) for d, n in ((0, 3), (0, 5), (1, 6))]
        hw = dict(fp4_lanes=20, q_fanout=2)
        row = p.scan_bounds(groups, events, hw)[1]
        self.assertEqual(row["scan_floor_cycles"], 35)
        self.assertEqual(row["unavoidable_dot_spill_cycles"], 15)
        self.assertEqual((row["min_even_lanes_plain"], row["min_even_lanes_paired"]), (26, 32))
        self.assertEqual(p.scan_bounds(groups, events, dict(fp4_lanes=20))[1]["scan_floor_cycles"], 26)
        with self.assertRaisesRegex(ValueError, "dot floor"):
            p.scan_bounds(groups, events, dict(fp4_lanes=2))
        with self.assertRaisesRegex(ValueError, "inversion"):
            p.stages([([2, 1], ["submit", "map"], 90)], {}, False)

    def test_refill_control(self):
        w = dict(mode="pipeline2", group=2, rows=5, packing=2, prep=3, group_plan=[1, 2, 2])
        groups = [{}, {}, dict(early_refills_before_last_release=1)]
        def case(fused, roles, cycles):
            v = dict(w, fused=fused)
            counts = p.check_launches(v, groups, [(i, r, None) for i, r in enumerate(roles)])
            return dict(workload=v, hardware={}, schedule_counts=counts, cycles=cycles)
        self.assertEqual(p.stage("_Z16map_ready_refill..."), "refill")
        prefix = ["prepare", "submit", "submit", "prepare"]
        tail = ["attention", "map", "attention", "map", "attention"]
        a = case(0, prefix + ["map", "submit"] + tail, 100)
        b = case(1, prefix + ["refill"] + tail, 95)
        self.assertEqual(p.refill_pair(a, b)["cycles_saved"], 5)
        self.assertEqual(b["schedule_counts"]["early_refills"], 1)
        with self.assertRaisesRegex(ValueError, "unmatched"):
            p.refill_pair(a, dict(b, workload=dict(b["workload"], mode="pipeline")))
        with self.assertRaisesRegex(ValueError, "launch order"):
            case(1, prefix + ["map", "submit"] + tail, 95)

    def test_four_primes_before_late_preparation(self):
        w = dict(mode="pipeline4", prep=3)
        roles = ["prepare"] + ["submit"]*4 + ["prepare", "map", "submit", "attention"]
        roles += ["map", "attention"]*4
        def check():
            return p.check_launches(w, [{}]*5, [(i, role, None) for i, role in enumerate(roles)])
        self.assertEqual(check()["launches"], 15)
        roles[4], roles[5] = roles[5], roles[4]
        with self.assertRaisesRegex(ValueError, "preparation interrupts"):
            check()

    def test_depth_control(self):
        a = dict(workload=dict(mode="pipeline2", prep=3), hardware={"tags": 4}, cycles=100)
        b = dict(a, workload=dict(mode="pipeline4", prep=3), cycles=103, scan_bounds=[{}]*5)
        self.assertEqual(p.depth_pair(a, b)["cycles_saved"], -3)
        for bad in (dict(a, hardware={"tags": 2}), dict(a, workload=dict(mode="pipeline2", prep=2))):
            with self.assertRaisesRegex(ValueError, "unmatched depth"):
                p.depth_pair(bad, b)
        with self.assertRaisesRegex(ValueError, "unused"):
            p.depth_pair(a, dict(b, scan_bounds=[{}]*2))

    def test_pair_requires_identical_controls(self):
        w = dict(mode="serial", rows=2, group=2, batch=1, packing=2, length=131072)
        service = dict(pre=0, groups=[dict(producer=45, mapper=5, attention=50)], post=0)
        s = dict(workload=w, cycles=100, hardware={"lanes": 16}, boundaries=dict(serial_service=service))
        b = dict(s, workload=dict(w, mode="pipeline"))
        self.assertIsNone(p.pair(s, b)["eta"])
        for mismatch in (dict(hardware={"lanes": 32}), dict(workload=dict(b["workload"], prep=3)),
                         dict(workload=dict(b["workload"], group_plan=[1, 1]))):
            with self.assertRaisesRegex(ValueError, "unmatched"):
                p.pair(s, dict(b, **mismatch))


if __name__ == "__main__":
    unittest.main()

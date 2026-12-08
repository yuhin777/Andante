"""Independent edge, conservation and configuration checks."""

import json
from pathlib import Path
import unittest

import architecture as model


PROFILE = """
-gpgpu_n_clusters 170
-gpgpu_clock_domains 2895:2895:2317:13801
-gpgpu_n_mem 16
-gpgpu_n_sub_partition_per_mchannel 8
-gpgpu_cache:dl2 S:256:128:24,L:B:m:L:P,A:192:96,32:0,32
-gpgpu_l2_rop_latency 260
-dram_latency 254
"""


class ArchitectureTest(unittest.TestCase):
    def test_exclusive_tensor_budget(self):
        cfg = json.loads(Path(__file__).with_name("sm120.json").read_text())
        model.validate_config(cfg, PROFILE)
        with self.assertRaises(ValueError):
            model.validate_config(cfg, PROFILE.replace("2317", "2895"))
        for arm in ("P1", "P2", "P3"):
            cfg["designs"][arm]["native_k64"] = True
            with self.assertRaises(ValueError):
                model.validate_config(cfg, PROFILE)
            cfg["designs"][arm]["native_k64"] = False
        cfg["andante"]["peer_feedback"] = True
        with self.assertRaises(ValueError):
            model.validate_config(cfg, PROFILE)

    def test_boundaries(self):
        t = model.timeline(20, 150, 140, 8)
        self.assertEqual([t[k] for k in model.SPANS], [170, 150, 132, 160])
        self.assertEqual(t["retirement_tail"], 10)
        with self.assertRaises(ValueError):
            model.timeline(20, 130, 140, 8)
        with self.assertRaises(ValueError):
            model.replay_arm(dict(waves=[{}]*25), 20)

    def test_mixed_wave_and_drain(self):
        def wave(s, c, delay, barrier):
            return dict(scans=bool(s), consumers=bool(c), origin=100, begin=102,
                        consumer_begin=100+delay, calibrated_origin=80,
                        calibrated_scan_end=80+s, calibrated_consumer_end=80+c, barrier=barrier)
        data = dict(launch_credit=5, waves=[wave(12, 0, 0, 1), wave(12, 22, 2, 3),
                                          wave(12, 20, 0, 3), wave(0, 20, 0, 3)])
        self.assertEqual(model.critical_path(data), (89, 0))
        self.assertEqual(model.critical_path(data, scan_scale=2), (101, 1))
        self.assertEqual(model.critical_path(data, consumer_scale=0.5), (61, 1))
        factor = model.break_even(data, 101, "scan_scale")
        self.assertLess(model.critical_path(data, scan_scale=factor-1e-6)[0], 101)
        self.assertGreaterEqual(model.critical_path(data, scan_scale=factor+1e-6)[0], 101)
        self.assertIsNone(model.break_even(data, 10, "scan_scale"))
        with self.assertRaises(ValueError):
            model.critical_path(data, consumer_scale=float("nan"))

    def test_carry_and_zero_work(self):
        waves = [dict(groups=i) for i in (2, 2, 1, 0)]
        self.assertEqual(model.distribute(9, waves), [3, 4, 2, 0])
        with self.assertRaises(ValueError):
            model.distribute(3, [waves[-1]])


if __name__ == "__main__":
    unittest.main()

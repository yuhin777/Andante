"""Independent edge, conservation and configuration checks."""

import json
from pathlib import Path
import unittest

from model.hybrid.workloads.csa import architecture as model
from model.hybrid import Hardware


class ArchitectureTest(unittest.TestCase):
    def test_exclusive_tensor_budget(self):
        cfg = {**Hardware.load("rtx5090").spec, **json.loads(Path(__file__).with_name("study.json").read_text())}
        model.validate_config(cfg)
        with self.assertRaises(ValueError):
            model.validate_config(dict(cfg, profile="paper-e3"))
        with self.assertRaises(ValueError):
            model.validate_config(dict(cfg, mhz=dict(cfg["mhz"], l2=2895)))
        for arm in ("P1", "P2", "P3"):
            cfg["designs"][arm]["native_k64"] = True
            with self.assertRaises(ValueError):
                model.validate_config(cfg)
            cfg["designs"][arm]["native_k64"] = False
        cfg["andante"]["peer_feedback"] = True
        with self.assertRaises(ValueError):
            model.validate_config(cfg)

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
        for bad in (float("nan"), True, False):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                model.critical_path(data, consumer_scale=bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                model.critical_path(data, scan_scale=bad)

        zero_scan = dict(launch_credit=5, waves=[wave(0, 20, 0, 3)])
        self.assertIsNone(model.break_even(zero_scan, 1000, "scan_scale"))

        # Serialized (no_overlap=True) P2-like wave: delay == scan + 1 at nominal scale.
        p2 = dict(launch_credit=5, no_overlap=True,
                  waves=[wave(12, 23, 13, 3), wave(0, 20, 0, 3)])
        # Wave 1: scan = 12, delay = 13 (= scan + 1), consumer = 13 + 10 = 23; wave 2: 20.
        self.assertEqual(model.critical_path(p2), (5 + 23 + 3 + 20 + 3, 0))
        # Scaling scan by 2 makes scan = 2 + 10*2 = 22, pushing serialized consumer start to 23.
        self.assertEqual(model.critical_path(p2, scan_scale=2), (5 + 33 + 3 + 20 + 3, 0))
        # Scaling consumer by 0.5 while scan=2 still starts consumer after scan + 1 = 23.
        self.assertEqual(model.critical_path(p2, scan_scale=2, consumer_scale=0.5),
                         (5 + 28 + 3 + 10 + 3, 0))

    def test_carry_and_zero_work(self):
        waves = [dict(groups=i) for i in (2, 2, 1, 0)]
        self.assertEqual(model.distribute(9, waves), [3, 4, 2, 0])
        with self.assertRaises(ValueError):
            model.distribute(3, [waves[-1]])


if __name__ == "__main__":
    unittest.main()

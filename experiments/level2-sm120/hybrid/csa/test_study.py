"""Reject stale inputs, wrong service units and inconsistent counterfactuals."""

import csv
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import flashgpu
import calibration
import replay
import run

arch = run.architecture


PROFILE = """
-gpgpu_n_clusters 170
-gpgpu_clock_domains 2895:2895:2317:13801
-gpgpu_n_mem 16
-gpgpu_n_sub_partition_per_mchannel 8
-gpgpu_cache:dl2 S:256:128:24,L:B:m:L:P,A:192:96,32:0,32
-gpgpu_l2_rop_latency 260
-dram_latency 254
"""


class StudyTest(TestCase):
    def test_instruction_profile(self):
        cfg = replay.config()
        flashgpu.check_profile(cfg, PROFILE)
        with self.assertRaises(ValueError):
            flashgpu.check_profile(cfg, PROFILE.replace("2317", "2895"))

    def test_copy_and_duplicate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "samples.csv"
            with path.open("w") as f:
                w = csv.writer(f)
                w.writerow(("probe", "rep", "duration", "work", "unit"))
                for i in range(13):
                    w.writerow(("dram_copy", i, 0.5, 805306368, "ms"))
            self.assertEqual(calibration.bandwidth(path), 1610.613)
            with path.open("a") as f:
                f.write("dram_copy,0,0.5,805306368,ms\n")
            with self.assertRaises(ValueError):
                calibration.bandwidth(path)

    def test_read_only_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            source = d / "module.hpp"
            source.write_text("v1")
            replay.dump(d / "sources.json", {str(source): replay.digest(source), "exe": "a"*64})
            replay.dump(d / "inputs.json", {"fixture": "b"*64})
            with patch.object(replay, "sources", return_value=[source]), \
                    patch.object(replay, "input_hashes", return_value={"fixture": "b"*64}):
                replay.receipts(d, d, {})
                source.write_text("v2")
                with self.assertRaisesRegex(ValueError, "Stale replay build"):
                    replay.receipts(d, d, {})
                source.write_text("v1")
                replay.dump(d / "inputs.json", {})
                with self.assertRaisesRegex(ValueError, "Stale joint inputs"):
                    replay.receipts(d, d, {})

    def test_hybrid_requires_score_accounting(self):
        cfg = replay.config()["andante"]
        data = dict(H=128*1024, sms=170, rows=8, panels=2, registers=168, slots=6,
                    peer_feedback=False, launch_credit=5501, waves=[{}]*26,
                    latency=1, efficiency=0.8, consumer_ms=12)
        for serial in (False, True):
            schedule = dict(data, no_overlap=serial)
            arch.replay_identity(dict(schedule, score_sum=100), 128, cfg, 12, 0.8, serialized=serial)
            with self.subTest(serial=serial), self.assertRaisesRegex(ValueError, "score_sum"):
                arch.replay_identity(schedule, 128, cfg, 12, 0.8, serialized=serial)

    def test_matched_ledger(self):
        # One launch, 25 scans, 25 consumers and a separate consumer-only drain.
        waves = []
        for n in range(26):
            gate = 1 if n < 25 else 0
            scan = 100*gate
            cost = gate + scan + (50 if n else 0) + 1
            waves.append(dict(wave=n+1, groups=gate, origin=0, begin=gate,
                              scan_end=gate+scan, score_end=91*gate,
                              calibrated_origin=0, calibrated_release=cost))
        release = 10 + sum(w["calibrated_release"] for w in waves)
        p2 = dict(no_overlap=True, launch_credit=10, waves=waves, score_elements=25000,
                  score_sum=2250, scan_sum=2500, calibrated_first_grant=15,
                  calibrated_last_output=release-1, calibrated_release=release)
        p3 = dict(p2, no_overlap=False, calibrated_last_output=release-1001,
                  calibrated_release=release-1000)
        b1 = dict(arch.timeline(500, 4200, 4198, 20), index=3000)
        sw = dict(B0=arch.timeline(500, 4400, 4398, 20), B1=b1,
                  prediction=dict(work=dict(visible_scores=25000)), index_breakdown=dict(standalone_selection=40))
        cost = dict(score_us=3, select_us=1, scores=25000, stage="resident")
        bridge = arch.attribution(sw, p2, p3, cost, 0, 1000, 1000)
        self.assertEqual(bridge["effects"]["overlap"]["saved"]["complete"], 1000)
        self.assertEqual(bridge["charges"]["score_write"], 100)
        self.assertEqual(bridge["charges"]["software_selection"], 1040)
        self.assertEqual(bridge["arms"]["B1_matched"]["index_to_output"], 3000+1250+26)
        self.assertEqual(bridge["waves"][-1]["P1"], 51)
        self.assertEqual(bridge["effects"]["scoring_only"]["saved"]["complete"], 3000-2250-25)
        with self.assertRaises(ValueError):
            arch.attribution(sw, dict(p2, score_elements=24999), p3, cost, 0, 1000, 1000)

    def test_variant_matrix(self):
        cfg = replay.config()
        with patch.object(replay, "inputs", return_value=("fixture", "trace", 12.3)), \
                patch.object(replay, "efficiency", return_value=0.82):
            tasks = {n: (a, f) for n, a, f in replay.plan(Path(), cfg)}
            primary = {n: (a, f) for n, a, f in replay.plan(Path(), cfg, primary_only=True)}
        self.assertEqual(primary, {n: args for n, args in tasks.items() if n.endswith(("-P2", "-P3"))})
        self.assertEqual(len(primary), 6)
        self.assertEqual(len(tasks), 26)
        for k in (128, 256, 512):
            self.assertIn("--no-overlap", tasks[f"h{k}-P2"][1])
            self.assertNotIn("--no-overlap", tasks[f"h{k}-P3"][1])
            self.assertEqual(tasks[f"h{k}-dense_P2"][0][-2:], ["2", "1"])
        self.assertEqual(tasks["h128-unique_slow"][0][4:7], ["0.65", "1", "26"])

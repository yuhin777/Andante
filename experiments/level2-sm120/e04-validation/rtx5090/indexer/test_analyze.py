"""Regression tests for the replay evidence gates. No simulator required."""

import json
from pathlib import Path
import tempfile
import unittest

from analyze import overlap, scan, traffic, verify_launch
from replay import BLOCKS, CAPTURE, sha


class Evidence(unittest.TestCase):
    def test_launch(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "observer.so").write_bytes(b"observer")
            (path / "wall.txt").write_text("1.000")
            run = dict(case="off85", cpus=list(range(8)), command=["attention_sim", "seed-713", "85"],
                       app_sha256="a"*64, runtime_sha256="b"*64, observer_sha256=sha(path/"observer.so"),
                       manifest_sha256=CAPTURE, blocks_sha256=BLOCKS)

            def check(record, score):
                (path / "run.json").write_text(json.dumps(record))
                verify_launch(path, score, "off85", study, "")

            for study, switches in ((None, {}), ("uniform", {"ANDANTE_METRICS": "1"})):
                run["switches"] = switches
                if study:
                    run["study"] = study
                good = dict(run, wall_seconds=1.)
                check(run, good)
                for field in run:
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        check({k: v for k, v in run.items() if k != field}, good)
                for change in (dict(cpus=[0]*8), dict(switches={"ANDANTE_SCAN": "X"}),
                               dict(observer_sha256="0"*64), dict(command=["attention_sim", "seed-713", "1"])):
                    with self.assertRaises(ValueError):
                        check(run | change, good | change)
                with self.assertRaises(ValueError):
                    check({}, good)
                with self.assertRaises(ValueError):
                    check(run, dict(good, wall_seconds=2100))

    def test_traffic(self):
        cache = "".join(f"L2_cache_bank[{i}]: Access = {1+int(i<72)}, Miss = {int(i<96)}, "
                        f"Miss_rate = 0.5, Pending_hits = {int(i<5)}, Reservation_fails = {int(i<7)}\n"
                        for i in range(128))
        cache += ("L2_total_cache_accesses = 200\nL2_total_cache_misses = 96\n"
                  "L2_total_cache_pending_hits = 5\nL2_total_cache_reservation_fails = 7\n")
        cache += ("icnt_total_pkts_mem_to_simt=200\nicnt_total_pkts_simt_to_mem=200\n"
                  "gpu_stall_dramfull = 3\n")
        one = "n_cmd=50 n_req=10 n_rd=4 n_rd_L2_A=1 n_write=2 n_wr_bk=3 bw_util=0.5\n"
        log = cache + 16 * one + "total dram reads = 0\n"
        self.assertEqual(traffic(log), dict(l2_accesses=200, l2_misses=96, l2_pending_hits=5,
                                            l2_reservation_fails=7, partition_backpressure=3,
                                            dram_reads=80, dram_writes=80))
        for invalid in (log + one, log.replace("n_req=10", "n_req=11"),
                        log.replace("n_req=10", "n_req=11", 1).replace("n_req=10", "n_req=9", 1),
                        log.replace("misses = 96", "misses = 999"), log.replace("[2]", "[1]"),
                        log.replace("simt_to_mem=200", "simt_to_mem=202")):
            with self.assertRaises(ValueError):
                traffic(invalid)

    def test_drain(self):
        first = 10
        elapsed = 100 + 6 * 576
        finish = first + elapsed + 127 * 576 // 128
        log = "andante_bind mode=smoke base=128 limit=6656 frame=576 groups=6 phase=0\n"
        for i in range(128):
            log += (f"andante_sm sm={i*170//128} skew={i*576//128} issued=204 returned=204 "
                    f"completed=6 peak=120 initial=100 recurring=0 gaps=0 last_gap=0 "
                    f"retries=3 conflicts=2 full=1 elapsed={elapsed} last_reply=2980\n")
        log += f"andante_done release={first} finish={finish} l2_accesses=26112 dram_reads=204\n"
        log += ("andante_progress cycle=50000 issued=26112 returned=26112 "
                "outstanding=0 groups=768 retired=2\n")
        score = dict(first_issue=first, retired=49999, total_cycles=50000, ctas=2)
        memory = dict(l2_accesses=27000, dram_reads=300)
        result, sites = scan(log, "smoke", score, memory)
        self.assertEqual(len(sites), 128)
        self.assertEqual(result["drain"], 576)
        self.assertEqual(result["outstanding"], 0)
        for old, new in (("returned=204", "returned=203"), ("peak=120", "peak=137"),
                         ("sm=1 ", "sm=0 "), ("retries=3", "retries=4"),
                         ("dram_reads=204", "dram_reads=203"), ("last_reply=2980", "last_reply=2981"),
                         ("l2_accesses=26112", "l2_accesses=26113"), ("release=10", "release=9"),
                         ("issued=26112 returned=26112", "issued=0 returned=0"), ("groups=768", "groups=0"),
                         ("retired=2", "retired=0")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                scan(log.replace(old, new, 1), "smoke", score, memory)

    def test_longer_scan_and_delayed_start(self):
        solo = dict(active_cycles=100)
        joint = dict(first_issue=5, retired=115, active_cycles=110,
                     scan=dict(release=15, finish=135, cycles=120, stalled_sites=0))
        pair = overlap(solo, joint, dict(scan=dict(cycles=100)))
        self.assertEqual(pair["makespan"], 130)
        self.assertEqual(pair["overlap"], 100)
        self.assertEqual(pair["serial_over_joint"], 200 / 130)
        self.assertEqual(pair["attention_ratio"], 1.1)
        self.assertEqual(pair["scan_ratio"], 1.2)
        self.assertTrue(pair["investigate"])
        self.assertNotIn("scan_ratio", overlap(solo, joint))


if __name__ == "__main__":
    unittest.main()

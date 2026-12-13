"""Regression tests for the replay evidence gates. No simulator required."""

import unittest

from analyze import overlap, scan, traffic


class Evidence(unittest.TestCase):
    def test_traffic(self):
        cache = "".join(f"L2_total_cache_{key} = {n}\n" for key, n in
                        zip(("accesses", "misses", "pending_hits", "reservation_fails"),
                            (200, 96, 5, 7)))
        cache += ("icnt_total_pkts_mem_to_simt=200\nicnt_total_pkts_simt_to_mem=200\n"
                  "gpu_stall_dramfull = 3\n")
        one = "n_cmd=50 n_req=10 n_rd=4 n_rd_L2_A=1 n_write=2 n_wr_bk=3 bw_util=0.5\n"
        log = cache + 16 * one + "total dram reads = 0\n"
        self.assertEqual(traffic(log), dict(l2_accesses=200, l2_misses=96, l2_pending_hits=5,
                                            l2_reservation_fails=7, partition_backpressure=3,
                                            dram_reads=80, dram_writes=80))
        for invalid in (log + one, log.replace("n_req=10", "n_req=11"),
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
        score = dict(first_issue=first, total_cycles=finish)
        memory = dict(l2_accesses=27000, dram_reads=300)
        result = scan(log, "smoke", score, memory)
        self.assertEqual(result["drain"], 576)
        self.assertEqual(result["outstanding"], 0)
        for old, new in (("returned=204", "returned=203"), ("peak=120", "peak=137"),
                         ("sm=1 ", "sm=0 "), ("retries=3", "retries=4"),
                         ("dram_reads=204", "dram_reads=203"), ("last_reply=2980", "last_reply=2981"),
                         ("l2_accesses=26112", "l2_accesses=26113"), ("release=10", "release=9")):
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

"""Independent service, clock and conservation checks for finite V7 grids."""

import json
import math
import random
import subprocess
import unittest

from sm120.model.frontend.prefill import CONTINUOUS_PROFILES
from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Board, Delivery, Grid, simulate


class TestGrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ensure_engine_binary()

    def schedule(self, tiles=((10, 3, 100, 100),), *, sms=1, batch=1, overlap=True,
                 priority=0, main=10, l2=10, dram=10, read=1, gather=1,
                 ids=4, ack=1, join=2, prep=0, parts=1, warm=0):
        n = len(tiles)
        header = (7, sms, batch, n, 4, parts, int(overlap), warm, 1, main, l2, dram,
                  read, gather, n, prep, 0, sms, join, ids, ack, priority)
        text = "\n".join(" ".join(map(str, row)) for row in (header, *tiles)) + "\n"
        run = subprocess.run([self.engine, "prefill"], input=text, text=True,
                             check=True, capture_output=True, timeout=5)
        r = json.loads(run.stdout)
        self.check_totals(r, tiles, batch, sms, overlap, ids, join, main, l2, dram, read, gather)
        return r

    def close(self, actual, expected):
        self.assertTrue(math.isclose(actual, expected, rel_tol=2e-9, abs_tol=1e-7),
                        f"observed {actual}, expected {expected}")

    def check_totals(self, r, tiles, batch, sms, overlap, ids, join, main, l2, dram, read, gather):
        # This ledger starts with the original tile payloads. No simulated
        # durations or arbitration fractions enter the expected byte counts.
        scan_bytes = batch * sum(t[2] for t in tiles)
        main_bytes = batch * sum(t[3] for t in tiles)
        stores = batch * len(tiles) * ids
        self.close(r["scan_l2"], scan_bytes)
        self.close(r["main_l2"], main_bytes)
        self.close(r["scan_dram"], scan_bytes * read)
        self.close(r["main_dram"], main_bytes * gather)
        self.close(r["stores"], stores)
        self.assertEqual((r["completed_rows"], r["admissions"], r["joins"], r["reused"]),
                         (4 * batch * len(tiles), batch * len(tiles), batch, 0))
        self.assertLessEqual(r["peak_scans"], sms)
        self.assertLessEqual(r["peak_slots"], batch * len(tiles))
        self.assertEqual(r["prep_pressure"], 0)
        for port, cap in (("l2", l2), ("dram", dram)):
            total = r["main_" + port] + r["scan_" + port] + stores
            peak, busy = r["peak_" + port], r[port + "_busy"]
            self.assertGreater(peak, 0)
            self.assertLessEqual(peak, 1 + 1e-10)
            self.assertGreaterEqual(busy, 0)
            self.assertLessEqual(cap * busy, total * (1 + 1e-9))
            self.assertLessEqual(total, cap * r["cycles"] * peak * (1 + 1e-9))
        self.close(r["scan_pressure"], r["scan_alone"] + r["scan_joint"])
        self.close(r["consumer_pressure"], r["main_alone"] + r["main_joint"])
        times = r["timeline"]
        self.assertEqual(len(times), batch)
        self.assertEqual(times[0]["scan"], 0)
        self.assertEqual(max(t["complete"] for t in times), r["cycles"])
        self.assertEqual(min(t["joined"] for t in times), r["first_ready"])
        self.assertEqual(max(t["joined"] for t in times), r["last_ready"])
        self.assertEqual(r["first_consume"], r["first_ready"])
        previous = 0
        for t in sorted(times, key=lambda t: t["consume"]):
            self.assertGreater(t["visible"], t["scan"])
            self.close(t["joined"], t["visible"] + join)
            self.close(t["consume"], max(previous, t["joined"]))
            previous = t["complete"]
        self.close(sum(t["complete"] - t["consume"] for t in times),
                   batch * main + r["consumer_pressure"])
        if not overlap:
            self.assertEqual(r["concurrent_cycles"], 0)
            self.close(r["main_joint"], 0)
            self.close(r["scan_joint"], 0)
            for a, b in zip(times, times[1:]):
                self.close(a["complete"], b["scan"])

    def test_publication_and_writer_reservation(self):
        # The first tile computes until t=1, drains to 4, writes from 4
        # through 6 and waits for its ACK until 8. The second tile can read
        # 8 B/cycle during the two write cycles and 10 everywhere else.
        r = self.schedule(((1, 7, 0, 0), (10, 4, 100, 0)), sms=2, ack=2, join=3)
        self.close(r["scan_cycles"], 1 + 10.4)
        self.close(r["scan_alone"], .4)
        self.close(r["timeline"][0]["visible"], 14.4)
        self.close(r["first_consume"], 17.4)
        self.close(r["cycles"], 27.4)
        self.close(r["dram_busy"], 10.4)
        self.assertEqual(r["scan_joint"], 0)

    def test_solo_and_fractional_export_start(self):
        # Saturate L2 on a single scan and DRAM on a single Main.
        # The store starts at exactly 1.1 even though (1.1 + 3) - 3 < 1.1.
        r = self.schedule(((1, 3, 11, 160),), dram=8, read=0)
        self.close(r["scan_pressure"], .1)
        self.close(r["main_alone"], 10)
        self.close(r["main_joint"], 0)
        self.close(r["l2_busy"], 1.1)
        self.close(r["dram_busy"], 20)
        self.close(r["cycles"], 1.1 + 3 + 2 + 20)
        # Removing the last two nonzero rates leaves a live, zero-byte
        # client. Floating subtraction may leave a tiny negative residual.
        r = self.schedule(((1, 3, 1, 1), (3, 3, 1, 1), (4, 3, 0, 1)), sms=3)
        self.assertEqual(r["cycles"], 19)

    def test_strict_and_fair_grants(self):
        # Grid zero starts at 15 after scan one has done two cycles.
        # Equal sharing spends 16 cycles finishing the remaining eight
        # scan cycles. Strict priorities must also resume a fully stalled
        # client. The next writer takes 2/10 of each link for two cycles.
        for priority, joint, visible, first, final, scan_loss, main_loss in (
                (0, 16, 34, 33.4, 46, 8, 8.4),
                (1, 8, 26, 33.4, 43.4, 0, 8.4),
                (2, 10, 36, 25, 48, 10, 0)):
            with self.subTest(priority=priority):
                r = self.schedule(batch=2, priority=priority)
                a, b = r["timeline"]
                self.assertEqual((a["visible"], b["scan"], a["consume"]), (13, 13, 15))
                self.close(a["complete"], first)
                self.close(b["visible"], visible)
                self.close(r["concurrent_cycles"], joint)
                self.close(r["scan_joint"], scan_loss)
                self.close(r["main_joint"], main_loss)
                self.close(r["cycles"], final)
                serial = self.schedule(batch=2, priority=priority, overlap=False)
                self.assertEqual(serial["cycles"], 50)

    def test_different_dominant_ports_and_unused_share(self):
        # Scan needs (20,0) and Main (10,10) bytes per cycle. Equal
        # dominant shares bind L2 at 2/3 each, leaving DRAM below capacity.
        # After 12 shared cycles, only Main and the writer occupy DRAM.
        r = self.schedule(((10, 3, 200, 100),), l2=20, read=0, batch=2)
        self.close(r["concurrent_cycles"], 12)
        self.close(r["l2_busy"], 24)
        self.close(r["dram_busy"], 12.4)
        self.close(r["cycles"], 42)
        # Main takes only 1/4 of L2. Grant its remaining share to scan.
        r = self.schedule(((10, 3, 100, 25),), batch=2)
        self.close(r["main_joint"], 0)
        self.close(r["scan_joint"], 2.5)
        self.close(r["cycles"], 40.5)

    def test_joint_loss_is_extra_wall_time_for_the_same_work(self):
        # Each client alone advances at 1/2 rate. At 25, scan one has
        # nine work units left. The next 36 cycles make nine units of
        # progress per client. Each needed 18 solo, so contention adds 18.
        # Main then needs 2.4 instead of 2 to finish across an ID burst.
        r = self.schedule(((10, 3, 200, 200),), batch=2)
        self.close(r["concurrent_cycles"], 36)
        self.close(r["scan_alone"], 20)
        self.close(r["main_alone"], 20)
        self.close(r["scan_joint"], 18)
        self.close(r["main_joint"], 18.4)
        self.close(r["cycles"], 86)

    def test_join_and_final_reader_on_the_same_edge(self):
        r = self.schedule(((1, 3, 0, 0),), batch=3, main=4, join=1)
        t = r["timeline"]
        self.assertEqual([x["scan"] for x in t], [0, 4, 8])
        self.assertEqual([x["joined"] for x in t], [5, 9, 13])
        self.assertEqual([x["consume"] for x in t], [5, 9, 13])
        self.assertEqual([x["complete"] for x in t], [9, 13, 17])

    def test_writer_alone_can_delay_main(self):
        # The second body ends exactly as the first grid starts. A writer
        # still reserves two bytes per clock during the next two cycles.
        r = self.schedule(((2, 3, 0, 100),), batch=2)
        self.assertEqual(r["concurrent_cycles"], 0)
        self.assertEqual(r["timeline"][0]["consume"], 7)
        self.close(r["main_joint"], .4)
        self.close(r["cycles"], 27.4)

    def test_measured_main_uses_one_grid(self):
        # Arbitrary measured duration at 2730 MHz, with physical Main
        # traffic well below both ports. Head partitions must not create
        # extra waves, new CTAs or another copy of the ID payload.
        board = Board(170, 2730, 1, 1, 136, 100, 852, 6000, 1600)
        us = 819.375
        for name, p in CONTINUOUS_PROFILES.items():
            with self.subTest(name=name):
                n = 1024 // p.rows
                ids = 4 * p.rows * p.k
                pub = ids // 2 + board.dram_cycles + 17
                grid = Grid(ids, board.dram_cycles)
                records = [(10000, pub, 65536, 1048576)] * n
                args = (self.engine, board, p, records, us)
                opts = dict(batch=1, warm=0, epochs=1, batch_barrier=True, grid=grid,
                            delivery=Delivery(.5, .25, 853))
                r = simulate(*args, overlap=False, **opts)
                self.assertEqual(r, simulate(*args, overlap=True, **opts))
                self.close(r["cycles"], 10000 + pub + 853 + us * board.mhz)
                self.close(r["stores"], 1024 * p.k * 4)
                self.close(r["scan_l2"], n * 65536)
                self.close(r["scan_dram"], n * 32768)
                self.close(r["main_l2"], n * 1048576)
                self.close(r["main_dram"], n * 262144)
                self.close(r["consumer_pressure"], 0)
                self.close(r["rows_per_s"], 1024 * 1e6 / (r["cycles"] / board.mhz))

    def test_long_saturated_fractional_timeline(self):
        # Place Main exactly at both physical limits. Vary scan deadlines
        # so writer starts and retirements do not usually fall on integers.
        board = Board(170, 2730, 1, 1, 136, 100, 852, 6000, 1600)
        p = CONTINUOUS_PROFILES["ernie"]
        us, batch, n = 1473.6543, 16, 1024 // p.rows
        ids = p.k * p.rows * 4
        l2, dram = board.l2_gbps * 1000 * us, board.dram_gbps * 1000 * us
        records = [(1e6 + 13.123*i, ids//2 + 852 + i%20, 30000000 + i*1024, l2 / n)
                   for i in range(n)]
        for priority in range(3):
            r = simulate(self.engine, board, p, records, us, batch=batch, overlap=True,
                         warm=0, epochs=1, batch_barrier=True, grid=Grid(ids, 852, priority),
                         delivery=Delivery(.471, dram / l2, 853))
            self.close(r["stores"], ids * n * batch)
            self.close(r["scan_l2"], batch * sum(t[2] for t in records))
            self.close(r["scan_dram"], .471 * r["scan_l2"])
            self.close(r["main_l2"], l2 * batch)
            self.close(r["main_dram"], dram * batch)
            self.close(r["main_alone"], 0)
            self.close(sum(t["complete"] - t["consume"] for t in r["timeline"]),
                       batch * us * board.mhz + r["main_joint"])

    def test_finite_conservation_and_progress(self):
        rng = random.Random(261221)
        for i in range(18):
            sms, n, batch = rng.randint(1, 9), rng.randint(1, 8), rng.randint(2, 16)
            ids, ack = rng.choice((4, 8, 20)), rng.randint(1, 9)
            tiles = [(rng.randint(1, 57), ack + ids // 2 + rng.randrange(8),
                      rng.choice((0, rng.randrange(600))), rng.randrange(500)) for _ in range(n)]
            args = dict(tiles=tiles, sms=sms, batch=batch, ids=ids, ack=ack,
                        l2=2*sms + 7.3, dram=2*sms + .01, priority=i % 3,
                        parts=rng.randint(1, 8), read=rng.random(), gather=rng.random(),
                        main=rng.uniform(1, 31), join=rng.randint(1, 9))
            with self.subTest(i=i):
                self.schedule(**args)
                r = self.schedule(**args, overlap=False)
                solo = self.schedule(**dict(args, batch=1))
                self.close(r["cycles"], batch * solo["cycles"])

    def test_invalid_grid_contract(self):
        for args in (dict(warm=1), dict(ids=6), dict(ack=2), dict(priority=3),
                     dict(prep=1), dict(l2=2), dict(dram=2)):
            with self.subTest(**args), self.assertRaises(subprocess.CalledProcessError):
                self.schedule(**args)
        p = CONTINUOUS_PROFILES["glm"]
        board = Board(170, 2730, 1, 1, 136, 100, 852, 6000, 1600)
        size = p.rows * p.k * 4
        for changes in (dict(grid=Grid(size + 4, 852)), dict(grid=Grid(size, 851)),
                        dict(warm=1), dict(epochs=2), dict(batch_barrier=False),
                        dict(consumer_scale=2), dict(delivery=Delivery(1, 1, 1, 2))):
            opts = dict(batch=1, warm=0, epochs=1, overlap=False, delivery=Delivery(1, 1, 1),
                        batch_barrier=True, grid=Grid(size, 852))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                simulate(self.engine, board, p, [(10, 10000, 1, 1)]*128, 5, **{**opts, **changes})


if __name__ == "__main__":
    unittest.main()

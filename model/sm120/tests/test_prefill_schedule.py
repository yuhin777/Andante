"""Black-box checks of the SM120 prefill scheduler's text protocol and timing."""

from collections import deque
import json
import subprocess
import unittest

from model.sm120.predict import ensure_engine_binary


def ticks(sms, batch, tiles, rows, parts, overlap, consumer, body, publication):
    """Cold identical tiles, unlimited bandwidth. Advance each CTA by integer edges."""
    pending = batch * tiles
    resident = [0] * sms
    scans, queue, workers = {}, deque(), []
    completed = peak = blocked = concurrent = 0
    publications, launches = [], []
    for t in range(1 + pending * (body + publication + rows * parts * consumer)):
        for due, owner, end_row, end_tile in workers:
            if due == t:
                completed += end_row
                resident[owner] -= end_tile
        workers = [job for job in workers if job[0] > t]
        if completed == batch * tiles * rows:
            return dict(cycles=t, completed_rows=completed, peak_slots=peak,
                        first_ready=publications[0], last_ready=publications[-1],
                        first_consume=launches[0], admissions=batch * tiles,
                        concurrent_cycles=concurrent, slot_blocked_sm_cycles=blocked,
                        pressure_cycles=0)
        for sm in sorted(scans):
            if t - scans[sm] == body + publication:
                del scans[sm]
                publications.append(t)
                for row in range(rows):
                    for part in range(parts):
                        last = part == parts - 1
                        queue.append((sm, last, last and row == rows - 1))
        if overlap or not any(resident):
            for sm in range(sms):
                if pending and sm not in scans and resident[sm] < 2:
                    pending -= 1
                    resident[sm] += 1
                    scans[sm] = t
        if overlap or not scans:
            while queue and len(workers) < sms:
                launches.append(t)
                workers.append((t + consumer, *queue.popleft()))
        peak = max(peak, sum(resident))
        if pending and overlap:
            blocked += sum(n == 2 and sm not in scans for sm, n in enumerate(resident))
        if workers and any(t - start < body for start in scans.values()):
            concurrent += 1
    raise AssertionError("serial upper bound exceeded")


class TestPrefillSchedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = ensure_engine_binary()

    def invoke(self, text):
        return subprocess.run([self.binary, "prefill"], input=text, text=True,
                              capture_output=True, timeout=5)

    def check(self, header, tiles, **expected):
        result = self.invoke(f"1 {header}\n" + "\n".join(tiles))
        self.assertEqual(result.returncode, 0, result.stderr)
        actual = json.loads(result.stdout)
        for key, value in expected.items():
            self.assertAlmostEqual(actual[key], value, places=9, msg=key)

    def test_integer_clock(self):
        # SMs, batch, tiles, rows, CTAs per row, CTA duration, scan, publication.
        for case in [(1, 1, 1, 4, 1, 1, 1, 1), (3, 2, 7, 8, 2, 3, 2, 2),
                     (5, 1, 8, 4, 3, 1, 9, 1), (2, 3, 3, 8, 1, 1, 2, 7),
                     (8, 2, 1, 4, 1, 3, 3, 3), (3, 1, 9, 4, 8, 2, 7, 5)]:
            sms, batch, n, rows, parts, duration, body, pub = case
            for overlap in (0, 1):
                with self.subTest(case=case, overlap=overlap):
                    expected = ticks(sms, batch, n, rows, parts, overlap, duration, body, pub)
                    self.check(f"{sms} {batch} {n} {rows} {parts} {overlap} 0 1 {duration} 1000 1000 1",
                               [f"{body} {pub} 1 1"] * n, **expected)

    def test_two_slot_first_reuse(self):
        tiles = ["2 1 1 1"] * 3
        # P2 takes 3*(2+1+8). P3 consumes continuously on [3,27).
        # Both slots are occupied on [6,11), until the last CTA frees slot 0.
        self.check("1 1 3 4 1 0 0 1 2 1000 1000 1", tiles, cycles=33,
                   last_ready=25, reused=2, peak_slots=1, concurrent_cycles=0)
        self.check("1 1 3 4 1 1 0 1 2 1000 1000 1", tiles, cycles=27,
                   last_ready=14, reused=1, peak_slots=2, concurrent_cycles=4,
                   slot_blocked_sm_cycles=5)

    def test_competing_demand(self):
        # Scan and gather each need 4 bytes/cycle for 4 common service cycles.
        # The tighter envelope wins. A solo consumer never pays twice.
        tiles = ["4 1 16 32"] * 2
        self.check("1 1 2 4 1 1 0 1 2 4 4 1", tiles, cycles=25,
                   pressure_cycles=4, concurrent_cycles=8)
        self.check("1 1 2 4 1 1 0 1 2 1000 4 .5", tiles, cycles=23,
                   pressure_cycles=2, concurrent_cycles=6)
        # A stress case with 320 B of gathers needs at least 160 cycles.
        self.check("1 1 1 4 1 0 0 1 2 2 4 0", ["4 1 16 320"],
                   cycles=169, pressure_cycles=156, concurrent_cycles=0)
        # The first body ends at wall edge 6. Its publication takes 3 wall
        # cycles even while the longer scan runs at half service speed.
        self.check("2 1 2 4 1 1 0 1 1 2 1000 0", ["2 3 4 0", "8 1 32 0"],
                   first_ready=9, last_ready=19, cycles=21, pressure_cycles=10)

    def test_coincident_fractional_publication(self):
        # Slot 0 is due at 5/3 + 1 + 6 and slot 2 at 5/3 + 7. Both publish
        # at 26/3. Rounding one edge early gives the high-demand consumer
        # priority, incorrectly stretching the third scan from 2 to 4 cycles.
        self.check("2 1 3 4 1 1 0 1 2 3 1000 0", ["2 6 0 0", "1 7 5 12", "2 1 6 0"],
                   first_ready=26 / 3, cycles=62 / 3, pressure_cycles=2 / 3,
                   concurrent_cycles=2)

    def test_replenish_only_after_all_parts(self):
        # One request with eight CTAs takes ten cycles including publication.
        self.check("1 1 1 4 2 1 1 3 1 1000 1000 1", ["1 1 1 1"],
                   start_cycle=10, end_cycle=40, completed_rows=12, admissions=4)
        # Two requests keep attention busy. Stop before draining the next tile.
        self.check("1 2 1 4 1 1 1 2 1 1000 1000 1", ["1 1 1 1"],
                   start_cycle=10, end_cycle=26, completed_rows=16, admissions=7,
                   reused=5, concurrent_cycles=4)

    def test_invalid_input(self):
        valid = "1 1 1 1 4 1 0 0 1 2 4 4 1 2 1 0 0".split()
        for i, value in [(0, "3"), (1, "0"), (2, "65"), (3, "2"), (4, "3"),
                         (5, "0"), (6, "2"), (7, "-1"), (8, "2"), (9, "nan"),
                         (10, "0"), (11, "inf"), (12, "1.1"), (13, "0"),
                         (14, "0"), (15, "-1"), (16, ""), (17, "trailing")]:
            with self.subTest(i=i, value=value):
                p = self.invoke(" ".join(valid[:i] + [value] + valid[i + 1:]))
                self.assertNotEqual(p.returncode, 0)
                self.assertFalse(p.stdout)

    def test_v2_external_offers_and_minimum_grid(self):
        def run(spill, pack, batch=1):
            header = f"2 2 {batch} 4 4 1 1 0 1 2 64 4 0 {spill} {pack}\n"
            return self.invoke(header + "2 1 0 64\n4 1 0 64\n2 1 0 64\n4 1 0 64\n")
        hot = json.loads(run(0, 1).stdout)
        packed = json.loads(run(0, 2).stdout)
        cold = json.loads(run(1, 1).stdout)
        self.assertEqual(hot["first_consume"], 3)
        self.assertEqual(packed["first_consume"], 5)
        self.assertGreaterEqual(cold["cycles"], 3 + 4 * 64 / 4)
        self.assertEqual(hot["pressure_cycles"], 0)
        self.assertEqual(json.loads(run(.25, 2, 3).stdout)["completed_rows"], 48)
        for spill, pack in [(1.1, 1), (0, 0), (1, 3), (-.01, 2)]:
            self.assertNotEqual(run(spill, pack).returncode, 0)
        # A hot external fraction cannot remove pressure on the internal fabric.
        bottleneck = self.invoke("2 1 1 1 4 1 1 0 1 2 2 1 0 0 1\n4 1 0 320\n")
        self.assertEqual(json.loads(bottleneck.stdout)["cycles"], 165)

    def test_p2_preserves_consumer_group_at_tail(self):
        # Three producers cannot form two groups of two. Two complete
        # cohorts cost 2 * (2 + 1 + ceil(8/3)); there is no one-tile tail.
        result = self.invoke("2 3 1 4 4 1 0 0 1 1 10 10 0 0 2\n" + "2 1 0 0\n"*4)
        row = json.loads(result.stdout)
        self.assertEqual((row["cycles"], row["peak_slots"], row["completed_rows"]), (12, 2, 16))

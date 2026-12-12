"""Independent edge and ownership checks for the isolated prefill DMA."""

import unittest

from ..frontend.dma import CompletionSlot, _Receipt, dma_reference
from ..frontend.prefill import PROFILES


KIMI = PROFILES["kimi"]


class TestDma(unittest.TestCase):
    def test_cold_start_and_credits(self):
        empty = dma_reference(KIMI, 0, latency=2, credits=1, mapped=True)
        self.assertEqual((empty.cycles, empty.accepted, empty.map_sectors), (0, 0, 0))
        for credits, interval, spacing in ((34, 1, 1), (34, 5, 5), (1, 1, 11)):
            result = dma_reference(KIMI, 1, latency=10, credits=credits, issue_interval=interval)
            # Final request, return, FIFO write, sample, staging lead.
            self.assertEqual(result.first_start, 33 * spacing + 10 + 1 + 1 + 32)
            self.assertEqual(result.cycles, result.first_start + 128)
            self.assertEqual((result.bubbles, result.accepted, result.max_fifo), (0, 34, 1))
        poor = dma_reference(KIMI, 4, latency=60, credits=1)
        self.assertEqual(poor.peak_outstanding, 1)
        self.assertGreater(poor.bubbles, 0)
        self.assertGreater(poor.cycles, 136 * 60)

    def test_contiguous_prefixes_end_at_recorded_frame_boundaries(self):
        for profile in PROFILES.values():
            starts = []
            groups = profile.slots + 2
            options = dict(latency=112, credits=23)
            run = dma_reference(profile, groups, starts=starts, **options)
            self.assertEqual(len(starts), groups)
            self.assertEqual(starts[0], run.first_start)
            if profile == KIMI:
                self.assertGreater(run.bubbles, 0)
            for g, start in enumerate(starts, 1):
                prefix = dma_reference(profile, g, **options)
                self.assertEqual(prefix.cycles, start + profile.heads * profile.rows)

    def test_reservations_fifo_and_tags(self):
        for profile in PROFILES.values():
            with self.subTest(name=profile.name):
                events = []
                result = dma_reference(profile, 40, latency=120, credits=32, trace=events)
                self.assertEqual((result.accepted, result.map_sectors), (40 * 34, 0))
                self.assertEqual(result.max_fifo, 4)
                self.assertGreater(result.backpressure, 0)
                self.assertEqual(result.peak_outstanding, 32)
                frame = profile.heads * profile.rows
                self.assertEqual(result.cycles, result.first_start + (40 + result.bubbles) * frame)
                # Build the port schedule directly from dot issue edges.
                starts = [e + 32 for e, op, _, _ in events if op == "admit"]
                reserved = set()
                for b in starts:
                    for t in range(b, b + frame, 16):
                        reserved.add(t - 3)
                        reserved.update(t + 2 * j - 2 for j in range(8))
                    reserved.update(b - 32 + j for j in (1, 3, 5, 7, 9, 11, 15, 17, 19))
                self.assertEqual(len(reserved), 40 * (9 + 9 * frame // 16))
                issued, returned = {}, []
                writes = 0
                for edge, op, group, sector in events:
                    tag = (group, sector)
                    if op == "issue":
                        self.assertEqual(tag, divmod(len(issued), 34))
                        if group >= profile.slots:
                            self.assertGreaterEqual(edge, starts[group - profile.slots] - 11)
                        issued[tag] = edge
                    elif op == "return":
                        self.assertGreaterEqual(edge, issued[tag] + 120)
                        self.assertLess(len(returned), 4)
                        returned.append((tag, edge))
                    elif op == "write":
                        expected, handoff = returned.pop(0)
                        self.assertEqual(expected, tag)
                        self.assertLess(handoff, edge)
                        self.assertNotIn(edge, reserved)
                        self.assertLessEqual(edge, starts[group] - 33)
                        writes += 1
                self.assertEqual(writes, result.accepted)
                self.assertFalse(returned)

    def test_late_sector_and_same_edge_write(self):
        # First sample at 37. Subsequent samples are at 165, 293 and 421.
        for delay, written, bubbles in ((94, 164, 0), (95, 166, 1), (222, 292, 1), (223, 293, 2)):
            events = []
            result = dma_reference(KIMI, 2, latency=2, credits=80,
                                   skew={(1, 33): delay}, trace=events)
            self.assertIn((written, "write", 1, 33), events)
            self.assertEqual(result.bubbles, bubbles)
            self.assertIn((165 + 128 * bubbles, "admit", 1, -1), events)

    def test_out_of_order_prime_and_earliest_reuse(self):
        for p in PROFILES.values():
            # Stall sector zero until all remaining ring slots have filled.
            events = []
            result = dma_reference(p, p.slots + 1, latency=2, credits=128,
                                   skew={(0, 0): 2000}, trace=events)
            self.assertEqual(result.first_start, 2036)
            self.assertIn((result.first_start - 11, "issue", p.slots, 0), events)
            self.assertEqual([g for _, op, g, _ in events if op == "admit"],
                             list(range(p.slots + 1)))
        slot = _Receipt(tag=10)
        slot.write(10, 0)
        for tag, sector in ((0, 1), (10, 0)):  # Stale slot generation, then duplicate sector.
            with self.assertRaises(ValueError):
                slot.write(tag, sector)
        self.assertEqual(slot.mask, 1)

    def test_two_map_registers_and_stable_retries(self):
        events = []
        result = dma_reference(KIMI, 33, latency=3, credits=32, mapped=True,
                               retry_edges=(0, 1, 9, 10), trace=events)
        self.assertEqual((result.accepted, result.map_sectors, result.retries), (33 * 34, 6, 4))
        offers = [(op, g, s) for _, op, g, s in events if op.endswith(("retry", "issue"))]
        for i, (op, g, s) in enumerate(offers):
            if op.endswith("retry"):
                self.assertEqual(offers[i + 1][1:], (g, s))
        times = {(op, g, s): t for t, op, g, s in events}
        self.assertLess(times["map_issue", 1, 1], times["issue", 0, 0])
        self.assertGreater(times["map_issue", 2, 0], times["issue", 15, 33])
        for group in range(33):
            for half in range(2):
                self.assertGreater(times["issue", group, 0], times["map_return", group // 16, half])

    def test_invalid_inputs(self):
        defaults = dict(groups=2, latency=1, credits=1)
        for invalid in (dict(groups=32769), dict(credits=0), dict(latency=False),
                        dict(issue_interval=0), dict(mapped=1), dict(retry_edges=[-1]),
                        dict(skew={(0, 34): 1}), dict(skew={(0, 0): -1})):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                dma_reference(KIMI, **(defaults | invalid))


class TestPublication(unittest.TestCase):
    def test_visibility_generation_and_last_reader(self):
        slot = CompletionSlot()
        self.assertEqual(slot.word, 0)
        slot.reserve(1, 0)
        self.assertIsNone(slot.try_publish(1, 1, drained=True, visible=False))
        self.assertIsNone(slot.try_publish(1, 2, drained=True, visible=True, ready=False))
        self.assertFalse(slot.can_read(1))
        self.assertEqual(slot.try_publish(1, 3, drained=True, visible=True), 5)
        self.assertTrue(slot.can_read(1))
        with self.assertRaises(ValueError):
            slot.try_publish(1, 4, drained=True, visible=True, cancel=True)
        self.assertEqual(slot.word, 5)
        self.assertEqual(slot.retire(1, writer_ack=4, last_reader=9), 10)
        with self.assertRaises(ValueError):
            slot.reserve(2, 9)
        for generation in (0, 1, 1 << 62):
            with self.assertRaises(ValueError):
                slot.reserve(generation, 10)
        slot.reserve(2, 10)
        self.assertEqual(slot.word, 5)
        self.assertFalse(slot.can_read(1))
        self.assertFalse(slot.can_read(2))
        with self.assertRaises(ValueError):
            slot.try_publish(1, 11, drained=True, visible=True)

    def test_abort_drain_and_fault_priority(self):
        for early, late, status in ((False, False, 3), (True, False, 2), (False, True, 2)):
            slot = CompletionSlot()
            slot.reserve(7, 0)
            self.assertIsNone(slot.try_publish(7, 1, drained=False, visible=False, fault=early,
                                               cancel=True))
            self.assertEqual(slot.word, 0)
            word = slot.try_publish(7, 5, drained=True, visible=False, fault=late)
            self.assertEqual(word, (7 << 2) | status)
            self.assertFalse(slot.can_read(7))
            self.assertEqual(slot.retire(7, writer_ack=10, last_reader=6), 11)

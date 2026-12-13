"""Independent checks for the experiment design and the packet audit."""

from collections import Counter
import unittest

import numpy as np

from layouts import launch, layout
from study import blocked, check_stream, decode, delivery, exposure, routers


class TestStudy(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(launch("off85", None), ({}, None))
        switches, plan = launch("D85", "uniform")
        self.assertEqual(switches, {"ANDANTE_METRICS": "1", "ANDANTE_SCAN": "scan.txt"})
        self.assertEqual(plan.splitlines()[:3], ["D85 170 1 576 320 0", "1 0", "0 0 0"])
        self.assertEqual(len(plan.splitlines()), 130)
        self.assertEqual(launch("P-phase", None)[1].splitlines()[:2],
                         ["P-phase 170 0 576 320 288", "128 0"])
        self.assertEqual(launch("DH32", "request-voq")[0]["ANDANTE_NETWORK"], "request-voq")
        for case in (("stock85", "uniform"), ("D85", None), ("P", "r4"), ("off85", "rotate")):
            with self.assertRaises(ValueError):
                launch(*case)

    def test_stream(self):
        address = np.array([0, 1, 0])
        issue = np.arange(3)
        for service, commit in (([2, 2, 1], [4, 3, 5]), ([2, 1, 2], [3, 4, 5]),
                                ([2, 2, 1], [3, 4, 4])):
            with self.assertRaises(ValueError):
                check_stream(address, np.array(service), issue, np.array(commit), 1, 0, 2)
        grant = check_stream(address, np.array([2, 2, 1]), issue, issue+3, 1, 0, 2)
        self.assertEqual(grant.tolist(), [2, 3, 4])
        push = np.arange(68)
        self.assertEqual(exposure(push, push+2, push+5, np.array([65, 100])),
                         dict(submitting=3, awaiting_grant=2, after_grant=3))

    def test_skews(self):
        for name, span in (("sync", 0), ("uniform", 1), ("spread4", 4), ("spread8", 8)):
            count, offset, rows = layout(name, 576)
            self.assertEqual((count, offset), (1, 0))
            self.assertEqual(rows, [(i * span * 576 // 128, 0, 0) for i in range(128)])
        random = layout("random", 576)
        self.assertEqual([s for s, _, _ in random[2][:4]], [399, 290, 373, 490])
        self.assertEqual([s for s, _, _ in layout("random", 320)[2][:4]], [199, 145, 186, 245])
        self.assertNotEqual(random, layout("uniform", 576))
        self.assertTrue(all(0 <= s < 576 for s, _, _ in random[2]))
        uniform = layout("uniform", 576)[2]
        shuffled = layout("permuted", 576)[2]
        self.assertEqual(sorted(shuffled), uniform)
        self.assertEqual([s for s, _, _ in shuffled[:4]], [553, 283, 508, 157])

    def test_owners_and_mapping(self):
        for name, n in (("r2", 2), ("r4", 4), ("striped4", 4), ("r8", 8), ("private", 128)):
            count, offset, rows = layout(name, 320)
            self.assertEqual((count, offset), (n, 0))
            self.assertEqual(Counter(o for _, o, _ in rows), {i: 128 // n for i in range(n)})
        for name, offset in (("base32", 32), ("base4k", 4096), ("base64k", 65536)):
            self.assertEqual(layout(name, 576)[1:], (offset, layout("uniform", 576)[2]))
        self.assertEqual(len({r for _, _, r in layout("rotate", 576)[2]}), 34)

    def test_mapping(self):
        channel, bank, sub = decode(np.array([0, 32, 128, 256, 4096, 65536], dtype=np.uint64))
        self.assertEqual(channel.tolist(), [0, 0, 0, 0, 2, 4])
        self.assertEqual(bank.tolist(), [0, 0, 1, 0, 0, 2])
        self.assertEqual(sub.tolist(), [0, 0, 1, 1, 18, 37])

    def test_delivery(self):
        # Five groups. The first slot can be reused at 34 + 100 + 320.
        issue = np.r_[np.arange(136), 454 + np.arange(34)]
        commit = issue + 100
        commit[0], commit[1] = commit[1], commit[0]
        stats = dict(initial=134, recurring=0, gaps=0, last_gap=0, retries=0,
                     elapsed=1734, last_reply=588, peak=100)
        ends = delivery(issue, commit, 0, 320, stats)
        self.assertEqual(ends.tolist(), [454, 774, 1094, 1414, 1734])
        for field in stats:
            with self.assertRaises(ValueError):
                delivery(issue, commit, 0, 320, dict(stats, **{field: stats[field]+1}))
        issue[136] -= 1
        with self.assertRaises(ValueError):
            delivery(issue, commit, 0, 320, stats)

    def test_blocked(self):
        # Input 0 wants output 1 twice, then output 0. It loses output 1
        # on tick 0. Output 0 is idle on tick 2, before the final head
        # becomes eligible on tick 3. Rows arrive in arbitrary reply order.
        rows = np.array([[0, 0, 2, 1, 1], [0, 1, 0, 1, 0],
                         [1, 1, 0, 0, 0], [0, 1, 1, 1, 1]], dtype=np.uint32)
        self.assertEqual(blocked(*rows.T, []).tolist(), [1, 0, 0, 0])
        self.assertFalse(blocked(*rows.T, [0]).any())
        with self.assertRaises(ValueError):
            blocked(*rows[[0, 1, 3]].T, [])  # Missing competing grant.
        with self.assertRaises(ValueError):
            blocked(*np.array([[0, 0, 0, 3, 3]], dtype=np.uint32).T, [])  # No predecessor.

    def test_network(self):
        log = "".join(f"andante_router net={net} voq=0 multi=1 relative={r} "
                      "grants=10 wait=9 longest=5 conflicts=2 ticks=100\n"
                      for net, r in (("Req", 0), ("Reply", 1)))
        self.assertEqual(routers(log, "reply-rr", 10)["Reply"]["wait_mean"], 0.9)
        for name in ("request-voq", "single", "uniform"):
            with self.assertRaises(ValueError):
                routers(log, name, 10)


if __name__ == "__main__":
    unittest.main()

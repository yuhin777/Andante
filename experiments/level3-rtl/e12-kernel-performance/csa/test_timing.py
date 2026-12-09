"""Formula and provenance checks. Use the matrix to test actual RTL."""
import unittest
from copy import deepcopy

import timing


def anchor(mode="idx", serial=False):
    # Both harts have the same durations. Hart 1 begins three edges later.
    harts = []
    for h in range(2):
        a, b = (dict(live=j, publish_control=control, topk=80, score_select=60,
                     scan_events={"dot": {"first": 10, "last": 521}},
                     attention_done=900, publication=880)
                for j, control in ((8191, 25), (8191+h, 5)))
        b["gap"] = 200
        harts.append(dict(first_dot=100+h*3, fill=120, drain=150, rows=[a, b]))
    return dict(name="anchor", meta=dict(cores=2, history=32768, rows=4, mode=mode, serial=serial,
                workers=4, index_only=False, ties=False, staged=False, rescan=False, enable_idx=False,
                hashes={"input.bin": "same"}, fixture="oracle", sources={}, executable=mode),
                first=100, harts=harts, sparse=473, launch=600, consumer_sha256="same")


class TimingTests(unittest.TestCase):
    def test_terminal_gap(self):
        for mode, serial in (("native", False), ("idx", True), ("idx", False)):
            x = anchor(mode, serial)
            self.assertEqual(timing.project(x, 4), x["sparse"])
            # Extra waves of X must pay for new submissions. The terminal
            # measured gap has no following submit instruction.
            delta = 20 if mode == "idx" and not serial else 0
            self.assertEqual(timing.project(x, 8), x["sparse"] + 2*(200+delta))

    def test_hidden_scan(self):
        x = anchor()
        # The earlier causal rows have fewer 16-Key groups. With the second
        # scan entirely hidden, only the isolated first fill can shrink.
        self.assertEqual(timing.project(x), x["sparse"] + 62*220 - 2)
        for h in x["harts"]:
            h["rows"][1]["publication"] = 950
        self.assertLess(timing.project(x), x["sparse"] + 62*220 - 2)

    def test_pairing(self):
        b, s, x = anchor("native"), anchor(serial=True), anchor()
        self.assertEqual(len(timing.compare([b, s, x])), 3)
        for field in ("hashes", "sources", "fixture", "executable"):
            wrong = deepcopy(s)
            wrong["meta"][field] = ({"input.bin": "different"}
                                    if field in ("hashes", "sources") else "different")
            with self.assertRaises(ValueError):
                timing.compare([b, wrong, x])
        x["consumer_sha256"] = "different"
        with self.assertRaises(ValueError):
            timing.compare([b, x])


if __name__ == "__main__":
    unittest.main()

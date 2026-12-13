"""CPU checks for the short diagnostic. No device execution."""

import json
import random
import struct
import tempfile
import unittest
from pathlib import Path

import joins
import kernels as k


class ShortTests(unittest.TestCase):
    def test_shapes(self):
        for profile, ki, heads in k.CASES.values():
            spec = k.plan(profile, ki, heads)
            self.assertEqual((spec["index_heads"], spec["k"]), k.ref.PROFILES[profile])
            self.assertEqual(len(spec["attention_heads"]), heads)
            self.assertEqual(len(spec["score_clocks_per_core"]), 2)
            self.assertGreater(min(spec["bounds"]), spec["k"])
            self.assertEqual(spec["images"]["A"]["end"], spec["images"]["B"]["base"])
            for image in spec["images"].values():
                for field in ("base", "q", "keys", "ids", "end"):
                    self.assertEqual(image[field] % 128, 0)
                self.assertLessEqual(image["end"], 2*k.ref.DDR)
        s = k.plan("csa", 24, 8)
        self.assertEqual(s["min_scan_ddr_bytes"], 16 * 1024**2)
        large = k.plan("kimi", 512, 8)
        self.assertEqual(large["min_scan_ddr_bytes"], large["images"]["B"]["end"] - k.ref.DDR)
        self.assertEqual(s["bounds"], [6143, 6143, 6143, 6144])
        self.assertEqual(s["score_clocks_per_core"], [833280, 833280])
        for ki, heads in ((48, 16), (192, 64)):
            self.assertEqual(k.plan("csa", ki, heads)["pool_blocks"], 48*heads)
        self.assertEqual(k.plan("ernie", 20, 8)["bounds"][-1], 20352)
        self.assertEqual(k.plan("kimi", 32, 8, 88)["attention_heads"], list(range(88, 96)))
        for ki, heads, first in ((2, 8, 0), (513, 8, 0), (24, 4, 0), (24, 8, 1), (24, 8, 64)):
            with self.assertRaises(ValueError):
                k.plan("csa", ki, heads, first)

    def test_launch_dependencies(self):
        runs = k.launches()
        for name, steps in runs.items():
            ready, done = set(), []
            for step in steps:
                scan = step["scan"]
                self.assertEqual(step["scan_rows"], 4 if scan else 0)
                if step["consume"]:
                    self.assertIn(step["consume"], ready)
                    done.append(step["consume"])
                if step["native"]:
                    self.assertIsNone(scan)
                    done.append(step["native"])
                if scan:
                    self.assertNotIn(scan, ready)
                    ready.add(scan)
            self.assertEqual(done, ["A", "B"])
            self.assertEqual(ready, set() if name == "native" else {"A", "B"})
        self.assertEqual([s["scan_rows"] for s in runs["mixed"]], [4, 4, 0])
        self.assertEqual([s["consume"] for s in runs["mixed"]], [None, "A", "B"])
        self.assertEqual(len(runs["serial"]), 4)

    def test_request_streams(self):
        for count in (1, 2, 4, 8):
            spec = k.plan("kimi", 512, 8, requests=count)
            images = list(spec["images"].values())
            self.assertEqual(len(set(v["seed"] for v in images)), count)
            self.assertEqual(images[-1]["end"] - k.ref.DDR, spec["min_scan_ddr_bytes"])
            for left, right in zip(images, images[1:]):
                self.assertEqual(left["end"], right["base"])
            for arm, steps in spec["launches"].items():
                ready, done = set(), []
                for step in steps:
                    if step["consume"]:
                        self.assertIn(step["consume"], ready)
                        done.append(step["consume"])
                    if step["native"]:
                        done.append(step["native"])
                    if step["scan"]:
                        self.assertNotIn(step["scan"], ready)
                        ready.add(step["scan"])
                self.assertEqual(done, list(k.labels(count)))
                self.assertEqual(len(ready), 0 if arm == "native" else count)
        with self.assertRaises(ValueError):
            k.plan("csa", 24, 8, requests=3)

    def capture(self, spec):
        result = {}
        for arm, steps in spec["launches"].items():
            events = [dict(step, first_err=0, tick=(i+1)*10) for i, step in enumerate(steps)]
            result[arm] = dict(events=events, plan_sha256=joins.plan_digest(spec), config_id="test")
        return result

    def test_consumer_joins(self):
        for count in (1, 2, 4, 8):
            spec = k.plan("csa", 24, 8, requests=count)
            traces = self.capture(spec)
            # The first mixed join publishes IDs only. The final consumer drains alone.
            traces["mixed"]["events"][-1]["tick"] += 17
            mixed = joins.report(spec, traces)["arms"]["mixed"]
            self.assertEqual(len(mixed["completed_at"]), count)
            self.assertEqual(mixed["completed_at"][-1], 10*(count+1)+17)
            if count <= 2:
                self.assertNotIn("interval", mixed)
            else:
                self.assertEqual(mixed["interior"], [10] * (count-3))
                self.assertEqual(mixed["interval"], 10)
            if count == 4:
                self.assertEqual(mixed["forecast_8_requests"], 107)
        for field, value in (("first_err", 7), ("tick", 5), ("consume", "B"), ("scan_rows", 0)):
            bad = [dict(s) for s in traces["mixed"]["events"]]
            bad[1][field] = value
            with self.assertRaises(ValueError):
                joins.report(spec, {**traces, "mixed": {**traces["mixed"], "events": bad}})

    def test_trace_provenance_and_length_check(self):
        small, large = [k.plan("csa", 24, 8, requests=n) for n in (4, 8)]
        traces = self.capture(small)
        short = joins.report(small, traces)
        long = joins.report(large, self.capture(large))
        errors = joins.validate(small, short, large, long)
        self.assertEqual(errors["total"]["native_over_mixed"], 0)
        self.assertEqual(errors["interval"]["mixed"], 0)
        traces["serial"]["config_id"] = "changed"
        with self.assertRaises(ValueError):
            joins.report(small, traces)
        other = k.plan("csa", 24, 8, first=8, requests=8)
        with self.assertRaises(ValueError):
            joins.report(large, self.capture(other))
        with self.assertRaises(ValueError):
            joins.validate(small, short, other, joins.report(other, self.capture(other)))

    def test_dense_sign_oracle_against_packed_k64(self):
        rng = random.Random(337)
        keys = [rng.getrandbits(128) for _ in range(16)]
        block, = k.pack(keys)
        for heads in (32, 64):
            q = [rng.getrandbits(128) for _ in range(heads)]
            weights = [rng.randint(-127, 127) for _ in q]
            blocks = list(k.pack(q, weights))
            values = k.scores(q, weights, keys, 16)
            for i in (0, 7, 8, 15):
                self.assertEqual(k.ref.score(blocks, block, i), values[i])
                h = heads - 1
                mask = q[h] ^ keys[i]
                low = 64 - 2 * (mask & ((1 << 64)-1)).bit_count()
                final = 128 - 2 * mask.bit_count()
                self.assertEqual(k.ref.dot_halves(blocks[-1], 15, block, i),
                                 (k.ref.bits(low), k.ref.bits(final)))

    def test_two_request_images(self):
        spec = k.plan("csa", 24, 8)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "inputs"
            k.emit(spec, root)
            self.assertEqual(json.loads((root / "plan.json").read_text()), spec)
            ids = []
            for label, layout in spec["images"].items():
                data = (root / f"{label}.bin").read_bytes()
                self.assertEqual(len(data), layout["end"] - layout["base"])
                self.assertEqual(data[layout["ids"] - layout["base"]:], b"\xa5" * 8192)
                for t in range(2):
                    desc = data[t*128:t*128+128]
                    self.assertEqual(k.folded.validate(desc, 4, t).bounds,
                                     tuple(spec["bounds"][2*t:2*t+2]))
                    self.assertEqual(struct.unpack_from("<3Q", desc),
                                     (layout["q"] + t*9216, layout["keys"], layout["ids"] + t*4096))
                ids.append(struct.unpack("<2048i", (root / f"{label}.expected.ids").read_bytes()))
                checks = json.loads((root / f"{label}.expected.json").read_text())
                for r, bound in enumerate(spec["bounds"]):
                    row = ids[-1][512*r:512*r+512]
                    self.assertEqual(tuple(sorted(set(row))), row)
                    self.assertTrue(0 <= min(row) <= max(row) < bound)
                    n = spec["tokens"] - 3 + r
                    expected = [["local", x] for x in range(n-128, n)]
                    expected.extend(["compressed", x] for x in row)
                    self.assertEqual(checks[r]["visits"], expected)
                    self.assertGreater(len(checks[r]["merges"]), 1)
            self.assertNotEqual(ids[0], ids[1])

    def test_attention_slice_does_not_change_scan(self):
        spec = k.plan("kimi", 3, 8)
        small = k.fixture(spec, "A")
        self.assertEqual(small, k.fixture(k.plan("kimi", 3, 96), "A"))
        for r, row in enumerate(small[2]):
            self.assertEqual(len(row["visits"]), 2048)
            self.assertTrue(all(pool == "token" and 0 <= i < 3069+r for pool, i in row["visits"]))

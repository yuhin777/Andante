"""Host-only checks for direct preparation and its measurement boundaries."""

from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from direct_layout import DirectPreparation, LENGTHS, PROFILES, canonical, layout
import direct_prepare as bench


class Layout(unittest.TestCase):
    def test_all_profiles(self):
        # Bytes for Q (weights and scales included), appended K, Main Q, appended KV.
        expected = {
            "csa": (4718592, 17408, 67108864, 747520),
            "glm": (2359296, 17408, 67108864, 540672),
            "ernie": (4718592, 69632, 75497472, 1179648),
            "kimi": (2359296, 69632, 113246208, 1179648),
            "mistral": (2359296, 69632, 75497472, 671744),
            "ax": (4718592, 69632, 75497472, 671744),
            "dots_bf": (4718592, 69632, 150994944, 1179648),
        }
        self.assertEqual(set(PROFILES), set(expected))
        self.assertEqual(LENGTHS, (131072, 262144, 524288, 1048576))
        for name, sizes in expected.items():
            for length in LENGTHS:
                d = layout(name, length)
                self.assertEqual((d["query_bytes"], d["append_bytes"],
                                  d["main_query_bytes"], d["kv_append_bytes"]), sizes)
                self.assertEqual(d["query_blocks"] * 1152, d["query_bytes"])
                self.assertEqual(d["key_blocks"] * 1088, d["history_bytes"] + d["append_bytes"])
                self.assertEqual(d["key_blocks"] * d["ratio"] * 16, length)
                self.assertEqual(d["adapter_read_bytes"], sum(sizes[:2]))
                self.assertEqual(d["adapter_write_bytes"], sum(sizes[:2]))
                self.assertEqual(d["history_bytes"] % 1088, 0)
                self.assertEqual(d["direct_repack_bytes"], 0)
        self.assertEqual(layout("ernie", 131072)["appended_keys"], 1024)
        self.assertEqual(layout("csa", 131072)["kv_rows"], [1024, 256])
        for shape in (("other", 131072), ("glm", 131071), ("kimi", 131072.)):
            with self.assertRaises(ValueError):
                layout(*shape)

    def test_oracle_offsets(self):
        vectors = 64
        x = bytes((i % 251) for i in range(vectors * 64))
        s = bytes((i % 255) for i in range(vectors * 4))
        w = b"".join(struct.pack("<f", -(i / 64.)) for i in range(vectors))
        for weights, stride in ((None, 1088), (w, 1152)):
            result = canonical(x, s, weights)
            self.assertEqual(len(result), vectors // 16 * stride)
            for i in range(vectors):
                block, lane = divmod(i, 16)
                start = block * stride
                value, scale = start + lane * 64, start + 1024 + 4 * lane
                self.assertEqual(result[value:value+64], x[i*64:i*64+64])
                self.assertEqual(result[scale:scale+4], s[i*4:i*4+4])
                if weights:
                    self.assertEqual(result[scale+64:scale+68], w[i*4:i*4+4])
        for args in ((x[:-1], s), (x, s[:-1]), (x, s, w[:-1]), (b"", b"")):
            with self.assertRaises(ValueError):
                canonical(*args)

    def test_direct_launch_destinations(self):
        # Inspect the actual writer arguments without emulating any GPU arithmetic.
        calls = []

        class Kernel:
            def __getitem__(self, grid):
                return lambda *args: calls.append((grid, *args))

        class SplitKey:
            def __getitem__(self, rows):
                return self, rows

        def projection(count):
            return SimpleNamespace(is_contiguous=lambda: True, numel=lambda: count * 128)

        modules = dict(torch=SimpleNamespace(float32="fp32"),
                       direct_pack=SimpleNamespace(pack16=Kernel()))
        with patch.dict(sys.modules, modules):
            for name, (heads, ratio, *_) in PROFILES.items():
                writer = DirectPreparation.__new__(DirectPreparation)
                writer.info = layout(name, LENGTHS[-1])
                writer.csa = name == "csa"
                writer.query = SimpleNamespace(view=lambda dtype: dtype)
                writer.tail = range(1024 // ratio // 16)
                iq, ik = projection(1024 * heads), projection(1024 // ratio)
                stride = heads if writer.csa else 128 + heads
                weights = SimpleNamespace(shape=(1024, heads), stride=lambda i: (stride, 1)[i])
                # A direct launch has no split input or destination pointers.
                writer._pack(iq, ik, weights, True)
                self.assertEqual(calls.pop(0), ((64 * heads,), iq, writer.query, writer.query,
                                 weights, "fp32", heads, stride, (128 * heads)**-.5, writer.csa, True))
                self.assertEqual(calls.pop(0), ((64 // ratio,), ik, writer.tail, writer.tail,
                                 None, None, 0, 0, 1., False, True))
                k, ks = SplitKey(), SplitKey()
                writer.op = SimpleNamespace(inputs=["Q", "QS", k, ks, "weights"])
                writer._pack(iq, ik, weights, False)
                self.assertEqual(calls.pop(0)[2:6], ("Q", "QS", weights, "weights"))
                tail = slice(-1024 // ratio, None)
                self.assertEqual(calls.pop(0)[2:4], ((k, tail), (ks, tail)))
                self.assertFalse(calls)
                with self.assertRaises(ValueError):
                    writer._pack(iq, projection(1024 // ratio - 1), weights, True)


class Protocol(unittest.TestCase):
    def test_private_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            frozen, new = Path(tmp) / "old", Path(tmp) / "new"
            frozen.mkdir()
            for name in bench.suite.FILES:
                (frozen / name).write_text(name)
            manifest = bench.suite.inventory(frozen)
            (frozen / "manifest.json").write_text(json.dumps(manifest))
            with redirect_stdout(io.StringIO()):
                bench.stage(frozen, new, reuse=True)
            self.assertEqual(bench.suite.inventory(frozen), manifest)
            self.assertEqual(set(bench.suite.inventory(new)) - set(manifest), set(bench.FILES))
            with self.assertRaises(ValueError):
                bench.stage(frozen, frozen / "bad", reuse=True)
            (new / "direct_pack.py").write_text("changed")
            with self.assertRaises(ValueError):
                bench.suite.validate(new)

    def test_order_and_main_boundaries(self):
        # Give every graph a unique fake duration. Main probes must exclude
        # the preceding preparation while preserving its order on the stream.
        clock = [0]
        calls = []

        class Event:
            def record(self):
                self.t = clock[0]

            def synchronize(self):
                pass

            def elapsed_time(self, end):
                return (end.t - self.t) / 1000.

        def graph(name, duration):
            def replay():
                calls.append(name)
                clock[0] += duration
            return SimpleNamespace(replay=replay)

        cuda = SimpleNamespace(Event=lambda **kw: Event(), synchronize=lambda: None)
        durations = dict(native=100, direct=110, adapted=116, matched_split=108, adapter=15, main=700)
        graphs = {k: graph(k, v) for k, v in durations.items()}
        with patch.dict(sys.modules, capture=SimpleNamespace(telemetry=lambda device: {})):
            result = bench.timed(SimpleNamespace(cuda=cuda), graphs, {})
        times = result["samples_us"]
        self.assertEqual(len(times), 21)
        for i in range(7):
            self.assertEqual(Counter(list(x)[i] for x in times), Counter({k: 3 for k in bench.ARMS}))
        self.assertTrue(all(row["native_main"] == row["direct_main"] == 700 for row in times))
        self.assertEqual(result["paired_delta_us"]["direct_minus_native"], 10)
        self.assertEqual(result["paired_delta_us"]["direct_minus_matched_split"], 2)
        self.assertEqual(result["paired_delta_us"]["adapted_minus_direct"], 6)
        self.assertEqual(calls.count("main"), 10 + 2 * 21)
        replayed = calls[10 * len(graphs):]
        self.assertEqual([replayed[i-1] for i, key in enumerate(replayed) if key == "main"],
                         [k.removesuffix("_main") for x in times for k in x if k.endswith("_main")])
        with self.assertRaises(ValueError):
            bench.summary(times[:-1])
        times[0]["native"] = float("nan")
        with self.assertRaises(ValueError):
            bench.summary(times)


if __name__ == "__main__":
    unittest.main()

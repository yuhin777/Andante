"""Cross-check the streaming E5 reducer with the v4 reference, including ties."""

import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "The optional C++ replay test needs NumPy")
class TestSelectorTrace(unittest.TestCase):
    def test_causal_replay(self):
        from sm120.model.frontend.prefill import CIM_PROFILES, group_traces
        from selector_trace import reduce_tile

        rng = np.random.default_rng(256137)
        for name, profile in CIM_PROFILES.items():
            length = 8192 if name in ("glm", "dots_bf") else 8200
            ratio = 4 if name in ("csa", "glm") else 1
            local = 128 if name == "ernie" else 0
            bounds = [(n - local) // ratio for n in range(length - 7, length + 1)]
            end = bounds[-1]
            data = rng.normal(size=(8, end)).astype(np.float32)
            data[0] = 0
            data[1] = np.arange(end)
            data[2] = -data[1]
            data[3:5] = data[3:5].round()
            ids = np.array([np.sort(np.lexsort((np.arange(v), row[:v]))[-profile.k:])
                            for v, row in zip(bounds, data, strict=True)], dtype=np.int32)
            events = []
            ref, = group_traces(profile, data, [bounds], pauses_at=events)
            trace, stops = reduce_tile(data, ids, end, heads=profile.heads)
            self.assertEqual(trace, [ref.pauses, list(ref.merged), list(ref.tails)])
            self.assertEqual(stops, [[group, list(sizes)] for group, sizes in events])
            ids[7, -1] = -1
            with self.assertRaisesRegex(ValueError, "code -4"):
                reduce_tile(data, ids, end, heads=profile.heads)
            data[1, 3] = np.nan
            with self.assertRaisesRegex(ValueError, "finite"):
                reduce_tile(data, ids, end, heads=profile.heads)

    def test_pending_keys_at_watermark(self):
        from selector_trace import reduce_tile

        k, end = 2048, 8192
        data = np.zeros((8, end), np.float32)
        # At k+496 issues, H64 sees 480 appends and H32 sees 479.
        data[:, k:k + 14] = -1.
        ids = np.array([np.arange(v - k, v) for v in range(end - 7, end + 1)], dtype=np.int32)
        for heads, crossing in ((64, k + 496), (32, k + 512)):
            _, stops = reduce_tile(data, ids, end, heads=heads)
            self.assertEqual(stops[0][0] * 16, crossing)

    def test_continuous_crossing(self):
        from selector_trace import reduce_tile
        from sm120.model.frontend.prefill import CONTINUOUS_PROFILES, group_traces

        for p in CONTINUOUS_PROFILES.values():
            k = p.k
            stride = 8192
            ratio = 4 if k == 512 else 1
            bounds = [(stride * ratio - 7 + i) // ratio for i in range(8)]
            ids = np.array([np.arange(v-k, v) for v in bounds], dtype=np.int32)
            scores = np.ones((8, stride), dtype=np.float32)
            rejects = 13 if p.heads == 32 else 14
            scores[:, k:k+rejects] = 0
            _, old = reduce_tile(scores, ids, stride, heads=p.heads)
            trace, stops = reduce_tile(scores, ids, stride, heads=p.heads, continuous=True)
            self.assertEqual(old[0], [(k+496)//16, [496-rejects]*8])
            self.assertEqual(stops[0], [(k+512)//16, [512-rejects]*8])
            events = []
            ref, = group_traces(p, scores, [bounds], pauses_at=events)
            self.assertEqual(trace, [ref.pauses, list(ref.merged), list(ref.tails)])
            self.assertEqual(stops, [[g, list(v)] for g, v in events])

    def test_one_mi_last_tile(self):
        from selector_trace import reduce_tile
        from sm120.model.frontend.prefill import CIM_PROFILES, group_traces

        for name, ratio in (("glm", 4), ("ax", 1)):
            profile = CIM_PROFILES[name]
            length = 1048576
            end = length // ratio
            bounds = [n // ratio for n in range(length - 7, length + 1)]
            ids = np.array([np.arange(v - profile.k, v) for v in bounds], dtype=np.int32)
            data = np.zeros((8, end), np.float32)
            trace, stops = reduce_tile(data, ids, end, heads=profile.heads)
            events = []
            ref, = group_traces(profile, None, [bounds], pauses_at=events)
            self.assertEqual(trace, [ref.pauses, list(ref.merged), list(ref.tails)])
            self.assertEqual(stops, [[group, list(sizes)] for group, sizes in events])

    def test_chunked_score_collector(self):
        from selector_trace import Collector

        class HostTensor(np.ndarray):
            def cpu(self):
                return self

            def contiguous(self):
                return self

            def numpy(self):
                return np.asarray(self)

        length = 4096
        for heads, ratio, local, step in ((64, 4, 0, 4), (32, 4, 0, 2), (64, 1, 128, 1)):
            k = 512 if ratio == 4 else 2048
            bounds = (np.arange(length - 1023, length + 1, dtype=np.int32) - local) // ratio
            ids = (bounds[:, None] + np.arange(-k, 0, dtype=np.int32)).view(HostTensor)
            data = np.zeros((step, length // ratio), np.float32).view(HostTensor)
            collector = Collector(length)
            for first in range(0, 1024, step):
                collector.add(first, data, ids, heads=heads, ratio=ratio, local=local)
            traces, stops = collector.finish()
            self.assertEqual((len(traces), len(stops)), (128, 128))
            with self.assertRaises(ValueError):
                collector.add(0, data, ids, heads=heads, ratio=ratio, local=local)


if __name__ == "__main__":
    unittest.main()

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
        for name, end in (("ax", 4104), ("dots_bf", 8192)):
            bounds = list(range(end - 7, end + 1))
            data = rng.normal(size=(8, end)).astype(np.float32)
            data[0] = 0
            data[1] = np.arange(end)
            data[2] = -data[1]
            data[3:5] = data[3:5].round()
            ids = np.array([np.sort(np.lexsort((np.arange(v), row[:v]))[-2048:])
                            for v, row in zip(bounds, data, strict=True)], dtype=np.int32)
            events = []
            ref, = group_traces(CIM_PROFILES[name], data, [bounds], pauses_at=events)
            trace, stops = reduce_tile(data, ids, end)
            self.assertEqual(trace, [ref.pauses, list(ref.merged), list(ref.tails)])
            self.assertEqual(stops, [[group, list(sizes)] for group, sizes in events])
            ids[7, -1] = -1
            with self.assertRaisesRegex(ValueError, "code -4"):
                reduce_tile(data, ids, end)
            data[1, 3] = np.nan
            with self.assertRaisesRegex(ValueError, "finite"):
                reduce_tile(data, ids, end)


if __name__ == "__main__":
    unittest.main()

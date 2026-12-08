"""Shape, grid and fallback checks for the stock H64 dispatch."""

import unittest

if __package__:
    from .dispatch import dispatch
else:
    from dispatch import dispatch


class DispatchTests(unittest.TestCase):
    def test_causal_work(self):
        for rows in (1024, 2048):
            for length in (131072, 262144, 524288):
                with self.subTest(rows=rows, length=length):
                    result = dispatch(32, rows, length)
                    # Aligned request bases. The later query in each pair
                    # determines the number of complete 128-Key boxes.
                    visible = [i // 4 for i in range(length - rows + 1, length + 1)]
                    tiles = sum((v + 127) // 128 for v in visible[1::2])
                    self.assertEqual(result["visible_scores"], 32 * sum(visible))
                    self.assertEqual(result["scan_tile_lanes"], 32 * 256 * tiles)
                    samples = {131072: 0, 262144: 32, 524288: 64}
                    self.assertEqual(result["sample_tile_lanes"], 32 * rows * samples[length] * 128)
                    self.assertEqual(result["rescan_tile_lanes"], 0)

    def test_resident_grids_and_mask(self):
        result = dispatch(32, 1024, 131072)
        self.assertEqual(result["route"], "resident")
        self.assertEqual(result["resident_classes"], 2)
        self.assertEqual(result["resident_tile_lanes"], [0, result["scan_tile_lanes"]])
        self.assertEqual([g["ctas"] for g in result["launches"]], [128, 170, 170])
        self.assertEqual(len(result["chunks"]), 1)

    def test_unaligned_second_request(self):
        # The second request starts at Key 129. Its first pair now spans
        # two boxes despite seeing just 128 Keys in each row.
        result = dispatch(2, 4, 516)
        self.assertEqual(result["scan_tile_lanes"], (1 + 2 + 2 + 2) * 256)

    def test_mixed_classes_at_scan_boundary(self):
        cap = 3 * 16384
        self.assertEqual(dispatch(1, 4, cap * 4)["route"], "resident")
        result = dispatch(1, 4, (cap + 1) * 4)
        self.assertEqual(result["route"], "long")
        self.assertEqual(result["resident_tile_lanes"], [0, 0, 2 * cap])
        self.assertEqual(result["sample_tile_lanes"], 2 * 32 * 128)
        with self.assertRaises(ValueError):
            dispatch(1, 4, (cap + 1) * 4, fallback_passes={0: 4})

    def test_long_chunks_and_early_exit_grids(self):
        result = dispatch(32, 1024, 524288)
        self.assertTrue(result["pdl"])
        self.assertEqual(result["resident_tile_lanes"], [0, 0, 0])
        self.assertEqual([c["first_row"] for c in result["chunks"]], list(range(0, 32768, 4096)))
        grids = result["launches"]
        self.assertEqual([g["stage"] for g in grids[:4]], ["rows"] + ["resident"] * 3)
        self.assertEqual([g["stage"] for g in grids[4:]],
                         ["sample", "tau", "scan", "finalize", "exact"] * 8)
        self.assertEqual(result["launched_ctas"], 128 + 3 * 170 + 8 * (3 * 170 + 4097 + 4096))

    def test_fused_tail_and_programmatic_launch(self):
        result = dispatch(1, 4100, 262144, pdl=False)
        self.assertFalse(result["pdl"])
        self.assertEqual(result["launches"], dispatch(1, 4100, 262144)["launches"])
        tail = [g for g in result["launches"] if g.get("first_row") == 4096]
        self.assertEqual([g["stage"] for g in tail], ["sample", "scan", "exact"])
        self.assertEqual([g["ctas"] for g in tail], [128, 170, 170])
        self.assertTrue(all(g["cooperative"] for g in tail))

    def test_fallback_is_single_row_and_chunk_local(self):
        result = dispatch(5, 1024, 524288, fallback_passes={1023: 4, 4096: 7})
        first, last = result["chunks"]
        self.assertEqual(first["rescan_tile_lanes"], 4 * 131072)
        self.assertEqual(last["rescan_tile_lanes"], 7 * (131072 - 256))
        self.assertEqual(result["fallback_rows"], 2)
        # Rows 2 and 3 straddle a tile edge. Only row 3 needs another box.
        left = dispatch(1, 1024, 524288, fallback_passes={2: 4})
        self.assertEqual(left["rescan_tile_lanes"], 4 * (131072 - 256))
        result = dispatch(1, 1024, 524288, fallback_passes={3: 4})
        self.assertEqual(result["rescan_visible_scores"], 4 * (131072 - 255))
        self.assertEqual(result["rescan_tile_lanes"], 4 * (131072 - 128))

    def test_invalid_inputs(self):
        for shape in ((0, 4, 8), (1, 5, 8), (1, 4, 11), (1, 4, 4)):
            with self.assertRaises(ValueError):
                dispatch(*shape)
        for passes in ({1024: 4}, {-1: 4}, {0: 5}):
            with self.assertRaises(ValueError):
                dispatch(1, 1024, 524288, fallback_passes=passes)


if __name__ == "__main__":
    unittest.main()

"""Independent geometry and event checks for the H64 attention ledger."""
import unittest
from collections import defaultdict

from hardware import default
from phases import _pass_cycles, atomic_bank_rounds, native_h64
from schema import Unsupported


class H64Tests(unittest.TestCase):
    def setUp(self):
        self.h = default()

    def test_geometry(self):
        rows, panels = 17, 17*20
        work, _, stats = native_h64(self.h, rows, panels)
        # Reconstruct MACs from the dense, padded Q x K and P x V matrices.
        self.assertEqual(work["bf16"] * 16*8*16, rows*64*640*(512+64))
        self.assertEqual(work["fp8"] * 16*8*32, rows*64*640*448)
        self.assertEqual(stats["attention_dequantized"], rows*2*640*448)
        self.assertEqual(stats["attention_atomic_updates"], rows*64*640*7//2)
        self.assertEqual(stats["attention_d2_lds"], panels*448//8*64//32*8)
        self.assertEqual(stats["attention_d2_prmt"], stats["attention_d2_lds"]*3//4)
        # Two XORs per statistic, two statistics per lane, max and sum.
        self.assertEqual(work["shuffle"], panels*8*2*2*2*2)
        self.assertEqual(stats["attention_qk_rope_references"], panels*64*8)
        self.assertEqual(stats["attention_xv_rope_references"], panels*64*8)
        self.assertEqual(stats["attention_rope_sectors"], panels*64*4*2)

    def test_atomic_bank_rounds(self):
        # Contending lanes still perform distinct updates, even if the
        # address is identical. Check all layouts of the independent probe.
        from amax_check import ARMS, WIDE, geometry, service
        for fan, chunks, private, join in ARMS + WIDE:
            geo = geometry(fan, chunks, private)
            count = atomic_bank_rounds(geo["warp_instructions"], fan)
            self.assertEqual(count, max(2*geo["lane_updates"]//32, geo["warp_bank_rounds"]))
            expected = count*128/self.h["shared_bw"] + join*self.h["barrier"]
            self.assertEqual(service(self.h,geo,join)["bank_floor"], expected)
        for variant in ({}, dict(persistent_depth=1, persistent_ctas=1)):
            _, _, stats = native_h64(self.h, 1, 20, **variant)
            self.assertEqual(stats["attention_atomic_bank_rounds"], 20*8*28*4)
            self.assertEqual(stats["attention_atomic_updates"], 20*8*28*32)

    def test_collectives(self):
        work, _, stats = native_h64(self.h, 1, 20)
        per_pass = 1 + 2 + 1 + 2 + 2 + 1
        per_tile = 2 + 2 + 7 + 2
        self.assertEqual(work["barriers"], 2*per_pass + 20*(per_tile+2))
        self.assertEqual(stats["attention_bulk_waits"], 20)
        self.assertEqual(stats["attention_handoffs"], 40)
        self.assertEqual(stats["attention_math_barriers"], 2*(per_pass-1) + 20*per_tile)

    def test_rescale_bound(self):
        low, lo, _ = native_h64(self.h, 1, 20, rescale_groups=0)
        high, hi, stats = native_h64(self.h, 1, 20)
        self.assertEqual(stats["attention_rescale_groups"], 40)
        # 512 output elements per head plus one denominator for each of
        # eight warps and each of four lanes contributing to that head.
        self.assertEqual((high.pop("ffma") - low.pop("ffma"))*32, 40*16*(512+8*4))
        self.assertEqual(high, low)
        self.assertGreaterEqual(hi, lo)

    def test_slots(self):
        h = dict(barrier=1, mbarrier=1, l2_latency=10, bulk448=100)
        # Issued at 10,20,142,174. Readers retire at 141,173,273,305.
        self.assertEqual(_pass_cycles(h, 4, 2, 0, 30, 0), 305)
        self.assertEqual(_pass_cycles(h, 4, 1, 0, 30, 0), 537)
        # No reuse, and a long Q prelude fully hides the incoming copy.
        self.assertEqual(_pass_cycles(h, 1, 1, 200, 30, 4), 236)

    def test_persistent(self):
        base, _, _ = native_h64(self.h, 4, 80)
        single, t1, _ = native_h64(self.h, 4, 80, persistent_ctas=2, persistent_depth=1)
        dual, t2, _ = native_h64(self.h, 4, 80, persistent_ctas=2, persistent_depth=2)
        self.assertEqual(single, dual)
        self.assertGreater(t1, t2)
        self.assertEqual(base["barriers"] - single["barriers"], 8 - 2)
        self.assertEqual(single["shared"] - base["shared"], 80*(8192*2 - 64*8*8))
        for key in ("bf16", "fp8", "ffma", "shuffle", "sfu"):
            self.assertEqual(base[key], single[key])

    def test_bank_geometry(self):
        # Compute distinct 32-bit words per bank after same-word broadcast.
        def rounds(offsets):
            banks = defaultdict(set)
            for offset in offsets:
                banks[(offset//4) % 32].add(offset//4)
            return max(map(len, banks.values()))
        self.assertEqual(rounds((lane%4)*4*464 + (lane//16)*4 for lane in range(32)), 2)
        for stride, conflict in ((912, 1), (80, 1), (128, 8)):
            self.assertEqual(rounds(r*stride + c*4 for r in range(8) for c in range(4)),
                             conflict)
        for stride in (128, 1024):
            self.assertEqual(rounds((lane//4)*stride + (lane%4)*4 for lane in range(32)), 8)

    def test_fail_closed(self):
        for rows, panels, opts in ((1, 3, {}), (1, 22, {}), (0, 0, {}),
                                   (1, 4, dict(rescale_groups=9)),
                                   (1, 4, dict(persistent_depth=2)),
                                   (1, 4, dict(persistent_depth=1, persistent_ctas=2))):
            with self.assertRaises(Unsupported):
                native_h64(self.h, rows, panels, **opts)


if __name__ == "__main__":
    unittest.main()

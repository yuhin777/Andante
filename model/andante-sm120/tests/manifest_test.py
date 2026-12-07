"""Marker registration must never reinterpret an ordinary move or conversion."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manifest import sites

PTX = b""".version 9.2
.target sm_120a
.address_size 64
.visible .entry example() {
 mov.u32 %r1, %r2;
 andante_idx_submit:
 @!%p1 mov.u32 %r3, %r4;
 cvt.u32.u64 %r5, %rd6;
 andante_idx_wave_sync:
 cvt.u32.u64 %r7, %rd8;
}
"""


class MarkerTest(unittest.TestCase):
    def test_binding(self):
        a, b = sites(PTX, "example")
        self.assertEqual((a["offset"], a["line"], a["predicate"]),
                         (PTX.index(b"@!"), 7, "@!%p1"))
        self.assertEqual((a["dst"], a["src"]), (["u32", "%r3"], ["u32", "%r4"]))
        self.assertEqual(b["offset"], PTX.index(b"cvt.u32.u64 %r7"))
        self.assertEqual(b["src"], ["u64", "%rd8"])

    def test_reject(self):
        for source in [PTX.replace(b"%rd8", b"%r8"),
                       PTX.replace(b"andante_idx_submit:", b""),
                       PTX.replace(b"sm_120a", b"sm_120"),
                       PTX + PTX, PTX.replace(b"example(", b"other("),
                       PTX.replace(b"@!", b"}\n.entry other(){\n@!")]:
            with self.assertRaises(ValueError):
                sites(source, "example")


if __name__ == "__main__":
    unittest.main()

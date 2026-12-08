"""Check marker binding and launch controls without a CUDA toolchain."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manifest import main, sites, verify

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

    def test_exclusive_k64(self):
        for form in (b"mma.sync.aligned.m16n8k64.row.col.kind::mxf4",
                     b"mma.sync.aligned.kind::mxf4nvf4.block_scale.m16n8k64.row.col"):
            with self.assertRaisesRegex(ValueError, "Native K64"):
                sites(PTX + b".func helper() { " + form + b" ...; }", "example")
            sites(PTX + b"// " + form, "example")
        sites(PTX + b"mma.sync.aligned.m16n8k32.row.col.f32.e4m3;", "example")

    def test_reject(self):
        for source in [PTX.replace(b"%rd8", b"%r8"),
                       PTX.replace(b"andante_idx_submit:", b""),
                       PTX.replace(b"sm_120a", b"sm_120"),
                       PTX + PTX, PTX.replace(b"example(", b"other("),
                       PTX.replace(b"@!", b"}\n.entry other(){\n@!")]:
            with self.assertRaises(ValueError):
                sites(source, "example")


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        bound = dict(entry="example", sites=sites(PTX, "example"))
        mock_image = patch("manifest.image", return_value=bound)
        mock_image.start()
        self.addCleanup(mock_image.stop)
        self.doc = dict(image=bound, schedule="b32", rows=8, slots=6, panels=2)

    def header(self, doc):
        with redirect_stdout(StringIO()) as output:
            verify(doc, Path("probe"), Path("selected.ptx"))
        return output.getvalue().splitlines()[0]

    def test_create(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            args = ["manifest.py", "create", "probe", "example", str(path), "--schedule", "b32"]
            for flags, enabled in [([], False), (["--peer-feedback"], True)]:
                with patch.object(sys, "argv", args + flags):
                    main()
                doc = json.loads(path.read_text())
                self.assertIs(doc["peer_feedback"], enabled)
                self.assertEqual(self.header(doc), f"example 8 6 2 {int(enabled)}")

    def test_legacy(self):
        self.assertEqual(self.header(self.doc), "example 8 6 2 0")

    def test_reject_non_boolean(self):
        for value in [0, 1, None, "false", [], {}]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.header(dict(self.doc, peer_feedback=value))


if __name__ == "__main__":
    unittest.main()

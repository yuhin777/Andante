"""Exercise both E7 staging paths without synthesis or measured prices."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import run
import test_flow


class Pair(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.fpu = self.root / "fixture.sv"
        self.fpu.write_text("// Structural staging only.\n")
        self.banks = self.root / "banks.json"
        self.banks.write_text(json.dumps(test_flow.Flow.catalog()))
        self.out = self.root / "pair"

    def stage(self):
        return run.stage(self.out, self.banks, self.fpu, run.digest(self.fpu))

    def test_arms_and_provenance(self):
        root = self.stage()
        for arm, count in (("native", 111), ("andante", 129)):
            b = run.load(root / arm / "build.json")
            self.assertEqual(sum(b["banks"].values()), count)
            self.assertEqual(b["banks"].get("heap", 0), 4 if arm == "andante" else 0)
        (root / "andante/VortexFPU.sv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Unmatched FPU"):
            run.check(root)

    def test_reject_previous_geometry(self):
        data = run.load(self.banks)
        del data["specs"]["heap"]
        self.banks.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.stage()
        self.assertFalse(self.out.exists())

    def test_reject_stale_rtl(self):
        root = self.stage()
        (root / "source.json").write_text('{"rtl": {}}')
        with self.assertRaisesRegex(ValueError, "Different RTL"):
            run.check(root)


if __name__ == "__main__":
    unittest.main()

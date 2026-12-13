"""Exercise the ASAP7 pin transform on a tiny structural example."""
import gzip
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "activity"))
from drivers import index
from saif import convert


class PolarityTest(unittest.TestCase):
    def test_inverted_output(self):
        sample = """module top(clk);
  input clk;
  INVx1_ASAP7_75t_R _5_ (
    .A(_7_),
    .Y(data)
  );
  DFFHQNx1_ASAP7_75t_R _6_ (
    .CLK(clk),
    .D(next),
    .QN(_7_)
  );
endmodule
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drivers = root / "pins.tsv"
            with drivers.open("w") as out:
                result = index(io.StringIO(sample), {"": ()}, "top", out)
            self.assertEqual(result["inverted_qn"], 1)
            with gzip.open(root / "trace.gz", "wt") as trace:
                trace.write("64 2 16 1\ndata 1 2 5\n")
            saif = io.StringIO()
            stats = {"modules": {"top": {"num_cells_by_type": {}}}}
            counts = convert(root / "trace.gz", stats, saif, 5000, "top", "", drivers)
            self.assertEqual(counts["mapped_q"], 1)
            self.assertIn("(Y (T0 55000)(T1 25000)(TX 0)(TC 2)", saif.getvalue())
            self.assertIn("(QN (T0 25000)(T1 55000)(TX 0)(TC 2)", saif.getvalue())


if __name__ == "__main__":
    unittest.main()

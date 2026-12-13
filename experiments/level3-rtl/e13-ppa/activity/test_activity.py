"""Small checks of activity names, units and accounting. No EDA tools required."""
import gzip
import io
from pathlib import Path
import tempfile
import unittest

from drivers import index
from saif import convert, instance_paths
from screen import compute


class ActivityTest(unittest.TestCase):
    @staticmethod
    def stats():
        return {"modules": {
            "top": {"num_cells_by_type": {"stage$top.g[0].unit": 1}},
            "stage$top.g[0].unit": {"num_cells_by_type": {"sky130_fd_sc_hd__dfxtp_1": 1}},
        }}

    def test_pins(self):
        stats = self.stats()
        paths = instance_paths(stats, "top")
        self.assertEqual(paths["g[0].unit"], ("g[0].unit",))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drivers = root / "pins.tsv"
            with drivers.open("w") as out:
                result = index(io.StringIO(r"""module top(clk, en);
  input clk;
  input en;
endmodule
module \stage$top.g[0].unit (clk, result);
  sky130_fd_sc_hd__dfxtp_1 _12_ (
    .CLK(clk),
    .D(_3_),
    .Q(\buf.q [1])
  );
  sky130_fd_sc_hd__clkinv_1 _13_ (
    .A(_3_),
    .Y(\test.valid )
  );
endmodule
"""), paths, "top", out)
            self.assertEqual(result["named_q"], 1)
            self.assertEqual(result["primary_inputs"], 1)
            sample = root / "sample.gz"
            with gzip.open(sample, "wt") as f:
                f.write("8192 2 16 5\nen 1 2 5\ng[0].unit.buf.q 2 0 0 4 8\n"
                        "g[0].unit.test.valid 1 8 10\ng[0].unit.sram.reads 1 8 8\n")
            output = io.StringIO()
            counts = convert(sample, stats, output, 100000, "top", "", drivers)
            self.assertEqual((counts["mapped_q"], counts["primary"], counts["selected_bits"]), (1, 1, 3))
            text = output.getvalue()
            self.assertIn("(DURATION 1600000)", text)
            self.assertIn("(Q (T0 800000)(T1 800000)(TX 0)(TC 4)", text)
            self.assertIn("(Y (T0 600000)(T1 1000000)(TX 0)(TC 8)", text)
            self.assertNotIn("sram", text)
            self.assertEqual(text.count("("), text.count(")"))
            drivers.write_text(drivers.read_text() * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate driver"):
                convert(sample, stats, io.StringIO(), 100000, "top", "", drivers)

    def test_long_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "sample.gz"
            with gzip.open(sample, "wt") as f:
                f.write("100000000 20000 160000 1\nen 1 30000 90000\n")
            output = io.StringIO()
            convert(sample, self.stats(), output, 100000, "top", "")
            self.assertIn("(TIMESCALE 1 ns)", output.getvalue())
            self.assertIn("(DURATION 16000000)", output.getvalue())
            self.assertIn("(T1 9000000)", output.getvalue())

    def test_pair_accounting(self):
        for rows in (4, 16):
            result = compute(dict(tokens=0, mode="mixed", cycles=10000000),
                             dict(macro_plus_cell_area_mm2=3),
                             dict(period_ns=100, total_mW=2000, dynamic_mW=1500, buffers_mm2=1),
                             dict(cycles=10000000, ddr_bytes=25000000, l2_bytes=50000000), rows)
            self.assertAlmostEqual(result["mJ_request"], 1000)
            self.assertAlmostEqual(result["rows_J"], rows)
            self.assertAlmostEqual(result["rows_s_mm2"], rows/2)
            self.assertAlmostEqual(result["edp_J_s"], 0.5)
            self.assertAlmostEqual(result["external_20pJ_bit_mJ_request"], 2)


if __name__ == "__main__":
    unittest.main()

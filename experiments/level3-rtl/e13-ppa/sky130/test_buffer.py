"""Exercise netlist byte recovery, connectivity, and fanout without EDA tools."""

import gzip
import hashlib
import io
from pathlib import Path
import tempfile
import unittest

import buffer


LIB = """library ("test") {
    cell ("sky130_fd_sc_hd__buf_4") {
        area : 7.5072;
        pin ("A") {
            direction : "input";
        }
        pin ("X") {
            direction : "output";
            function : "(A)";
        }
    }
    cell ("sky130_fd_sc_hd__dfxtp_1") {
        pin ("CLK") {
            direction : "input";
            clock : "true";
        }
        pin ("D") {
            direction : "input";
        }
        pin ("Q") {
            direction : "output";
        }
    }
}
"""


def loads(net, count, stem="p"):
    return "".join(f"  sky130_fd_sc_hd__buf_4 {stem}{i} (\n"
                   f"    .A({net}),\n    .X()\n  );\n" for i in range(count))


def flop(q, name="ff"):
    return (f"  sky130_fd_sc_hd__dfxtp_1 {name} (\n"
            f"    .CLK(c),\n    .D(data),\n    .Q({q})\n  );\n")


class BufferTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.lib = Path(work.name) / "test.lib"
        self.lib.write_text(LIB)
        self.src = Path(work.name) / "original.v"
        self.dest = Path(work.name) / "result.v"

    def apply(self, design):
        self.src.write_text(design)
        result = buffer.run(self.src, self.dest, self.lib)
        self.assertEqual(result["collapsed_sha256"], hashlib.sha256(design.encode()).hexdigest())
        return result

    def test_window_and_multiple_modules(self):
        # The first escaped name includes [0]. The second indexes an escaped vector.
        scalar = "\\bank.q[0] "
        bit = "\\bank.q [1]"
        design = ("module top(c, data);\n  input c;\n  input data;\n"
                  "  wire \\bank.q[0] ;\n  wire [1:0] \\bank.q ;\n"
                  + flop(scalar) + flop(bit, "other") + loads(scalar, 65)
                  + loads(bit, 9, "r") + loads("c", 50, "k")
                  + "  assign \\bank.q [0] = 1'b0;\nendmodule\n"
                  + "module \\test.a[1] (word);\n  input [31:0] word;\n"
                  + loads("word[15]", 8) + loads("word[16]", 64, "q") + "endmodule\n")
        result = self.apply(design)
        top = result["modules"]["top"]
        self.assertEqual((top["buffers"], top["depth"], top["trees"]), (13, 2, 2))
        self.assertEqual(top["skipped_high_fanout"], {"clock": 1})
        self.assertEqual(result["modules"]["test.a[1]"]["buffers"], 8)
        self.assertEqual(result["max_branch_fanout"], 8)
        self.assertAlmostEqual(result["added_logic_mm2"], 21 * 7.5072 / 1e6)
        output = self.dest.read_text()
        self.assertIn(f".Q({bit})", output)
        self.assertIn(f".Q({scalar})", output)
        self.assertEqual(output.count(".A(c)"), 50)
        self.assertEqual(output.count(".A(word[15])"), 8)

    def test_child_and_macro_pins_stay_unchanged(self):
        child = "  relay child (\n    .din(bus[2]),\n    .dout(q)\n  );\n"
        macro = "  sky130_sram_x memory (\n    .addr0(address)\n  );\n"
        design = ("module top(bus, address);\n  input [7:0] bus;\n  input address;\n"
                  "  wire q;\n" + child + macro + loads("bus[2]", 9)
                  + loads("q", 9, "r") + loads("address", 9, "m") + "endmodule\n"
                  + "module relay(din, dout);\n  input din;\n  output dout;\n"
                  "  assign dout = din;\nendmodule\n")
        result = self.apply(design)
        self.assertEqual(result["buffers"], 4)
        self.assertEqual(result["modules"]["top"]["skipped_high_fanout"], {"opaque": 1})
        self.assertIn(child + macro, self.dest.read_text())

    def test_multiple_drivers_and_aliases(self):
        design = ("module top(c, data);\n  input c;\n  input data;\n  wire q;\n"
                  "  wire [1:0] x;\n" + flop("q") + flop("q", "ff2")
                  + flop("x[1]", "ff3") + loads("q", 11) + loads("x[1]", 14, "r")
                  + "  assign x[1] = data;\nendmodule\n")
        result = self.apply(design)
        self.assertEqual(result["buffers"], 0)
        self.assertEqual(self.src.read_bytes(), self.dest.read_bytes())

    def test_collision_unknown_pin_and_inverting_function(self):
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.apply("module top();\n  wire __ob4_fanout_n0;\nendmodule\n")
        with self.assertRaisesRegex(ValueError, "unsupported"):
            self.apply("module top();\n" + loads("x", 1).replace(".A(", ".BAD(") + "endmodule\n")
        self.lib.write_text(LIB.replace('"(A)"', '"!A"'))
        with self.assertRaisesRegex(ValueError, "noninverting"):
            buffer.liberty(self.lib)

    def test_reverse_validation_rejects_tampering(self):
        design = "module top(x);\n  input x;\n" + loads("x", 16) + "endmodule\n"
        result = self.apply(design)
        pins = buffer.liberty(self.lib)[0]
        output = self.dest.read_text()
        for old, new, error in ((".A(x)", ".A(y)", "SHA-256"),
                                ("buf_4 __ob4", "buf_8 __ob4", "wrong buffer"),
                                (".A(__ob4_fanout_n1)", ".A(__ob4_fanout_n0)", "fanout|unused")):
            self.dest.write_text(output.replace(old, new))
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                buffer.collapse(self.dest, pins, result["source_sha256"])

    def test_deterministic_gzip(self):
        content = ("module top(x);\n  input x;\n" + loads("x", 513) + "endmodule\n").encode()
        src = self.src.with_suffix(".v.gz")
        src.write_bytes(gzip.compress(content))
        a = self.dest.with_suffix(".a.gz")
        b = self.dest.with_suffix(".b.gz")
        report = buffer.run(src, a, self.lib)
        self.assertEqual(report, buffer.run(src, b, self.lib))
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertEqual(report["buffers"], 65 + 9 + 2)
        self.assertEqual(report["modules"]["top"]["depth"], 3)
        with self.assertRaises(FileExistsError):
            buffer.run(src, b, self.lib)

    def test_large_regular_tree(self):
        # Check arithmetic for a high fanout without constructing its sinks.
        leaves, count, depth = buffer.plant(io.BytesIO(), {b"instr_i[15]": 196664}, 8)
        self.assertEqual((leaves[b"instr_i[15]"][1], depth), (24583, 5))
        self.assertEqual(count, 24583 + 3073 + 385 + 49 + 7)


if __name__ == "__main__":
    unittest.main()

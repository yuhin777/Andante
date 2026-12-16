"""Small, intentionally renamed structural cases. No PDK or OpenSTA required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from repair import BUFFER, baseline, bounds, charge, receipt, timing_files
from repair_graph import INVERTERS, TOP, expand, isolate, trace
from technology import digest, save

FF = "DFFHQNx1_ASAP7_75t_R"
ROOT = "NOR2xp33_ASAP7_75t_R"


def cell(kind, name, **pins):
    body = ",\n".join(f"    .{p}({v})" for p, v in pins.items())
    return f"  {kind} {name} (\n{body}\n  );\n"


class Repair(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.graph = self.path / "parent.v"
        self.out = self.path / "selected.v"
        harts = ("left", "right")
        self.endpoints = {i: {(c, f"capture_{i}") for c in harts} for i in range(64)}
        self.refs = {("left", "observe", "A"): ["l"], ("right", "observe", "A"): ["r"]}
        declarations = "  input [63:0] ddr_bytes_i;\n  wire [63:0] ddr_bytes_i;\n"
        top = f"module {TOP}(ddr_bytes_i, clk);\n" + declarations + "  input clk;\n"
        top += "  wire source;\n  wire broadcast;\n  assign broadcast = source;\n"
        top += cell(ROOT, "source_renamed", A="1'b0", B="1'b0", Y="source")
        children = ""
        for c in harts:
            kind = "\\child$" + TOP + "." + c
            top += cell(kind, c, clk="clk", ddr_bytes_i="ddr_bytes_i", local="broadcast")
            children += f"module {kind} (clk, ddr_bytes_i, local);\n" + declarations
            children += "  input local;\n  input clk;\n"
            children += cell(BUFFER, "observe", A="local", Y="test")
            for i in range(64):
                children += cell(FF, f"capture_{i}", CLK="clk", D=f"ddr_bytes_i[{i}]", QN=f"q{i}")
            children += "endmodule\n"
        self.graph.write_text(top + "endmodule\n" + children)
        self.sha = digest(self.graph)

    def test_converging_aliases_and_selective_hold(self):
        groups, direct = trace(self.graph, self.sha, self.refs, self.endpoints)
        self.assertEqual(len(groups), 1)
        _, blocked, evidence, pins = groups[0]
        self.assertFalse(blocked)
        self.assertEqual(sorted(evidence), ["l", "r"])
        self.assertEqual(len(pins), 3)
        self.assertEqual(len(direct), 64)
        proof = isolate(self.graph, self.out, self.sha, [p for p in pins if p[2] == ROOT], BUFFER, {0, 63})
        self.assertEqual(proof["collapsed_sha256"], digest(self.graph))
        self.assertEqual(proof["netlist_sha256"], digest(self.out))
        s = self.out.read_text()
        self.assertEqual(s.count(".ddr_bytes_i(__ob4_ddr_held)"), 2)
        self.assertEqual(s.count("assign __ob4_ddr_held"), 62)
        self.assertEqual(s.count(BUFFER), 3)
        for inv in INVERTERS:
            self.assertEqual(s.count(inv), 2)
        self.assertIn("assign __ob4_ddr_held[1] = ddr_bytes_i[1];", s)
        self.assertLess(s.index("input clk;"), s.index("__ob4_ddr_inv_"))
        self.assertLess(s.index("__ob4_ddr_out_63"), s.index("source_renamed"))
        with self.assertRaisesRegex(ValueError, "prefix collision"):
            trace(self.out, digest(self.out), {}, {})

    def test_reject_stale_or_unexpected(self):
        with self.assertRaisesRegex(ValueError, "Different uncompressed"):
            trace(self.graph, "0"*64, self.refs, self.endpoints)
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            trace(self.graph, self.sha, {("left", "gone", "D"): []}, {})
        self.endpoints[3] = {("right", "capture_3"), ("left", "capture_4")}
        with self.assertRaisesRegex(ValueError, "Unexpected DDR"):
            trace(self.graph, self.sha, {}, self.endpoints)
        with self.assertRaisesRegex(ValueError, "Incomplete patch"):
            isolate(self.graph, self.out, self.sha, [("", "old", ROOT, "Y", "source")], BUFFER, set())

    def test_unchanged(self):
        proof = isolate(self.graph, self.out, self.sha, [], BUFFER, set())
        self.assertEqual(proof["netlist_sha256"], self.sha)

    def test_clock_and_macro_boundary(self):
        more, _ = trace(self.graph, self.sha, {("left", "capture_1", "CLK"): [1]}, {})
        self.assertTrue(more[0][1])
        s = self.graph.read_text().replace("endmodule", cell("OB4RAM_test", "ram", we="broadcast") +
                                          "endmodule", 1)
        self.graph.write_text(s)
        groups, _ = trace(self.graph, digest(self.graph), self.refs, {})
        self.assertTrue(groups[0][1])

    def test_bit_order(self):
        self.assertEqual(expand("", "{ a[4:3], b, 2'b10 }", {("", "b"): (1, 0)}),
                         [("", "a[4]"), ("", "a[3]"), ("", "b[1]"), ("", "b[0]"), None, None])

    def test_min_max_load_bounds_and_separate_charges(self):
        axes = {BUFFER: dict(slew=[5, 320], cap=[1, 3])}
        view = dict(max_capacitance=2.9, area=2,
                    tables=[([5, 320], [1, 2, 3], [[5, 10, 12], [5, 15, 22]])])
        lib = {(BUFFER, "Y"): view, **{(i, "Y"): {"area": 1} for i in INVERTERS}}
        self.assertEqual(bounds(BUFFER, dict(min=[1, 1], max=[2, 2.5]), lib, axes), [5, 22])
        for low, high in ((0.9, 2.5), (1, 2.91)):
            self.assertIsNone(bounds(BUFFER, dict(min=[low, 1], max=[2, high]), lib, axes))
        area = dict(logic=dict(area_um2=3), bank_um2=2, buffers_um2=1, combined_um2=6)
        ledger = charge(area, [1], {2, 4}, lib)
        self.assertEqual(ledger["combined_um2"], 12)
        self.assertEqual(area["combined_um2"], 6)

    def test_receipt_separates_power_outputs(self):
        save(self.path / "summary.json", dict(banks={"s": 1}))
        for name in timing_files(self.path):
            (self.path / name).touch()
        save(self.path / "sta.json", receipt(self.path))
        token = baseline(self.path, None)
        (self.path / "power.rpt").write_text("unrelated")
        self.assertEqual(token, baseline(self.path, token))
        (self.path / "ddr_rise_max.rpt").write_text("changed")
        for expected in (None, token):
            with self.assertRaises(ValueError):
                baseline(self.path, expected)


if __name__ == "__main__":
    unittest.main()

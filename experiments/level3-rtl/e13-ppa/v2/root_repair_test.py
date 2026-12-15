"""Structural tests. No physical tools or local timing runs."""
import gzip
import hashlib
from pathlib import Path
import tempfile
import unittest

from root_repair import BUFFER
from root_repair_graph import TOP, MARK, INVERTERS, expand, isolate, trace


class RootRepairTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.graph = Path(folder.name) / "source.v.gz"
        self.out = self.graph.with_name("output.v")

    def store(self, source):
        raw = source.encode()
        self.graph.write_bytes(gzip.compress(raw))
        self.digest = hashlib.sha256(raw).hexdigest()

    def test_alias_and_reversal(self):
        self.store(f"""module {TOP}(clk);
  input clk;
  wire [2:0] bus;
  INVx1_ASAP7_75t_R _1_ (
    .A(internal),
    .Y(\\flag.x )
  );
  assign bus[2:0] = {{ \\flag.x , \\flag.x , \\flag.x }};
  \\receiver${TOP}.leaf  leaf (
    .i(bus)
  );
endmodule
module \\receiver${TOP}.leaf (i);
  input [2:0] i;
  NAND3xp33_ASAP7_75t_R _2_ (
    .A(i[0]),
    .B(i[1]),
    .C(i[2]),
    .Y(y)
  );
endmodule
""")
        refs = {("leaf", "_2_", "B"): ["slew"], ("", "_1_", "Y"): ["capacitance"]}
        groups, _ = trace(self.graph, self.digest, refs)
        self.assertEqual(len(groups), 1)
        _, blocked, evidence, pins = groups[0]
        self.assertFalse(blocked)
        self.assertEqual(len(evidence), 2)
        self.assertEqual(len(pins), 4)
        driver, = [p for p in pins if p[3] == "Y"]
        self.assertEqual(driver[4], "\\flag.x ")
        for buffer in (BUFFER, "BUFx8_ASAP7_75t_R"):
            receipt = isolate(self.graph, self.out, self.digest, [driver], buffer)
            patched = self.out.read_bytes()
            self.assertEqual(hashlib.sha256(patched).hexdigest(), receipt["netlist_sha256"])
            self.assertEqual(receipt["collapsed_sha256"], self.digest)
            self.assertEqual(patched.count(buffer.encode()), 1)
            expected = ("  INVx1_ASAP7_75t_R _1_ (\n    .A(internal),\n    .Y(__ob4_root_iso_0_n)\n  );\n"
                        f"  {buffer} __ob4_root_iso_0 (\n    .A(__ob4_root_iso_0_n),\n    .Y(\\flag.x )\n  );")
            self.assertIn(expected.encode(), patched)
            self.out.unlink()
        with self.assertRaises(ValueError):
            isolate(self.graph, self.out, self.digest, [(*driver[:4], "wrong")], BUFFER)

    def test_escaped_bit(self):
        self.assertNotEqual(expand("", "\\x [3]", {}), expand("", "\\x[3] ", {}))

    def test_ddr_guard(self):
        header = f"module {TOP}(ddr_bytes_i);\n  input [63:0] ddr_bytes_i;\n  wire [63:0] ddr_bytes_i;\n"
        leaves = ""
        for core in range(2):
            name = f"gen_core[{core}].core"
            kind = f"\\core${TOP}.{name}"
            header += f"  {kind}  \\{name}  (\n    .ddr_bytes_i(ddr_bytes_i)\n  );\n"
            leaves += f"module {kind} (ddr_bytes_i);\n  input [63:0] ddr_bytes_i;\n"
            for bit in range(64):
                leaves += (f"  DFFHQNx1_ASAP7_75t_R _{bit}_ (\n"
                           f"    .CLK(clk),\n    .D(ddr_bytes_i[{bit}]),\n    .QN(q[{bit}])\n  );\n")
            leaves += "endmodule\n"
        self.store(header + "endmodule\n" + leaves)
        _, direct = trace(self.graph, self.digest, {}, True)
        self.assertEqual(len(direct), 64)
        isolate(self.graph, self.out, self.digest, [], BUFFER, True)
        patched = self.out.read_bytes()
        self.assertEqual(INVERTERS, ("INVxp67_ASAP7_75t_R", "INVx1_ASAP7_75t_R"))
        for kind in INVERTERS:
            self.assertEqual(patched.count(kind.encode()), 64)
        for bit in range(64):
            chain = (f"  INVxp67_ASAP7_75t_R __ob4_root_iso_ddr{bit}a (\n"
                     f"    .A(ddr_bytes_i[{bit}]),\n    .Y(__ob4_root_iso_inverted[{bit}])\n  );\n"
                     f"  INVx1_ASAP7_75t_R __ob4_root_iso_ddr{bit}b (\n"
                     f"    .A(__ob4_root_iso_inverted[{bit}]),\n    .Y(__ob4_root_iso_held[{bit}])\n  );")
            self.assertEqual(patched.count(chain.encode()), 1)
        self.assertEqual(patched.count(b".ddr_bytes_i(" + MARK + b"held)"), 2)
        self.assertNotIn(b".ddr_bytes_i(ddr_bytes_i)", patched)

        rogue = "  INVx1_ASAP7_75t_R _90_ (\n    .A(ddr_bytes_i[17]),\n    .Y(leak)\n  );\n"
        cases = [rogue, rogue.replace("[17]", "[17:17]"), rogue.replace("ddr_bytes_i[17]", "{ ddr_bytes_i[17] }"),
                 rogue.replace("_90_", "\\extra.sink "), rogue.replace("INVx1_ASAP7_75t_R", "OB4RAM_smem"),
                 "  OB4RAM_smem ram (\n    .we(ddr_bytes_i[17])\n  );\n",
                 "  OB4RAM_smem ram (\n    .ddr_bytes_i(ddr_bytes_i)\n  );\n",
                 "  unknown gate (.we(ddr_bytes_i[17]));\n",
                 "  unknown gate (\n    .ddr_bytes_i(ddr_bytes_i)\n  );\n",
                 "  assign leak = ~ddr_bytes_i[17];\n"]
        for index, extra in enumerate(cases):
            for scope in ("top", "core"):
                with self.subTest(sink=index, scope=scope):
                    if scope == "top":
                        self.store(header + extra + "endmodule\n" + leaves)
                    else:
                        self.store(header + "endmodule\n" + leaves.replace("endmodule\n", extra + "endmodule\n", 1))
                    with self.assertRaisesRegex(ValueError, "Unexpected DDR receiver"):
                        trace(self.graph, self.digest, {}, True)


if __name__ == "__main__":
    unittest.main()

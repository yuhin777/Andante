"""Synthetic graphs for the standalone K selection option. No EDA tools required."""
from pathlib import Path
import unittest

import flow
import key_select as ks


def cell(kind, inst, **pins):
    body = ",\n".join(f"    .{pin}({net})" for pin, net in pins.items())
    return f"  {kind} {inst} (\n{body}\n  );\n"


def branch(name, signal):
    middle = "__ob4_fanout_n" + name
    prefix = "__ob4_fanout_b" + name
    text = f"  wire {middle};\n"
    text += cell(ks.BUF, prefix, A=signal, Y=middle)
    for i in range(2):
        text += cell(ks.BUF, f"{prefix}_{i}", A=middle, Y=f"out_{name}_{i}")
    return text


def design(extra=""):
    text = "// synthetic\n"
    for i in range(4):
        text += f"module \\openbpu4_cim_d32${ks.TOP}.slice{i} (scan_i, key_sel_i);\n"
        text += cell("NAND2xp33_ASAP7_75t_R", "decode", A="scan_i", B="key_sel_i", Y="select_n")
        text += branch("ctrl", "select_n") + branch("native", "scan_i")
        text += cell("NOR2xp33_ASAP7_75t_R", "mux", A="key_sel_i", B="odd_q", Y="data")
        text += branch("data", "data") + extra + "endmodule\n"
    text += f"module {ks.TOP}(clk);\n"
    for lane in ("low", "high"):
        text += cell(ks.LOAD, "driver_" + lane, A="s", B="t", C="u", Y=lane)
        text += cell("lane", lane + "_lane", load_key_i=lane)
    return text + cell(ks.BUF, "scale", A="high", Y="scale_en") + "endmodule\n"


class KeySelect(unittest.TestCase):
    def test_two_inversions_only_on_select(self):
        source = design()
        changed, edits = ks.transform(source)
        self.assertEqual(len(edits), 13)
        self.assertEqual(changed.count(ks.ROOT), 4)
        self.assertEqual(changed.count(ks.LEAF), 8)
        for name in ("native", "data"):
            self.assertEqual(changed.count(branch(name, "scan_i" if name == "native" else name)), 4)
        self.assertIn(ks.DRIVER + " driver_high ", changed)
        self.assertIn(ks.LOAD + " driver_low ", changed)
        self.assertEqual(changed.replace(ks.DRIVER, ks.LOAD).replace(ks.ROOT, ks.BUF)
                         .replace(ks.LEAF, ks.BUF), source)

    def test_shared_midpoint_rejected(self):
        for extra in ("  assign tap = __ob4_fanout_nctrl;\n",
                      cell("other", "tap", data_i="__ob4_fanout_nctrl"),
                      cell("DFFHQNx1_ASAP7_75t_R", "ff", CLK="clk", D="__ob4_fanout_nctrl", QN="q")):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "Non-private"):
                ks.transform(design(extra))

    def test_missing_driver_or_slice_rejected(self):
        for text in (design().replace(".A(high)", ".A(low)").replace(".Y(low)", ".Y(no_low)"),
                     design().replace("openbpu4_cim_d32", "other", 1)):
            with self.assertRaises(ValueError):
                ks.transform(text)

    def test_scope(self):
        for target, buffered in (("score", False), ("engine", True)):
            with self.assertRaisesRegex(ValueError, "buffered score"):
                flow.stage(Path("."), target, "andante", None, None, "nominal", 3333, buffered,
                           tune_keys=True)

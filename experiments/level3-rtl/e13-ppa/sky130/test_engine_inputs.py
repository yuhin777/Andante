"""Check the standalone physical fanout transform without an EDA install."""

from pathlib import Path
import tempfile
import unittest

import engine_inputs as ei


def module(packed):
    stem = "packed_candidates" if packed else "sky130_bank"
    choice = "pair" if packed else "bank"
    header = f"module \\ob4_{stem}$openbpu4_fold_engine.selector.g_{choice}[0].ram (clk, wd);\n"
    if packed:
        header += "  sky130_fd_sc_hd__clkinv_1 inv (\n    .A(lane),\n    .Y(_123_[0])\n  );\n"
        header += "  sky130_fd_sc_hd__a21oi_1 d (\n    .A2(lane),\n    .Y(a)\n  );\n"
    half = "13'b0000000000000, wd"
    mask = ["1'b0"] + ["lane"] * 7 + ["1'b0"] + ["_123_[0]"] * 7
    for row in range(3):
        header += (
            f"  sky130_sram_1rw1r_{128 if packed else 64}x256_8 ram{row} (\n"
            f"    .addr0({'addr' if packed else 'wa'}[7:0]),\n"
            f"    .addr1({'addr' if packed else 'ra'}[7:0]),\n"
            f"    .din0({{ {', '.join([half] * (2 if packed else 1))} }}),\n"
            f"    .wmask0({{ {', '.join(mask) if packed else 'mask'} }})\n  );\n"
        )
    return header + "endmodule\n"


class EngineInputsTest(unittest.TestCase):
    def test_both_bankings(self):
        for packed in (True, False):
            for data in (True, False):
                src = module(packed)
                result, count = ei.convert(src, packed, data)
                self.assertEqual(ei.collapse(result), src)
                self.assertEqual(count, 7 * packed + (59 if packed else 67) * data)

    def test_key_and_bus_order(self):
        key = "  sky130_sram_1rw1r_80x64_8 column (\n    .addr1({ rslot, ra }),\n  );\n"
        src = "module RAM();\n" + key * 7 + "endmodule\n"
        result = ei.key_loads(src)
        self.assertEqual(ei.collapse(result), src)
        with self.assertRaises(ValueError):
            ei.collapse(result.replace(".A(ra[4])", ".A(ra[3])"))
        with self.assertRaises(ValueError):
            ei.key_loads(src.replace("rslot, ra", "rslot, wa", 1))

    def test_mask_polarity_and_drivers(self):
        src = module(True)
        with self.assertRaises(ValueError):
            ei.convert(src.replace("lane, lane", "lane, _123_[0]", 1), True, True)
        result, _ = ei.convert(src, True, True)
        with self.assertRaises(ValueError):
            ei.collapse(result.replace(ei.CELL, "unknown", 1))

    def test_scope_and_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "in.v", Path(tmp) / "out.v"
            source.write_text(module(True))
            with self.assertRaises(ValueError):
                ei.run(source, output, True)
            source.write_text(
                "".join(module(True).replace("g_pair[0]", f"g_pair[{i}]") for i in range(4))
            )
            self.assertEqual(ei.run(source, output, True)["count"], 264)
            with self.assertRaises(FileExistsError):
                ei.run(source, output, True)


if __name__ == "__main__":
    unittest.main()

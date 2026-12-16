"""Offline fixtures for electrical discovery and the DDR size-bus census."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from repair_checks import ddr, observations


def path(start, end, mode, rows, slack):
    status = "VIOLATED" if slack < 0 else "MET"
    return f"""Startpoint: {start} (input port clocked by core)
Endpoint: {end}
          (rising edge-triggered flip-flop clocked by core)
Path Group: core
Path Type: {mode}

Fanout Cap Slew Delay Time Description
---------------------------------------
{rows}
                1.0 data arrival time
                3.0 data required time
            {slack} slack ({status})

"""


def bus_path(bit, scope, edge, mode, inst=None, slack=2.0):
    start = f"ddr_bytes_i[{bit}]"
    stop = f"{scope}/{inst or f'stage_{bit}'}"
    direction = "^" if edge == "rise" else "v"
    rows = f"""  2 1.2 15.0 0.0 0.0 {direction} {start} (in)
        15.0 0.0 0.0 {direction} {stop}/D (DFFHQNx1_ASAP7_75t_R)"""
    return path(start, stop, mode, rows, slack)


class Reports(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def bus(self, fault=False):
        for edge in ("rise", "fall"):
            for mode in ("min", "max"):
                rows = []
                for bit in range(64):
                    for scope in ("socket/left", "package.right"):
                        bad = fault and edge == "fall" and scope == "socket/left"
                        slack = -0.2 if bad and bit == (9 if mode == "min" else 22) else 2.0
                        rows.append(bus_path(bit, scope, edge, mode, slack=slack))
                # File ordering need not match the order of another path query.
                if mode == "min":
                    rows.reverse()
                (self.root / f"ddr_{edge}_{mode}.rpt").write_text("".join(rows))

    def test_renamed_scopes_and_failing_bits(self):
        self.bus(fault=True)
        receivers, failed, summary = ddr(self.root)
        self.assertEqual(receivers[9], {("socket.left", "stage_9"), ("package.right", "stage_9")})
        self.assertEqual(failed, {9})
        self.assertEqual(summary["fall_max"]["violations"], 1)
        self.assertEqual(summary["fall_min"]["min_slack_ps"], -0.2)
        self.assertTrue(all(item["paths"] == 128 for item in summary.values()))
        json.dumps(summary, allow_nan=False)
        self.bus()
        self.assertEqual(ddr(self.root)[1], set())

    def test_ddr_rejects_inconsistent_queries(self):
        self.bus()
        report = self.root / "ddr_rise_min.rpt"
        correct = report.read_text()
        entry = bus_path(4, "package.right", "rise", "min")
        changes = [
            "", entry + entry, entry.replace("stage_4", "stage_5"),
            entry.replace("stage_4", "renamed"),
            entry.replace("package.right", "unrelated"),
            entry.replace("ddr_bytes_i[4]", "ddr_bytes_i[64]"),
            entry.replace("ddr_bytes_i[4]", "other_i[4]"),
            entry.replace("/D ", "/CLK "), entry.replace(" ^ ", " v "),
            entry.replace("DFFHQNx1", "OTHER"), entry.replace("Type: min", "Type: max"),
            entry.replace("slack (MET)", "slack (VIOLATED)"),
            entry.replace("2.0 slack", "nan slack"), entry.replace("data required time", ""),
        ]
        self.assertIn(entry, correct)
        for bad in changes:
            with self.subTest(change=bad):
                report.write_text(correct.replace(entry, bad))
                with self.assertRaises(ValueError):
                    ddr(self.root)
        report.write_text("No paths found.\n")
        with self.assertRaises(ValueError):
            ddr(self.root)

    def test_electrical_and_visible_arcs(self):
        axes = {"BUF": {"slew": [2, 8], "cap": [3, 7]}}
        (self.root / "violations.rpt").write_text(
            "max slew\nPin Limit Slew Slack\n---\n"
            "tile/sub/g/A 8.0 9.0 -1.0 (VIOLATED)\n"
            "max capacitance\nout/Y 7.0 10.0 -3.0 (VIOLATED)\n")
        (self.root / "stress.rpt").write_text("unrelated diagnostic\n")
        (self.root / "iram_smem_min.rpt").write_text("No paths found.\n")
        rows = """   9.0 0.0 0.0 ^ ram/clk (OB4RAM_example)
  3 1.0 9.0 4.0 4.0 ^ ram/rd[1] (OB4RAM_example)
        9.0 0.0 4.0 ^ tile/sub/g/A (BUF)
  3 9.0 8.0 4.0 8.0 ^ tile/sub/g/Y (BUF)
        8.0 0.0 8.0 ^ out/A (BUF)
  1 1.0 2.0 3.0 11.0 ^ out/Y (BUF)
        2.0 0.0 11.0 ^ q/D (DFFHQNx1_ASAP7_75t_R)"""
        for mode in ("min", "max"):
            (self.root / f"from_ram_{mode}.rpt").write_text(path("ram", "q", mode, rows, 2.0))
        refs, high = observations(self.root, axes)
        self.assertEqual(len(high), 4)
        self.assertEqual([entry["kind"] for entry in refs["tile.sub", "g", "A"]],
                         ["slew", "high_slew", "high_slew"])
        self.assertEqual(len(refs["tile.sub", "g", "Y"]), 2)
        self.assertEqual(refs["", "out", "Y"],
                         [dict(pin="out/Y", kind="capacitance", value=10.0, limit=7.0)])
        self.assertEqual(high[1], dict(report="from_ram_max.rpt", mode="max", cell="BUF",
                                      pin="tile/sub/g/Y", quantity="cap", value=9.0,
                                      bounds=[3, 7], side="high"))
        with self.assertRaises(ValueError):
            observations(self.root, {})
        (self.root / "from_ram_min.rpt").write_text(
            path("ram", "q", "min", rows.replace("tile/sub/g/A", "wrong/A"), 1.0))
        with self.assertRaises(ValueError):
            observations(self.root, axes)

    def test_rejects_truncated_violations(self):
        report = self.root / "violations.rpt"
        for content in ("max slew\ninstance/A 1.0\n", "max slew\nsignal 1.0 2.0 -1.0 (VIOLATED)\n",
                        "gate/A 1.0 2.0 -1.0 (VIOLATED)\n"):
            report.write_text(content)
            with self.assertRaises(ValueError):
                observations(self.root, {})
        report.write_text("")
        self.assertEqual(observations(self.root, {}), ({}, []))


if __name__ == "__main__":
    unittest.main()

"""Synthetic receiver and memory checks for the E13 physical ledger."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import ledger


class LedgerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "events.tsv"
        self.terms = defaultdict(lambda: defaultdict(float))

    def test_clock_and_switching(self):
        # Two edges on each clock per interval. The SRAM data load has two drivers.
        inventory = {
            ("STD", ledger.DFF, "CLK"): (1, 2.0),
            ("STD", ledger.DFF, "D"): (1, 0.5),
            ("RAM", "l2tag", "clk"): (1, 1.0),
            ("RAM", "l2tag", "wd"): (3, 1.0),
            ("OUT", "result", "0"): (1, ledger.OUTPUT_FF),
        }
        rows = [
            "kind receiver pin source pins tc high",
            f"STD {ledger.DFF} CLK CLK 1 8 -1",
            f"STD {ledger.DFF} D PI 1 2 2",
            "RAM l2tag clk CLK 1 8 -1",
            "RAM l2tag wd digital 2 4 4",
            "RAM l2tag wd tie 1 0 4",
            "OUT result 0 RAM 1 1 1",
        ]

        def read(lines):
            self.path.write_text("\n".join(s.replace(" ", "\t") for s in lines))
            return ledger._receiver_costs(self.path, inventory, 4, self.terms)

        data, clock, _ = read(rows)
        unit = 0.5 * 0.70**2 * 1e-9
        self.assertAlmostEqual(data / unit, 1)
        self.assertAlmostEqual(clock / unit, 16)
        self.assertAlmostEqual(self.terms["l2"]["ram_clock_pins"] / unit, 8)
        self.assertAlmostEqual(self.terms["l2"]["ram_inputs"] / unit, 4)
        self.assertAlmostEqual(self.terms["cluster_outputs"]["output_loads"] / unit, 3.898)
        for bad in [rows[:-1], rows + rows[-1:], [s.replace("8 -1", "4 -1") for s in rows],
                    [s.replace("tie 1 0", "tie 1 1") for s in rows]]:
            with self.assertRaises(AssertionError):
                read(bad)

    def test_masked_write_and_exclusions(self):
        # The read model includes three scorer wires and one delivery load.
        model = {"specs": ledger.memory.specs(), "costs": {}}
        for role in ("query", "l2tag", "iram"):
            width = model["specs"][role]["width"]
            read = dict(array=8, delivery_wire=2)
            if role == "query":
                read.update(array=5, key_wire=1, partial_wire=1, quad_wire=1)
            view = dict(role=role, read_pj=10, write_pj=width + 1, write_bits=width,
                        write_fixed_pj=1, write_per_bit_pj=1, leakage_uw=2,
                        events=dict(read=dict(components_pj=read),
                                    write=dict(components_pj=dict(array=width + 1))))
            model["costs"][role] = {"nominal": view}
        depth = model["specs"]["iram"]["words"]
        events = f"iram 1 {depth} {64 * depth} 0\nquery 2 0 0 0\nl2tag 0 1 49 0\n"
        counts = dict(iram=1, query=1, l2tag=1)
        pins = Counter({("iram", "re"): 1, ("iram", "we"): depth,
                        ("query", "re"): 2, ("l2tag", "we"): 1})

        def bill(text, preloads, enables):
            self.path.write_text(text)
            ledger._storage(self.path, model, counts, depth + 1, preloads, enables, self.terms)

        bill(events, 1, pins)
        self.assertAlmostEqual(self.terms["fold_scorer"]["ram_read"] * 1e6, 2 * 5)
        self.assertAlmostEqual(self.terms["l2"]["ram_write"] * 1e6, 1 + 49)
        self.assertAlmostEqual(self.terms["iram"]["ram_read"] * 1e6, 10 - 2)
        self.assertAlmostEqual(self.terms["iram"]["ram_leakage"] * 1e12,
                               2 * (depth + 1) * ledger.PERIOD_PS)
        with self.assertRaises(ValueError):
            bill(events.replace("49", "48"), 1, pins)
        with self.assertRaises(AssertionError):
            bill(events, 1, Counter())
        with self.assertRaises(AssertionError):
            bill(events, 0, pins)
        idle = f"iram {depth + 1} 0 0 0\nquery 0 0 0 0\nl2tag 0 0 0 0\n"
        bill(idle, 0, Counter({("iram", "re"): depth + 1}))

    def test_disjoint_standard_cells(self):
        scope = "cache$openbpu4_cluster_top.u_l2_cache"
        parent = "openbpu4_cluster_top"
        rows = [dict(scope=name, kind="ff", cells=n, internal_uJ=1, input_switch_uJ=2,
                     leakage_uJ=3, sta_output_switch_uJ=100) for name, n in [(scope, 2), (parent, 1)]]
        coverage = [dict(begin=0, end=4, annotations=10, coverage="a" * 64, targets=3)]
        price = dict(counts={ledger.DFF: 3}, scopes=rows, totals=dict(cells=3), coverage=coverage)
        summary = dict(logic=dict(flops=3, hierarchy=[parent, scope]))
        ledger._standard(price, summary, 12.0, self.terms)
        self.assertEqual(dict(self.terms["l2"]),
                         dict(cell_internal=1, cell_input=2, cell_leakage=3, ff_clock_pins=8))
        self.assertEqual(sum(self.terms["cluster_shell"].values()), 10)
        rows.append(rows[0])
        with self.assertRaises(AssertionError):
            ledger._standard(price, summary, 12.0, self.terms)

    def test_physical_owners(self):
        core = "cell$openbpu4_cluster_top.gen_core[1].core"
        base = core + ".u_async_subsystem_top."
        self.assertEqual(ledger.owner(core + ".u_simt_core.fpu"), "simt")
        self.assertEqual(ledger.owner(base + "u_tensor.g_vector.vector"), "vector")
        self.assertEqual(ledger.owner(base + "u_tensor.tmem"), "tmem")
        self.assertEqual(ledger.owner(base + "gen_fold.engine.scorer.g_lane[0]"), "fold_scorer")
        self.assertEqual(ledger.owner(base + "gen_fold.engine.selector"), "fold_selector")


if __name__ == "__main__":
    unittest.main()

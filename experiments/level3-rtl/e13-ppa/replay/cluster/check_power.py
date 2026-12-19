"""Small synthetic regressions for continuous replay receipts and signed energy accounting."""

from copy import deepcopy
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from actb import READY_PERIOD, TOP, check_idle, check_map, graph_info, technology
from check_markers import fixture
from compare import check_windows, compare, write
from windows import definition


def example(arm, label, inputs):
    ledgers = {}
    for phase, n, (ms, simt, leakage, router) in zip(
        ("pair", "stage", "idle"), (2, 1, 0), inputs, strict=True
    ):
        terms = dict(cell_internal=simt - leakage, cell_leakage=leakage, cell_input=router)
        owners = dict(simt=simt, router=router)
        by_owner = dict(simt=dict(cell_internal=simt - leakage, cell_leakage=leakage),
                        router=dict(cell_input=router))
        ledgers[phase] = dict(arm=arm, window=phase, time_ms=ms, steps=ms * 10, requests=n,
                              owners_uJ=owners, owner_terms_uJ=by_owner, terms_uJ=terms,
                              total_uJ=simt + router, total_mW=(simt + router) / ms, pricing={})
    return dict(windows=dict(label=label, control={"input": "same"}), ledgers=ledgers)


class PowerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.arms = dict(
            native=example("native", "nativeB", [(6, 32, 2, 4), (2, 16, 2, 2), (2, 4, 1, 2)]),
            andante=example("andante", "mixed", [(4, 18, 1, 2), (1, 3, 1, 0), (3, 9, 1, 3)]),
        )

    def test_signed_energy(self):
        result = compare(self.arms)
        rows = {(r["arm"], r["window"]): r for r in result["systems"]}
        n, a = rows["native", "pair"], rows["andante", "pair"]
        self.assertEqual((n["total_uJ_req"], n["active_uJ_req"], n["idle_mW"]), (18, 9, 3))
        self.assertEqual((a["total_uJ_req"], a["active_uJ_req"], a["idle_mW"]), (10, 2, 4))
        self.assertAlmostEqual(n["delta_leakage_mW"], -1 / 6)
        self.assertAlmostEqual(n["delta_dynamic_mW"] + n["delta_leakage_mW"], n["active_mW"])
        self.assertEqual(n["active_req_J"], 1e6 / 9)
        stage = rows["native", "stage"]
        self.assertEqual((stage["active_uJ_req"], stage["launch"]), (12, "nativeB"))
        self.assertEqual(rows["andante", "stage"]["active_uJ_req"], -1)
        self.assertIsNone(rows["andante", "stage"]["active_req_J"])
        router = next(r for r in result["modules"] if r["arm"] == "native"
                      and r["window"] == "pair" and r["unit"] == "router")
        self.assertEqual(router["active_uJ"], -2)
        pair = next(r for r in result["savings"] if r["window"] == "pair" and r["unit"] == "cluster")
        self.assertEqual(pair["active_efficiency_ratio"], 4.5)
        self.assertEqual(pair["total_saved_uJ_req"], 8)
        self.assertEqual(pair["active_saved_uJ_req"], 7)
        self.assertEqual(pair["duration_uJ_req"], 3.5)
        self.assertEqual(pair["baseline_power_effect_uJ_req"], -2.5)

    def test_output_and_incompatible_prices(self):
        dest = self.path / "output"
        write(dest, self.arms)
        with (dest / "systems.csv").open() as f:
            self.assertEqual({r["basis"] for r in csv.DictReader(f)},
                             {"pair_measurement", "steady_estimate"})
        with self.assertRaises(FileExistsError):
            write(dest, self.arms)
        self.arms["native"]["windows"]["control"]["input"] = "other"
        with self.assertRaisesRegex(ValueError, "different capture"):
            compare(self.arms)
        self.arms["native"]["windows"]["control"]["input"] = "same"
        self.arms["native"]["ledgers"]["idle"]["pricing"] = {"different": True}
        with self.assertRaisesRegex(ValueError, "incompatible pricing"):
            compare(self.arms)

    def test_stage_and_parent_binding(self):
        fixture(self.path, "O")
        w = definition(self.path)
        common = dict(trace_sha256=w["trace_sha256"], graph="g", netlist="n", state_nets=10,
                      flops=1, comb=1, banks=2)
        receipts = dict(pair=dict(common, steps=w["total_steps"], observations=1, tc_sha256="p"),
                        stage=dict(common, steps=w["steps"], parent_tc="p", label="mixed",
                                   segment=[w["first"], w["limit"]]),
                        idle=dict(common, parent_steps=w["total_steps"], parent_tc="p"))
        check_windows("andante", w, receipts)
        for phase, field, value in [("stage", "segment", [w["first"] + 1, w["limit"] + 1]),
                                    ("stage", "label", "nativeB"), ("stage", "graph", "other"),
                                    ("idle", "parent_tc", "other"), ("idle", "trace_sha256", "other")]:
            bad = deepcopy(receipts)
            bad[phase][field] = value
            with self.assertRaises(ValueError):
                check_windows("andante", w, bad)

    def test_parked_evidence(self):
        path = self.path / "stability.tsv"
        header = ("block start limit steps nets toggling transitions high ff_transitions "
                  "bank_reads bank_writes qualified_end_bits status_checks pending_end").split()
        rows = []
        start = 10
        for i, steps in enumerate([1] + [READY_PERIOD] * 3):
            rows.append([i, start, start + steps, steps, 5000, 3, steps, steps, int(i == 0),
                         2 * steps, 0, 3475, steps, 0])
            start += steps

        def validate(blocks):
            with path.open("w", newline="") as f:
                csv.writer(f, delimiter="\t").writerows([header, *blocks])
            check_idle(path, 10, 1, READY_PERIOD, 5000)

        validate(rows)
        for field in ("start", "transitions", "high", "ff_transitions", "bank_reads",
                      "bank_writes", "status_checks", "pending_end"):
            bad = deepcopy(rows)
            bad[2][header.index(field)] += 1
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(rows[:-1])

    def test_graph_census(self):
        graph = self.path / "graph.txt"
        graph.write_text("1000 975 4214 1 3 1\n")
        counts = self.path / "graph.txt.counts"
        counts.write_text("FF 1\nOB4RAM_iram 1\nBUFx4_ASAP7_75t_R 2\nINV 1\n")
        summary = dict(logic=dict(flops=1, cell_counts=dict(FF=1, OB4RAM_iram=1)),
                       banks=dict(iram=1), buffers=2, repair_cells=dict(INV=1), netlist_sha256="n")
        self.assertEqual(graph_info(graph, summary)["comb"], 3)
        summary["buffers"] += 1
        with self.assertRaisesRegex(ValueError, "inventory"):
            graph_info(graph, summary)

    def test_map_conditions(self):
        inputs, build, model, repair = (self.path / name for name in
                                        ("inputs.json", "build.json", "banks.json", "repair.json"))
        technology.save(model, {})
        technology.save(repair, {})
        summary = dict(repair_sha256=technology.digest(repair), banks=dict(l2tag=1),
                       bank_service_over_period=False)

        def validate(period):
            technology.save(build, dict(target="cluster", top=TOP, arm="native", buffered=True,
                                        case="nominal", period_ps=period, banks=summary["banks"]))
            technology.save(inputs, {"build.json": technology.digest(build),
                                     "bound/banks.json": technology.digest(model)})
            summary["inputs_sha256"] = technology.digest(inputs)
            check_map("native", summary, inputs, model, repair)

        validate(3333)
        with self.assertRaisesRegex(ValueError, "map configuration"):
            validate(5000)
        technology.save(repair, {"changed": True})
        with self.assertRaisesRegex(ValueError, "map input digest"):
            validate(3333)


if __name__ == "__main__":
    unittest.main()

"""Synthetic event and arithmetic tests for the 48 Ki length check."""

import json
from pathlib import Path
import tempfile
import unittest

import interval
import matrix
from test_timing import write_synthetic_run
import timing


def traces(root, suite):
    for name, spec in matrix.selected(suite):
        args = spec.split()
        rows = int(args[args.index("--rows") + 1])
        write_synthetic_run(root, name, mode=args[0], rows=rows, history=49152,
                            serial="--serial" in args, launch_cycles=50000)
    (root / "build.json").write_text(json.dumps(dict(
        inputs={}, fixture="oracle", executables={"c2i0": "c2i0", "c2i1": "c2i1"})))
    return timing.analyze(root)


class IntervalTests(unittest.TestCase):
    def test_latency_has_no_interior_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = traces(Path(tmp), "balance")
        obs = interval.report(data)["observed_4"]
        self.assertEqual(set(obs), {"launch", "sparse", "stage_model"})
        model = obs["stage_model"]
        self.assertEqual(model["row_clocks"]["peak_dot"], 12288 * 64)
        for limits in model["ideal_overlap"].values():
            self.assertEqual(set(limits), {"launch"})

    def test_attainment_uses_matching_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = traces(Path(tmp), "interval")
        obs = interval.report(data)["observed_8"]
        model = obs["stage_model"]
        i, a = (model["row_clocks"][k] for k in ("serial_scan", "serial_attention"))
        limits = model["ideal_overlap"]["serial_service"]
        for key, clocks in (("launch", i + 3 * max(i, a) + a), ("interval", max(i, a))):
            self.assertEqual(limits[key]["clocks"], clocks)
            self.assertEqual(limits[key]["speedup"], obs[key]["B"] / clocks)
            self.assertEqual(limits[key]["attainment"], clocks / obs[key]["X"])

    def test_interval_without_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = traces(Path(tmp), "interval")
        result = interval.report(data)
        self.assertEqual(set(result), {"observed_8", "forecast_32"})
        for arm in "BSX":
            observed = result["observed_8"]
            self.assertEqual([len(h["interior"]) for h in observed["harts"][arm]], [1, 1])
            self.assertEqual(result["forecast_32"]["launch"][arm],
                             observed["launch"][arm] + 12 * observed["interval"][arm])

    def test_edges_and_critical_hart_change(self):
        # Hart 0 determines the eight-row endpoint. Hart 1 has the slower interval.
        def data(offset, first, interior, last):
            gaps = [first, interior, last]
            start = 10 + offset + 30
            rows = [dict(attention_start=start, attention_done=start+2)]
            for gap in gaps:
                start += gap
                rows.append(dict(attention_start=start, attention_done=start+2, gap=gap))
            return dict(first_dot=10+offset, fill=30, drain=8, sparse=38+sum(gaps), rows=rows)

        run = dict(meta=dict(mode="native", rows=8), first=10, launch=258, sparse=248,
                   harts=[data(0, 100, 10, 100), data(5, 20, 25, 30)])
        anchor = interval.observe(dict.fromkeys("BSX", run), 8)
        self.assertEqual(anchor["interval"]["B"], 25)
        prediction = interval.forecast(anchor)
        self.assertEqual(prediction["sparse"]["B"], 5 + 38 + 20 + 13*25 + 30)
        self.assertEqual(prediction["launch"]["B"], prediction["sparse"]["B"] + 10)
        run["harts"][0]["rows"][2]["gap"] += 1
        with self.assertRaisesRegex(ValueError, "ordering"):
            interval.observe(dict.fromkeys("BSX", run), 8)

    def test_long_run_cannot_train_its_own_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = traces(Path(tmp), "interval-check")
        result = interval.report(data)
        self.assertEqual(len(result["observed_32"]["harts"]["X"][0]["interior"]), 13)
        long_x = next(r for r in data["runs"] if r["name"] == "p2q32k48_b1_idx")
        long_x["launch"] += 1000
        changed = interval.report(data)
        self.assertEqual(result["forecast_32"], changed["forecast_32"])
        self.assertNotEqual(result["relative_error_32"]["launch"]["B/X"],
                            changed["relative_error_32"]["launch"]["B/X"])
        long_x["meta"]["sources"] = {"main.S": "different"}
        with self.assertRaisesRegex(ValueError, "different builds"):
            interval.report(data)

    def test_invalid_control_and_missing_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = traces(Path(tmp), "interval")
        run = next(r for r in data["runs"] if r["name"] == "p2q8k48_b1_idx")
        run["meta"]["config"] = "c2i0"
        with self.assertRaisesRegex(ValueError, "simulator"):
            interval.report(data)
        run["meta"]["config"] = "c2i1"
        a, b = run["harts"][0]["rows"][:2]
        for bad in (a["publication"], a["attention_start"]):
            b["scan_events"]["admit"]["first"] = bad
            with self.assertRaisesRegex(ValueError, "lookahead"):
                interval.report(data)
        data["runs"].remove(run)
        with self.assertRaises(ValueError):
            interval.report(data)

"""CPU checks for board gating, finite timestamps, windows and held-out selection."""

import copy
from pathlib import Path
import json
import tempfile
import unittest

from benchmark import ARMS, PROTOCOL, order
import evaluate
import audit_pressure
import remaining
import suite


def example():
    n, warm, short, long = PROTOCOL["pilot"]
    return dict(batch=1, pool=2, verified=True, steady=True, pairs=n, warm_epochs=warm,
                windows=[short, long], rows_per_window=[1024*short, 1024*long],
                finite_rows=1024, rows_after_window=1024, samples=[
                    dict(pair=i, arm=a, t0_us=0, first_qk_us=3, final_us=11,
                         index_to_output_us=8, unmarked_us=10 + int(a == "pipeline"),
                         index_us=5, map_attention_us=3,
                         window_us=[w*(10 if a == "serial" else 8) for w in (short, long)])
                    for i in range(n) for a in order(i)])


class Campaign(unittest.TestCase):
    def test_counter_summary_and_budget_gate(self):
        arms = audit_pressure.pressure.ARMS
        record = dict(arms=list(arms), mode="measure", device=dict(uuid="board"), timing=dict(
            before=dict(uuid="GPU-board"), after=dict(uuid="board"), event_check=True,
            rounds=21, warmups=10, graph_us={
                k: dict(samples=[15 if k.startswith("joint") else 10]*21) for k in arms}))
        info = audit_pressure.timings(record)
        self.assertEqual(info["interference"]["banded"]["paired_95"], [1.5, 1.5])
        record["timing"]["after"]["uuid"] = "other"
        with self.assertRaises(ValueError):
            audit_pressure.timings(record)
        with self.assertRaises(ValueError):
            remaining.estimate(None, dict(phase="pilot", eligible=False, check=True))
        self.assertEqual(remaining.scale("pilot"), 65)
        self.assertEqual(remaining.scale("confirm"), 777)

    def test_stamps_and_order(self):
        row = example()
        stats = evaluate.summarize(row, "pilot")
        self.assertAlmostEqual(stats["serial"]["marker_delta"], .1)
        self.assertEqual(stats["paired_pipeline_over_serial"]["median"], 1.25)
        self.assertEqual(stats["pipeline"]["window_drift"], 0)
        self.assertEqual(stats["pipeline"]["rows_s"], 128000000)
        for patch in (dict(final_us=13), dict(window_us=[50, 49]), dict(pair=1), dict(index_us=50),
                      dict(unmarked_us=float("nan"))):
            bad = copy.deepcopy(row)
            bad["samples"][0].update(patch)
            with self.assertRaises(ValueError):
                evaluate.summarize(bad, "pilot")
        for patch in (dict(pool=1), dict(rows_after_window=0), dict(rows_per_window=[4, 8])):
            with self.assertRaises(ValueError):
                evaluate.summarize({**row, **patch}, "pilot")
        with self.assertRaises(ValueError):
            evaluate.summarize(row, "check")

    def test_lock_control_and_capacity(self):
        models = {m: dict(cells={b: evaluate.summarize(example(), "pilot") for b in (1, 2, 4)})
                  for m in ("csa", "glm")}
        chosen = evaluate.choose(models)
        self.assertEqual(chosen["batch"], 1)
        self.assertEqual(chosen["policies"]["glm"], dict(finite="serial", steady="pipeline"))
        models["csa"]["cells"][4]["pipeline"]["window_drift"] = .031
        self.assertEqual(evaluate.choose(models)["batch"], 4)
        models["glm"]["cells"].pop(4)
        self.assertFalse(evaluate.choose(models)["native_plateau_candidate"])
        self.assertEqual(evaluate.choose(models)["batch"], 2)

    def test_campaign(self):
        uuid = "pinned"
        for phase in suite.PHASES:
            with self.assertRaises(ValueError):
                list(suite.jobs(phase, False, None))
        with self.assertRaises(ValueError):
            list(suite.jobs("pilot", False, uuid, max_b=2))
        with self.assertRaises(ValueError):
            list(suite.jobs("counters", False, uuid, quick=True))
        selection = dict(uuid=uuid, eligible=True,
                         chosen={str(n): dict(batch=b) for n, b in zip(suite.LENGTHS, [1, 8, 32])})
        jobs = list(suite.jobs("confirm", False, uuid, selection))
        self.assertEqual(len(jobs), 9)
        self.assertEqual(jobs[-1][1][-3:], ["--counts", "1", "32"])
        self.assertEqual(jobs[0][1][-2:], ["--counts", "1"])
        for change in ({"eligible": False}, {"uuid": "changed"}):
            with self.assertRaises(ValueError):
                list(suite.jobs("confirm", False, uuid, {**selection, **change}))
        counters = list(suite.jobs("counters", False, uuid))
        self.assertEqual(len(counters), 8)
        self.assertEqual(sum(3 if "--arms" in c else 7 for _, c in counters), 28)

    def test_seal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in suite.FILES:
                (root / name).write_text(name)
            (root / "manifest.json").write_text(json.dumps(suite.inventory(root)))
            suite.validate(root)
            (root / "convert.py").write_text("tamper")
            with self.assertRaises(ValueError):
                suite.validate(root)


if __name__ == "__main__":
    unittest.main()

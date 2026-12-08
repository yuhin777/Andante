"""Synthetic checks for the intervention-only evaluator. No CUDA or experiment files."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import full_validation as f
import hardware
from test_custody import stock


def graphs(cfg):
    template = stock(cfg)
    fused = dict(template[-2], kernel="fused", symbol="fused")
    return template, deepcopy(template[:-3] + [fused, template[-1]])


def inputs(cfg):
    n, q, length = cfg["batch"]*cfg["rows"], cfg["rows"], cfg["context_k"]*1024
    return dict(batch=cfg["batch"], rows=q, length=length, seed=cfg["seed"], design="B1",
                locality=cfg["locality"], candidates={str(i): 512 if i < n-1 else 0 for i in range(n)},
                fallback={str(n-1): int(cfg["path"][-1])},
                addresses=[list(range(b*length//4, b*length//4+512)) for b in range(cfg["batch"]) for _ in range(q)])


class FullValidation(unittest.TestCase):
    def setUp(self):
        self.configs = f.cases()
        self.cfg = next(iter(self.configs.values()))

    def test_closed_inventory(self):
        self.assertEqual(len(self.configs), 32)
        self.assertEqual({x["context_k"] for x in self.configs.values()}, {224, 320})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for tag in self.configs:
                for suffix in (*f.SIDECARS.values(), ".json", ".activity.json"):
                    (root/(tag+suffix)).touch()
            f.inventory(root, self.configs)
            (root/"unrelated.json").touch()
            with self.assertRaises(ValueError):
                f.inventory(root, self.configs)
            (root/"unrelated.json").unlink()
            (root/(tag+".b1.graph.json")).unlink()
            with self.assertRaises(ValueError):
                f.inventory(root, self.configs)

    def test_actual_launch_roster(self):
        for cfg in self.configs.values():
            template, actual = graphs(cfg)
            roster = f.validate_graph(cfg, template, actual)
            self.assertIn("kernel/mapping/fused_map", roster)
            self.assertEqual("kernel/topk/tau_0" in roster, cfg["batch"]*cfg["rows"] > 170)
            self.assertEqual(roster["kernel/indexer/exact_0"], ["exact_finalize"])
        template, actual = graphs(self.cfg)
        for i, change in [(-2, {"gx": 1}), (-1, {"cycles": 1}), (-3, {"threads": 32}), (-2, {"start": 0})]:
            broken = deepcopy(actual)
            broken[i].update(change)
            with self.subTest(i=i, change=change), self.assertRaises(ValueError):
                f.validate_graph(self.cfg, template, broken)

    def test_stock_construction(self):
        from probes.stock_exact import sample_plan
        for cfg in self.configs.values():
            n = cfg["context_k"]*256
            sample, rank = sample_plan(n)
            self.assertEqual((len(sample),rank), (4096,74) if n==57344 else (5120,64))
            self.assertEqual(len(sample),len(set(sample)))
            tied = cfg["path"]=="exact7"
            count = n if tied else rank
            p = dict(initial_candidates=count)
            proof = dict(method="independent_ordered_scores", visible=n, sample_slots=len(sample),
                         sample_rank=rank, scores_sha256="12"*32, threshold=0, initial_candidates=count)
            iv = dict(stock_binary=True, source_sha256=f.SOURCES, kind="zero_last_weight_projection")
            if not tied:
                stress = set(sample)
                iv.update(kind="sampled_history_permutation", swaps=96, destination_ids=sample[:96],
                          source_ids=[i for i in range(256) if i not in stress][:96],
                          history_before_sha256="ab"*32, history_after_sha256="bc"*32)
            d = dict(intervention=iv, candidate_evidence=proof, threshold=0, initial_candidates=count,
                     appended_index_sha256="ac"*32, base_queue=[], queued_rows=1,
                     queued_row=cfg["batch"]*cfg["rows"]-1)
            f.stock_proof(cfg,p,d)
            for change in (dict(initial_candidates=-1),dict(base_queue=[0]),
                           dict(intervention=dict(iv,stock_binary=False)),
                           dict(candidate_evidence=dict(proof,sample_rank=rank-1))):
                with self.assertRaises(ValueError):
                    f.stock_proof(cfg,p,dict(d,**change))
            if not tied:
                iv["source_ids"][0] = n-1
                with self.assertRaises(ValueError):
                    f.stock_proof(cfg,p,d)

    def test_untimed_projection_and_normalized_queue(self):
        d = inputs(self.cfg)
        _, actual = graphs(self.cfg)
        with patch.object(f, "project", return_value=None) as project:
            w = f.workload(self.cfg, d, actual)
            project.assert_called_once_with(actual)
            self.assertEqual(w.fallback, {w.total-1: 4})
            self.assertEqual(len(f.slot_hashes(w)), self.cfg["batch"])
            for change in (dict(duration=1), dict(gemm={}), dict(fallback={"127": 7}),
                           dict(candidates={}), dict(addresses=[]), dict(mode="native")):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    f.workload(self.cfg, dict(d, **change), actual)
            d["candidates"]["127"] = 1
            with self.assertRaises(ValueError):
                f.workload(self.cfg, d, actual)

    def test_seal_precedes_first_label(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db, out = root/"db", root/"report"
            db.write_text(json.dumps(hardware.database()))
            tag = next(iter(self.configs))
            (root/(tag+".json")).write_text("{}")
            opened = []
            read = Path.read_bytes

            def observe(path):
                if path.parent == root and path.suffix == ".json":
                    # The first label is deliberately incomplete. It must
                    # fail only after every prediction has been serialized.
                    raw = read(out/"predictions.json")
                    self.assertEqual(set(json.loads(raw)["records"]), set(self.configs))
                    self.assertEqual((out/"predictions.sha256").read_text().split()[0], f.digest(raw))
                    opened.append(path)
                return read(path)

            with patch.object(f, "inventory"), patch.object(f, "intervention", return_value={}), \
                    patch.object(f, "forecast", return_value={}) as forecast, patch.object(Path, "read_bytes", observe):
                with self.assertRaises((KeyError, FileNotFoundError)):
                    f.study(root, db, out)
                self.assertEqual(forecast.call_count, 32)
            self.assertTrue(opened)
            self.assertFalse((out/"full_validation.json").exists())

    def test_observation_hashes_and_queue(self):
        cfg = self.cfg
        hashes = {k+"_sha256": f.digest(k.encode()) for k in f.SIDECARS}
        iv = {"patch_sha256": "patch"}
        sealed = dict(intervention=iv, driver_sha256="driver")
        pred = dict(id=cfg["id"], sidecars=hashes, slots=["slots"])
        activity = dict(**hashes, intervention=iv, replay_checked=True)
        sample = dict(samples_us=[1]*21)
        data = dict(**hashes, **sealed, status="ok", path="exact4", score_passes=4, forced_rows=1,
                    forced_row=127, zero_weights=False, unforced_queue=[], forced_threshold="+infinity",
                    original_threshold=1, exact_state=[0]*6, collected=512, header_sha256=f.HEADER,
                    patch_sha256="patch", checks={k: True for k in f.c.P["functional"]},
                    correctness=[dict(slots_sha256="slots")], rows_per_request=64,
                    uninstrumented=dict(complete=sample),
                    marked={k: sample for k in ("complete", "index_to_output", *f.c.P["stages"])})
        with patch.object(f.numerical_check, "validate"), patch.object(f, "check_native"):
            f.verify(cfg, pred, data, activity, sealed)
            for field in hashes:
                with self.assertRaises(ValueError):
                    f.verify(cfg, pred, data, dict(activity, **{field: "stale"}), sealed)
            for change in (dict(unforced_queue=[127]), dict(driver_sha256="other"), dict(exact_state=[1]*6),
                           dict(checks={}), dict(correctness=[dict(slots_sha256="stale")])):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    f.verify(cfg, pred, dict(data, **change), activity, sealed)

    def test_activity_and_pairs(self):
        groups = [dict(name="exact_0", family="indexer", symbol="score_kernel", predicted_us=2)]
        series = dict(symbol="void score_kernel<64, (Mode)2, true, 4>()", samples_us=[1]*9)
        a, = f.kernel_points("case-exact4", groups, [series])
        b = dict(a, case="case-exact7", measured_us=2, predicted_us=1)
        self.assertEqual(f.matched([a, b])["accuracy"], 0)
        self.assertEqual(f.matched([a, dict(b, mad_us=1/3)])["significant"], 0)
        for bad in ([], [series, series], [dict(series, samples_us=[1]*8)], [dict(series, symbol="other")],
                    [dict(series, symbol=series["symbol"].replace(")2",")1"))],
                    [dict(series, samples_us=[1]*8+[float("inf")])]):
            with self.assertRaises(ValueError):
                f.kernel_points("case", groups, bad)


if __name__ == "__main__":
    unittest.main()

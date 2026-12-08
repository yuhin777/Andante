"""Synthetic evaluator fixtures. Never read experimental measurement files."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import custody as c
import hardware


def stock(cfg):
    """Synthetic single-stream capture, independent of the evaluator's recipe."""
    graph = []
    n = cfg["batch"] * cfg["rows"]

    def emit(kernel, gx=1, gz=1, symbol=None):
        graph.append(dict(kernel=kernel, symbol=symbol or kernel, gx=gx, gy=1, gz=gz,
                          threads=128, regs=32, smem=0, local=0))

    for i, symbol in enumerate("""
            Kernel2 vectorized_layer_norm_kernel Kernel2 _normalize_rotate Kernel2 _normalize_rotate
            Kernel2 _normalize_rotate Kernel2 Kernel2 vectorized_elementwise_kernel unrolled_elementwise_kernel
            Kernel2 _pool _normalize_rotate Kernel2 _pool _normalize_rotate Kernel2
            pack_index pack_index append_cache append_cache rows_kernel""".split()):
        if symbol == "Kernel2":
            if i == 4:
                graph.append(dict(kernel="memset", size=4))
            emit(symbol, gz=2 if i in (0, 4) else 1, symbol="cutlass::Kernel2<cutlass_80_tensorop_bf16>")
            if i == 0:
                emit("splitKreduce_kernel", symbol="cublasLt::splitKreduce_kernel")
        else:
            emit(symbol, {"vectorized_layer_norm_kernel": n, "rows_kernel": (n+255)//256}.get(symbol, 1))

    def score(mode, slots=4):
        emit("score_kernel", symbol=f"score_kernel<64, (Mode){mode}, true, {slots}>")

    for i in range(min(3, (cfg["context_k"] + 63)//64)):
        score(3, 2 if i else 4)
    for start in range(0, n if cfg["path"] != "resident" else 0, 4096):
        rows = min(n-start, 4096)
        score(0)
        if rows > 170:
            emit("tau_kernel", rows+1)
        score(1)
        if rows > 170:
            emit("finalize_kernel", rows)
        score(2)
    emit("count_ids", n)
    emit("map_batch", n)
    emit("sparse_mla_prefill_mg_dual_kernel", 2*n)
    return graph


def synthetic(split):
    configs = c.manifest(split)
    graphs = {row["id"]: stock(row) for row in configs if "path" in row}
    common = dict(split=split, manifest_sha256=c.checksum(configs), launches_sha256=c.checksum(graphs))
    preds = dict(**common, records=[])
    obs = dict(**common, records=[], gpu="NVIDIA GeForce RTX 5090", sms=170)
    for i, row in enumerate(configs):
        p, o = dict(id=row["id"]), dict(id=row["id"])
        t = 1000 + i
        if "path" in row:
            p["times"] = dict(complete=t, index_to_output=t/2)
            p["times"].update({"stage/"+k: t/4 for k in c.P["stages"]})
            roster = c.launch_roster(row, graphs[row["id"]])
            p["times"].update({k: t/100 for k in roster})
            p.update(first_qk_to_output=t/3, comparators=dict(
                ideal_roofline=t/2, linear_scaling=t, pr34=dict(unsupported="synthetic shape")))
            o.update(path=row["path"], design=row["design"], forced_rows=int(row["family"] == "exact"),
                     checks={k: True for k in c.P["functional"]})
            if row["family"] == "exact":
                o["passes"] = int(row["path"][-1])
        else:
            p["times"] = dict(elapsed=t)
            o["validated"] = True
            if row.get("competitor") == "none":
                p["bandwidth"] = o["bandwidth"] = dict(method="independent_traffic", Bps=1e9)
                p["times"]["capped"] = t*2
                o["evidence"] = "synthetic contrast"
        o["times"] = {key: [v, v, v] for key, v in p["times"].items()}
        preds["records"].append(p)
        obs["records"].append(o)
    return preds, obs, graphs


class CustodyTests(unittest.TestCase):
    def test_disjoint_families(self):
        dev, blind = c.manifest("development"), c.manifest("blind")
        self.assertEqual(Counter(r["family"] for r in dev),
                         dict(legacy=16, operator=64, control=432, exact=32, shared=4))
        self.assertEqual(Counter(r["family"] for r in blind), dict(operator=96, control=288, exact=4))
        self.assertTrue({r["id"] for r in dev}.isdisjoint(r["id"] for r in blind))
        self.assertEqual([r["seed"] for r in blind[:5]], [608300]*4+[608301])
        self.assertFalse(c.coverage("development", [])["complete"])
        with self.assertRaises(ValueError):
            c.coverage("development", [dev[0]["id"]]*2)
        with self.assertRaises(ValueError):
            c.coverage("development", [blind[0]["id"]])
        with self.assertRaises(ValueError):
            c.parse('{"id":1,"id":2}')

    def test_fused_and_standalone_selection(self):
        p, o, g = synthetic("development")
        r = c.evaluate("development", p, o, g)
        points = {(x["id"], x["metric"]): x["fused_components"]
                  for x in r["points"] if "fused_components" in x}
        self.assertEqual(r["statistics"]["kernel"]["count"], len(points))
        self.assertEqual(sum(r["statistics"]["kernel/"+k]["count"] for k in c.P["kernels"]), len(points))
        for cfg in c.manifest("development"):
            key = cfg["id"]
            if key not in g:
                continue
            self.assertIn((key, "kernel/preparation/q_a_reduce"), points)
            self.assertNotIn((key, "kernel/preparation/kv_reduce"), points)
            self.assertEqual((key, "kernel/mapping/fused_map") in points, cfg["design"] == "B1")
            self.assertEqual((key, "kernel/mapping/count_ids") in points, cfg["design"] == "B0")
            resident = cfg["path"] == "resident"
            large = cfg["batch"]*cfg["rows"] > 170
            for phase, grid in (("tau", "sample"), ("finalize", "scan")):
                name = phase + "_0"
                self.assertEqual((key, "kernel/topk/"+name) in points, not resident and large)
                if not resident:
                    self.assertEqual(points[key, "kernel/indexer/"+grid+"_0"], [] if large else [name])
            if resident:
                i = (cfg["context_k"]+63)//64
                self.assertEqual(points[key, f"kernel/indexer/resident_{i}"], ["resident_topk"])
            else:
                self.assertEqual(points[key, "kernel/indexer/resident_3"], [])
                self.assertEqual(points[key, "kernel/indexer/exact_0"],
                                 ["exact_finalize"] if cfg["family"] == "exact" else [])

    def test_pooled_kernel_gate_uses_every_launch_once(self):
        p, o, g = synthetic("development")
        for row in o["records"]:
            for metric, reps in row["times"].items():
                if metric.startswith("kernel/"):
                    row["times"][metric] = [x/2 for x in reps]
        result = c.evaluate("development", p, o, g)
        self.assertAlmostEqual(result["statistics"]["kernel"]["mape"], 1)
        self.assertEqual([k for k, passed in result["gates"].items() if not passed], ["kernel"])
        self.assertFalse(result["accepted"])

    def test_matching_omissions_and_invented_groups_fail(self):
        p, o, g = synthetic("development")
        for name in ("kernel/preparation/q_a_reduce", "kernel/preparation/kv_reduce",
                     "kernel/indexer/resident_1", "kernel/topk/tau_0", "kernel/indexer/unknown",
                     "kernel/mapping/count_ids", "stage/index", "complete"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "predicted boundary"):
                pred, obs = p["records"][0]["times"], o["records"][0]["times"]
                with patch.dict(pred), patch.dict(obs):
                    if name in pred:
                        del pred[name], obs[name]
                    else:
                        pred[name], obs[name] = 1, [1]
                    c.evaluate("development", p, o, g)
        idx = next(i for i, row in enumerate(p["records"]) if "kernel/topk/tau_0" in row["times"])
        for name in ("kernel/topk/finalize_0", "kernel/topk/tau_0", "kernel/indexer/exact_0"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "predicted boundary"):
                pred, obs = p["records"][idx]["times"], o["records"][idx]["times"]
                with patch.dict(pred), patch.dict(obs):
                    del pred[name], obs[name]
                    c.evaluate("development", p, o, g)

    def test_profiler_literals(self):
        cfg = c.manifest("development")[0]
        graph = stock(cfg)
        expected = c.launch_roster(cfg, graph)
        n = next(n for n in graph if n["kernel"] == "score_kernel")
        n["symbol"] = "score_kernel<(int)64, (Mode)3, (bool)1, (int)4>"
        self.assertEqual(c.launch_roster(cfg, graph), expected)
        n["symbol"] = n["symbol"].replace("(bool)1", "(bool)0")
        with self.assertRaises(ValueError):
            c.launch_roster(cfg, graph)

    def test_malformed_metadata_and_stale_rosters(self):
        cfg = c.manifest("development")[0]
        stock_graph = stock(cfg)
        for bad in (stock_graph[:1]+stock_graph[2:], stock_graph+stock_graph[:1],
                    [dict(stock_graph[0], gz=1)]+stock_graph[1:],
                    [dict(stock_graph[0], duration=1)]+stock_graph[1:],
                    [dict(node, size=16) if node["kernel"] == "memset" else node for node in stock_graph],
                    [dict(node, symbol="score_kernel<64, (Mode)2, true, 4>")
                     if node["kernel"] == "score_kernel" else node for node in stock_graph]):
            with self.assertRaises(ValueError):
                c.launch_roster(cfg, bad)
        p, o, g = synthetic("development")
        with patch.dict(g, {"foreign": stock_graph}), self.assertRaisesRegex(ValueError, "foreign"):
            c.predictions("development", p, g)
        with patch.dict(o, launches_sha256="stale"), self.assertRaisesRegex(ValueError, "Measured launch"):
            c.evaluate("development", p, o, g)
        g[cfg["id"]][0]["regs"] += 1
        with self.assertRaisesRegex(ValueError, "Stale predicted"):
            c.predictions("development", p, g)

    def test_partial_forced_probe_cannot_replace_operator(self):
        p, o, g = synthetic("development")
        row = next(x for x in o["records"] if x.get("path") == "exact4")
        row["times"] = {"kernel/indexer/exact_0": [1]}
        with self.assertRaisesRegex(ValueError, "Measured boundaries"):
            c.evaluate("development", p, o, g)

    def test_incomplete_and_bad_samples(self):
        p, o, g = synthetic("development")
        for key, new in [("path", "exact7"), ("checks", {}), ("times", {}),
                         ("times", dict(o["records"][0]["times"], complete=[float("nan")]))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                with patch.dict(o["records"][0], {key: new}):
                    c.evaluate("development", p, o, g)
        o["records"].pop()
        with self.assertRaises(ValueError):
            c.evaluate("development", p, o, g)

    def test_matched_bandwidth_needs_evidence(self):
        p, o, g = synthetic("blind")
        for pred, actual in zip(p["records"], o["records"]):
            if "bandwidth" in pred:
                pred["bandwidth"] = actual["bandwidth"] = {"method": "paired_memory"}
                del pred["times"]["capped"], actual["times"]["capped"]
                actual["auxiliary_Bps"] = 1e9
        report = c.evaluate("blind", p, o, g)
        pairs = report["comparisons"]
        self.assertEqual(sum(x["axis"] == "bandwidth" for x in pairs), 96)
        self.assertEqual(len({(x["left"], x["right"]) for x in pairs}), len(pairs))
        next(x for x in o["records"] if "evidence" in x)["evidence"] = ""
        with self.assertRaises(ValueError):
            c.evaluate("blind", p, o, g)

    def test_gate_recomputes_metrics(self):
        p, o, g = synthetic("development")
        self.assertTrue(c.evaluate("development", p, o, g)["accepted"])
        o["records"][0]["checks"]["ids"] = False
        for row in o["records"]:
            if "complete" in row["times"]:
                row["times"]["complete"] = [10, 10, 10]
        stats = c.evaluate("development", p, o, g)
        self.assertFalse(stats["accepted"])
        self.assertFalse(stats["gates"]["complete_p90"])
        self.assertFalse(stats["gates"]["functional"])
        self.assertTrue(any(x["correct"] is None for x in stats["comparisons"]))

    def bundle(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        source = patch.object(c, "source_hash", return_value="fixture")
        source.start()
        self.addCleanup(source.stop)
        parameters = json.dumps(hardware.database()).encode()
        (root / "parameters.json").write_bytes(parameters)
        binding = dict(parameters_sha256=c.digest(parameters), source_sha256="fixture",
                       protocol_sha256=c.PROTOCOL_SHA)
        review = dict(**binding, evidence="synthetic audit", simulator_dependencies=[], workload_corrections=[])
        review["launches_sha256"] = {}
        for split in ("development", "blind"):
            p, o, g = synthetic(split)
            review["launches_sha256"][split] = c.checksum(g)
            (root / (split+"-launches.json")).write_text(json.dumps(g))
            (root / (split+"-predictions.json")).write_text(json.dumps(dict(**binding, **p)))
            (root / (split+"-measurements.json")).write_text(json.dumps(o))
        (root / "review.json").write_text(json.dumps(review))
        return root, root/"registry", root/"blind-measurements.json"

    def test_failed_development_cannot_freeze(self):
        root, registry, _ = self.bundle()
        path = root/"development-measurements.json"
        data = json.loads(path.read_text())
        data["records"][0]["checks"]["ids"] = False
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Development audit failed"):
            c.freeze(root, registry)
        self.assertFalse(registry.exists())

    def test_tamper_before_read_and_one_use(self):
        root, registry, observations = self.bundle()
        receipt = c.freeze(root, registry)
        missing = root/"should-never-open"
        with self.assertRaisesRegex(ValueError, "Untrusted"):
            c.release(root, registry, "wrong", missing)
        with patch.object(c, "source_hash", return_value="changed"), self.assertRaises(ValueError):
            c.release(root, registry, receipt, missing)
        launches = root/"blind-launches.json"
        original = launches.read_bytes()
        launches.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "Frozen inputs changed"):
            c.release(root, registry, receipt, missing)
        launches.write_bytes(original)
        path = root/"blind-predictions.json"
        old = path.read_bytes()
        path.write_bytes(old + b" ")
        with self.assertRaisesRegex(ValueError, "Frozen inputs changed"):
            c.release(root, registry, receipt, missing)
        path.write_bytes(old)
        self.assertTrue(c.release(root, registry, receipt, observations)["accepted"])
        with self.assertRaisesRegex(ValueError, "Spent"):
            c.release(root, registry, receipt, missing)
        with self.assertRaisesRegex(ValueError, "Spent"):
            c.freeze(root, registry)

    def test_partial_open_spends_split(self):
        root, registry, observations = self.bundle()
        receipt = c.freeze(root, registry)
        observations.write_text("{")
        with self.assertRaises(json.JSONDecodeError):
            c.release(root, registry, receipt, observations)
        with self.assertRaisesRegex(ValueError, "Spent"):
            c.release(root, registry, receipt, observations)


if __name__ == "__main__":
    unittest.main()

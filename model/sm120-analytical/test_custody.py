"""Synthetic evaluator fixtures. Never read experimental measurement files."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import custody as c
import hardware


def synthetic(split):
    configs = c.manifest(split)
    common = dict(split=split, manifest_sha256=c.checksum(configs))
    preds = dict(**common, records=[])
    obs = dict(**common, records=[], gpu="NVIDIA GeForce RTX 5090", sms=170)
    for i, row in enumerate(configs):
        p, o = dict(id=row["id"]), dict(id=row["id"])
        t = 1000 + i
        if "path" in row:
            p["times"] = dict(complete=t, index_to_output=t/2)
            p["times"].update({"stage/"+k: t/4 for k in c.P["stages"]})
            p["times"].update({"kernel/"+k+"/test": t/10 for k in c.P["kernels"]})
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
    return preds, obs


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

    def test_incomplete_and_bad_samples(self):
        p, o = synthetic("development")
        for key, new in [("path", "exact7"), ("checks", {}), ("times", {}),
                         ("times", dict(o["records"][0]["times"], complete=[float("nan")]))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                with patch.dict(o["records"][0], {key: new}):
                    c.evaluate("development", p, o)
        o["records"].pop()
        with self.assertRaises(ValueError):
            c.evaluate("development", p, o)

    def test_matched_bandwidth_needs_evidence(self):
        p, o = synthetic("blind")
        for pred, actual in zip(p["records"], o["records"]):
            if "bandwidth" in pred:
                pred["bandwidth"] = actual["bandwidth"] = {"method": "paired_memory"}
                del pred["times"]["capped"], actual["times"]["capped"]
                actual["auxiliary_Bps"] = 1e9
        report = c.evaluate("blind", p, o)
        pairs = report["comparisons"]
        self.assertEqual(sum(x["axis"] == "bandwidth" for x in pairs), 96)
        self.assertEqual(len({(x["left"], x["right"]) for x in pairs}), len(pairs))
        next(x for x in o["records"] if "evidence" in x)["evidence"] = ""
        with self.assertRaises(ValueError):
            c.evaluate("blind", p, o)

    def test_gate_recomputes_metrics(self):
        p, o = synthetic("development")
        self.assertTrue(c.evaluate("development", p, o)["accepted"])
        o["records"][0]["checks"]["ids"] = False
        for row in o["records"]:
            if "complete" in row["times"]:
                row["times"]["complete"] = [10, 10, 10]
        stats = c.evaluate("development", p, o)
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
        (root / "review.json").write_text(json.dumps(review))
        for split in ("development", "blind"):
            p, o = synthetic(split)
            (root / (split+"-predictions.json")).write_text(json.dumps(dict(**binding, **p)))
            (root / (split+"-measurements.json")).write_text(json.dumps(o))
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

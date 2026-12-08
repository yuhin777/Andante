"""Regression checks on the analytical prediction boundary, without observed times."""
import ast
from dataclasses import fields
from pathlib import Path
import unittest

import hardware
from predict import parse, predict
from schema import Unsupported, Workload


ROOT = Path(__file__).parent
MODEL = set("predict engine gather hardware schema selection phases indexer software".split())
STANDARD = set("argparse collections dataclasses functools heapq itertools json math pathlib struct time".split())


class Independence(unittest.TestCase):
    def test_prediction_import_graph(self):
        # Include local imports nested inside functions. These checks are
        # review aids, not a sandbox or proof against arbitrary Python code.
        for module in sorted(MODEL):
            tree = ast.parse((ROOT/(module+".py")).read_text())
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                    self.assertLessEqual(set(names), MODEL | STANDARD, module)
                if isinstance(node, ast.Call):
                    fn = getattr(node.func, "id", getattr(node.func, "attr", None))
                    self.assertNotIn(fn, ("open", "exec", "eval", "__import__", "read_bytes"), module)
                    if fn == "read_text":
                        self.assertIn(module, ("hardware", "predict"))
                        self.assertIn(ast.unparse(node.func.value), ("Path(path)", "args.workload"))

    def test_closed_inputs(self):
        self.assertEqual({f.name for f in fields(Workload)}, set(
            "batch rows length seed design mode tile slots panels locality fallback candidates addresses gemm".split()))
        for name in ("samples_us", "duration", "cycles", "trace", "efficiency", "correction", "service_us"):
            with self.subTest(name=name), self.assertRaises(Unsupported):
                parse(dict(batch=2, rows=64, length=24576, **{name: 1}))
        bad = hardware.database()
        bad["parameters"]["workload_scale"] = bad["parameters"]["launch"]
        with self.assertRaises(ValueError):
            hardware.values(bad)

    def test_static_work_has_no_seed_cost(self):
        h = hardware.default()
        a, b = [predict(Workload(2,64,81920,seed=seed), h) for seed in (19,97)]
        for record in (a,b):
            record.pop("wall_seconds")
        self.assertEqual(a,b)

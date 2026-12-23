"""Check the fixed-concurrency roster and the per-shape freeze boundary on CPU."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from extension import BATCHES, FIXTURES, NEW_SHAPES, ORIGINAL, check_trace
from matrix import measure, plan
from suite import LENGTHS, MODELS, OFFSETS


class TestMatrix(unittest.TestCase):
    def test_coverage(self):
        old = {(name, n) for name in MODELS for n in LENGTHS} | set(ORIGINAL.items())
        expected = {(name, n) for name in FIXTURES for n in BATCHES}
        self.assertEqual((len(old), len(expected)), (17, 28))
        self.assertEqual(set(NEW_SHAPES), expected - old)
        self.assertEqual(len(plan([])), 11)
        for bad in (["ax-262144"], ["dots_bf-131072"] * 2):
            with self.assertRaises(ValueError):
                plan(bad)

    def test_freeze_and_counts(self):
        for label, batch in (("dots_bf-131072", 4), ("csa-1048576", 8)):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "bundle").mkdir()
                for filename in ("extension.py", "bundle/manifest.json", "plan.json"):
                    (root / filename).touch()
                with patch("matrix.subprocess.run") as run, \
                        patch("matrix.subprocess.check_output", return_value=b"frozen") as audit, \
                        patch("builtins.print"):
                    measure(root, "uuid", plan([label])[0])
                self.assertEqual(audit.call_count, 4)
                self.assertEqual(run.call_count, 5)
                for call, offset in zip(run.call_args_list, (100000, 0, *OFFSETS), strict=True):
                    args, = call.args
                    self.assertEqual(args[args.index("--offset") + 1], str(offset))
                    counts = ["1"] if offset == 100000 else ["1", str(batch)]
                    self.assertEqual(args[args.index("--counts") + 1:], counts)

    def test_stop_before_last_group(self):
        for model, n in NEW_SHAPES:
            f = FIXTURES[model]
            last = ((n - f.local) // f.ratio) // 16
            data = dict(context=n, trace=[[0, [], [0] * 8] for _ in range(128)],
                        stops=[[] for _ in range(128)])
            data["trace"][-1] = [1, [480], [0] * 8]
            data["stops"][-1] = [[last - 1, [480]]]
            check_trace(data, f)
            data["stops"][-1][0][0] = last
            with self.assertRaisesRegex(ValueError, "tile 127"):
                check_trace(data, f)


if __name__ == "__main__":
    unittest.main()

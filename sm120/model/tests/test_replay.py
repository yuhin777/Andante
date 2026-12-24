"""Exercise all production modes without GPU captures or NumPy."""

from dataclasses import replace
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from sm120.model.frontend.prefill import CONTINUOUS_PROFILES
from sm120.model.heap import tiles, trace_tiles
from sm120.model.prefill import Board, Delivery, simulate
from sm120.model.replay import ENGINE, Study, aggregate, checked, key, read


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["make", "-C", ENGINE.parent.parent, "all"], check=True)
        work = TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.mapping = Path(work.name) / "fixture.bin"
        cls.profile = CONTINUOUS_PROFILES["ax"]
        cls.board = Board(170, 2730, 118, 1071, 136, 325, 852, 6241., 1669.)
        cls.legacy = tiles(cls.profile, 131072, cls.board, 2e9)
        cls.trace = trace_tiles(cls.profile, 131072, cls.board)

    def setUp(self):
        self.header = [0x31314D41, 1024, 2048, 656, 1, 64, 131072, 200000]
        # A deterministic, intentionally hot set of aligned records.
        row = struct.pack("<2048I", *(656 * j for j in range(2048)))
        self.mapping.write_bytes(struct.pack("<8I", *self.header) + row * 1024)
        self.args = (str(self.mapping), "1024", "2048", "512", "256")

    def simulate(self, flags, records=None, **changes):
        records, grid = self.trace if records is None else records
        return simulate(ENGINE, self.board, self.profile, records, 800, batch=1,
                        overlap=True, epochs=1, warm=0, batch_barrier=True,
                        grid=replace(grid, **changes), delivery=Delivery(.5, .3, 853),
                        engine_args=flags)

    def test_default_and_explicit_v10(self):
        default = self.simulate((), self.legacy)
        self.assertEqual(default, self.simulate(("--model", "v10"), self.legacy))
        with self.assertRaisesRegex(RuntimeError, "Main traffic"):
            self.simulate(("--model", "v10"))

    def test_no_overlap_preserves_base_and_positional_interface(self):
        flags = (self.args[0], "lru", "96", "16", "256", "13", "32", "16384",
                 "852", "170", "base", "3", *self.args[1:])
        baseline = self.simulate(flags)
        baseline.pop("seconds")
        self.assertEqual(baseline["mixed_cycles"], 0)
        self.assertEqual(baseline["scan_joint"], 0)
        self.assertEqual(baseline["main_joint"], 0)
        self.assertEqual(len(baseline["wall_cycles"]), 4)
        for model in ("v11-base", "v11-ports"):
            output = self.simulate(("--model", model, *self.args))
            output.pop("seconds")
            self.assertEqual(output, baseline)

    def test_reject_mismatched_inputs(self):
        flags = ("--model", "v11-ports", *self.args)
        for bad in (("--model", "unknown", *self.args), flags[:-1],
                    (*flags[:-1], "nan"), (*flags[:-1], "12x")):
            with self.assertRaises(RuntimeError):
                self.simulate(bad)
        for options in (dict(priority=1), dict(private_ports=True), dict(persist=True)):
            with self.assertRaises(RuntimeError):
                self.simulate(flags, **options)
        with self.assertRaisesRegex(RuntimeError, "Main traffic"):
            self.simulate(flags, self.legacy)
        with self.mapping.open("r+b") as stream:
            stream.seek(24)
            stream.write(struct.pack("<I", 1048576))
        with self.assertRaisesRegex(RuntimeError, "scan length"):
            self.simulate(flags)

    def test_ratio_aggregation(self):
        rows = [dict(profile="ax", length=n, speedup=x)
                for n, values in [(1, [1, 4, 9]), (2, [4, 9, 16])] for x in values]
        self.assertAlmostEqual(aggregate(rows), 6)


@unittest.skipUnless(os.environ.get("ANDANTE_EXPERIMENTS"), "requires archived 5080 maps")
class MainCounters(unittest.TestCase):
    def test_isolated_5080(self):
        subprocess.run(["make", "-C", ENGINE.parent.parent, "all"], check=True)
        archive = Path(os.environ["ANDANTE_EXPERIMENTS"]) / "level2-sm120"
        study = Study(archive)
        root = archive / "e05-operator/results/20261224-v11/main"
        observed = read(checked(root / "bench.csv",
                                "a6d8972d57280167ad664a47f5c1c44646d35c33f7c7f2e05537dbd3eb3f9271"))
        holdout = checked(study.root / "20261224-v11/new/holdout.csv",
                          "57d711aae85bee0528dfa9772f3984f9d57267b7510fc5e8b30488cea268e819")
        expected = {key(r): r for r in read(holdout)}
        self.assertEqual(len(expected), 7)
        for row in observed:
            with self.subTest(profile=row["profile"]):
                path = checked(root / row["file"], row["map_sha256"])
                with path.open("rb") as stream:
                    _, rows, slots, width, passes, _, _, _ = struct.unpack("<8I", stream.read(32))
                # Keep the frozen arrival prior independent of measured times and counters.
                duration = rows * slots * width * passes * 2.73 / 911.4752071876343
                aux = study.aux[row["profile"]]
                args = [ENGINE, "solo", path, "lru", "64", "16", "64", "13", "32",
                        "16384", "852", "84", "base", "3", *aux]
                out = json.loads(subprocess.check_output(args, input=str(duration), text=True))
                ref = expected.pop(key(row))
                for field, value in out.items():
                    if field != "seconds":
                        self.assertAlmostEqual(value, float(ref[field]), delta=1e-12, msg=field)
                rd, wr, wb, cold = map(float, aux)
                predicted = (out["kv_rounded"] + out["id_bytes"] + rd, wr,
                             out["kv_fraction"] * out["kv_rounded"] + out["id_bytes"] + cold, wb)
                links = ("l2_read", "l2_write", "dram_read", "dram_write")
                for short, link, pred in zip(("lr", "lw", "dr", "dw"), links, predicted):
                    measured = (int(row["rep1_" + short]) + int(row["rep2_" + short])) / 2
                    self.assertEqual(measured, float(ref["obs_" + link + "_bytes"]))
                    self.assertAlmostEqual(pred, float(ref["pred_" + link + "_bytes"]), delta=.001)
                    self.assertAlmostEqual(100 * (pred / measured - 1),
                                           float(ref["err_" + link + "_bytes"]), delta=1e-10)
        self.assertFalse(expected)

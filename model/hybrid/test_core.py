"""Exercise the portable API, including an out-of-tree workload with no study data."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from . import Hardware, Prediction, predict, request
from .core import available, digest
from .service import Schedule, linear, transfer, waves


ROOT = Path(__file__).resolve().parent
DEVICE = Hardware.load("rtx5090")


class TestServices(unittest.TestCase):
    def test_units(self):
        self.assertEqual(DEVICE.cycles(DEVICE.ms(71001)), 71001)
        self.assertEqual(linear(5, 1.25), 6)
        self.assertEqual(waves(3, 19, 8), 35)
        self.assertEqual(transfer(101, 2000, 20), 11)
        for bad in (False, 0, -1, 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                linear(bad, 1)
        for bad in (True, 0, -1, float("nan"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                transfer(1, 1, bad)

    def test_schedule(self):
        graph = Schedule()
        self.assertEqual(graph.complete, 0)
        setup = graph.place(5)
        compute = graph.place(8, lane="alu", after=[setup])
        read = graph.place(3, lane="memory", after=[setup])
        copy = graph.place(4, lane="memory")
        store = graph.place(2, lane="memory", after=[read, compute])
        self.assertEqual((compute.start, read.start, copy.start, store.start), (5, 5, 8, 13))
        self.assertEqual((store.cycles, graph.complete), (2, 15))

    def test_intervals(self):
        for spans in ({}, {"complete": 0}, {"complete": True}, {"complete": 1.2},
                      {"part": 3, "complete": 2}, {"complete": 8, "other": -1},
                      {"complete": 8, "other": False}, {"complete": 8, "other": 0.0}):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                Prediction("input", "arm", "service", spans).record(DEVICE)
        recorded = Prediction("input", "arm", "service", {"complete": 8, "zero": 0, "full": 8}).record(DEVICE)
        self.assertEqual(recorded["cycles"], {"complete": 8, "zero": 0, "full": 8})
        self.assertEqual(recorded["ms"]["zero"], 0.0)

    def test_hardware_custom_and_validation(self):
        custom = Hardware.from_spec("custom_board", DEVICE.spec)
        self.assertEqual(custom.peak_gbs, DEVICE.peak_gbs)
        modified = DEVICE.with_overrides(dram={"ticks_per_burst": 0}, mhz={"core": 3000})
        self.assertEqual(DEVICE.spec["dram"]["ticks_per_burst"], 4)
        self.assertEqual(DEVICE.mhz, 2895)
        self.assertEqual(modified.mhz, 3000)
        self.assertEqual(modified.spec["dram"]["channels"], 16)
        with self.assertRaises(ValueError):
            _ = modified.peak_gbs
        for bad in (dict(dram={"channels": 0}), dict(dram={"bytes_per_burst": False}),
                    dict(mhz={"dram": -1})):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _ = DEVICE.with_overrides(**bad).peak_gbs
        with self.assertRaises(ValueError):
            Hardware.from_spec("", DEVICE.spec)


class TestWorkloads(unittest.TestCase):
    def test_csa_software_only(self):
        from .workloads.csa.test_software import inputs
        card, traces, frozen = inputs()
        study = json.loads((ROOT / "workloads/csa/study.json").read_text())
        job = request("csa", DEVICE, dict(card=card, frozen=frozen), dict(study=study, traces=traces))
        result = predict(job)
        self.assertEqual(len(result["results"]), 6)
        self.assertEqual({r["design"] for r in result["results"]}, {"B0", "B1"})
        self.assertEqual(result["calibration_sha256"], digest(job["calibration"]))
        self.assertEqual(result, predict(json.loads(json.dumps(job))))
        job["inputs"]["schedules"] = {}
        with self.assertRaises(ValueError):
            predict(job)

    def test_unknown_or_stale(self):
        self.assertTrue({"csa", "copy"} <= set(available()))
        job = request("copy", DEVICE, {}, {})
        for change in (dict(workload="../copy"), dict(workload="os.path"), dict(hardware="../rtx5090"),
                       dict(schema="future"), dict(hardware_sha256="0"*64), dict(measured_ms=2)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                predict(dict(job, **change))
        with self.assertRaises(ValueError):
            digest({"invalid": float("nan")})

    def test_new_package_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            dest = path / "model/hybrid"
            plugin = dest / "workloads/example"
            plugin.mkdir(parents=True)
            for name in ("__init__.py", "__main__.py", "core.py", "service.py", "workloads/__init__.py"):
                shutil.copy(ROOT / name, dest / name)
            (dest / "hardware").mkdir()
            shutil.copy(ROOT / "hardware/rtx5090.json", dest / "hardware")
            (plugin / "__init__.py").write_text(
                "from ... import Prediction\n"
                "from ...service import linear\n"
                "def evaluate(device, calibration, inputs):\n"
                "    t = linear(inputs['items'], calibration['rate'])\n"
                "    return [Prediction('case', 'arm', 'service', dict(complete=t))], {}\n")
            job = request("example", DEVICE, dict(rate=4), dict(items=7))
            (path / "job").write_text(json.dumps(job))
            cli = [sys.executable, "-E", "-B", "-S", "-m", "model.hybrid"]
            self.assertEqual(subprocess.check_output([*cli, "list"], cwd=path), b"example\n")
            cmd = [*cli, "predict", "job", "result"]
            subprocess.run(cmd, cwd=path, check=True)
            output = (path / "result").read_bytes()
            self.assertEqual(json.loads(output)["results"][0]["cycles"], {"complete": 28})
            self.assertNotEqual(subprocess.run(cmd, cwd=path, capture_output=True).returncode, 0)
            self.assertEqual((path / "result").read_bytes(), output)


if __name__ == "__main__":
    unittest.main()

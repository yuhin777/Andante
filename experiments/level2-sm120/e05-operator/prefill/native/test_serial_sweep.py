"""Exercise the prepared serial wrapper with CPU events and synthetic private tensors."""

from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import prepared
import serial_sweep as sweep


class Tensor:
    nbytes = 4096

    def __init__(self, kind, seed):
        self.kind, self.value = kind, seed

    def __len__(self):
        return 1024

    def is_floating_point(self):
        return self.kind in ("output", "lse")

    def fill_(self, value):
        self.value = value


class Cuda:
    class OutOfMemoryError(RuntimeError):
        pass

    def __init__(self):
        self.log = []
        self.dirty = False
        self.allocated = 0
        self.cleared = 0

    def Event(self, enable_timing):
        assert enable_timing
        return Obj(record=lambda: self.log.append("event"), synchronize=self.synchronize,
                   elapsed_time=lambda end: .25)

    def current_stream(self):
        return 0

    def empty_cache(self):
        self.cleared += 1

    def synchronize(self):
        self.dirty = False

    def device(self, i):
        assert i == 0 and not self.dirty
        return nullcontext()

    def reset_peak_memory_stats(self):
        pass

    def mem_get_info(self):
        return 1000000 - self.allocated, 1000000

    def memory_allocated(self):
        return self.allocated

    memory_reserved = max_memory_allocated = max_memory_reserved = memory_allocated


class Sweep(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.args = Obj(out=Path(folder.name)/"out", workload="csa", context=1048576, offset=200000,
                        counts=[1, 3], pool_size=4, verify_each=False, workers=2, bundle="frozen",
                        defer_capture=False)
        self.cuda = Cuda()
        self.made, self.checks, self.captures = [], [], []
        self.capture_limit = None
        self.fault = self.limit = self.bad_output = None

    def make(self, torch, name, length, seed):
        if self.limit == len(self.made):
            raise self.cuda.OutOfMemoryError("CUDA out of memory")
        instance = len(self.made)
        self.made.append(seed)
        self.cuda.allocated += 24576
        inputs = [Tensor("q", seed), Tensor("kv", seed)]
        results = [Tensor(k, seed) for k in ("ids", "map", "output", "lse")]
        record = dict(seed=seed, contract=name, weights_sha256="same", inputs_sha256=[seed]*2,
                      ids_sha256=seed, results_sha256=[seed]*4, validation={})

        def step(i):
            def execute():
                self.cuda.dirty = True
                self.cuda.log.append((seed, i))
                if i == 0:
                    results[0].value = seed
                elif i == 1:
                    results[1].value = results[0].value
                else:
                    results[2].value = results[3].value = results[1].value
                    if self.fault == instance:
                        inputs[1].value = 0
                    if self.bad_output is not None:
                        results[self.bad_output].value = -1
            return execute

        return Obj(record=record, inputs=inputs, results=results, index=step(0),
                   mapping=step(1), attention=step(2))

    def capture(self, torch, stages, marked, timing):
        self.assertEqual((len(stages), marked, timing), (3, False, False))
        if self.capture_limit == len(self.captures):
            try:
                raise self.cuda.OutOfMemoryError("CUDA out of memory")
            except self.cuda.OutOfMemoryError as cause:
                raise RuntimeError("Previous error during capture") from cause
        self.captures.append(len(self.made))
        if self.args.defer_capture:
            self.cuda.allocated += 4096
        return Obj(replay=lambda: [fn() for fn in stages]), []

    def digest(self, *tensors):
        assert not self.cuda.dirty
        self.checks.append(tuple(x.kind for x in tensors))
        return [x.value for x in tensors]

    def run_sweep(self):
        capture = Obj(ROWS=1024, graph_for=self.capture, telemetry=lambda device: device)
        with patch.object(prepared, "make_request", self.make), patch.object(
                prepared.suite, "validate", return_value="hash"), redirect_stdout(StringIO()):
            sweep.acquire(Obj(cuda=self.cuda), prepared, capture, self.args, {"uuid": "gpu"},
                          "hash", self.digest)
        return json.loads((self.args.out / "run.json").read_bytes())

    def test_plan(self):
        self.assertEqual(sweep.plan([16, 1, 8, 3], [1, 8]), [3, 16])
        for chosen, skip in (([], []), ([0], []), ([17], []), ([1, 1], []), ([1], [1]), ([1], [0])):
            with self.assertRaises(ValueError):
                sweep.plan(chosen, skip)

    def test_prefix_order_events_and_verification(self):
        run = self.run_sweep()
        self.assertEqual(self.captures, [1, 2, 3, 4])
        self.assertNotIn("captures", run)
        self.assertNotIn("defer_capture", run)
        self.assertEqual(self.made, [200713 + 97*i for i in range(4)])
        self.assertEqual(run["completed"], [1, 3])
        self.assertEqual(run["status"], "ok")
        self.assertTrue(run["inputs_verified"])
        expected = []
        for b, row in zip([1, 3], run["cases"], strict=True):
            serial = [(seed, i) for seed in self.made[:b] for i in range(3)]
            expected.extend(["event", "event"] + serial*11 + (["event"] + serial + ["event"])*21)
            self.assertTrue(row["verified"] and row["inputs_verified"])
            self.assertEqual(row["serial_us"], 250)
            self.assertEqual(row["samples"], [dict(pair=i, arm="serial", unmarked_us=250) for i in range(21)])
            self.assertEqual(row, json.loads((self.args.out / f"b{b}.json").read_bytes()))
            pending = json.loads((self.args.out / "group" / f"b{b}.json").read_bytes())
            self.assertFalse(pending["inputs_verified"])
        self.assertEqual(self.cuda.log, expected)
        self.assertEqual(self.checks.count(("q", "kv")), 2*4)
        self.assertEqual(self.checks.count(("ids", "map", "output", "lse")), 2*(1+3))
        self.assertLessEqual(run["verification_s"], run["elapsed_s"])
        self.assertEqual([x["added_bytes"] for x in run["memory"]], [24576]*4)
        self.assertEqual(run["cases"][0]["peak_bytes"], 4*24576)
        with self.assertRaises(FileExistsError):
            self.run_sweep()

    def test_deferred_graphs_preserve_requests_replays_and_checks(self):
        original = self.run_sweep()
        original_log, original_checks = self.cuda.log, self.checks
        self.args.out = self.args.out.with_name("deferred")
        self.args.defer_capture = True
        self.cuda = Cuda()
        self.made, self.checks, self.captures = [], [], []
        run = self.run_sweep()
        self.assertTrue(json.loads((self.args.out / "start.json").read_bytes())["defer_capture"])
        self.assertTrue(run["defer_capture"])
        self.assertEqual(self.captures, [4]*4)
        self.assertEqual(self.cuda.log, original_log)
        self.assertEqual(self.checks, original_checks)
        self.assertEqual(run["requests"], original["requests"])
        self.assertEqual(run["completed"], original["completed"])
        self.assertEqual([c["samples"] for c in run["cases"]], [c["samples"] for c in original["cases"]])
        self.assertEqual(run["memory"][-1]["allocated_bytes"], 4*24576)
        self.assertEqual(run["cases"][0]["peak_bytes"], 4*(24576+4096))
        self.assertEqual([info["seed"] for info in run["captures"]], self.made)
        for i, info in enumerate(run["captures"]):
            self.assertEqual((info["request"], info["added_bytes"]), (i, 4096))
            for folder in (self.args.out, self.args.out / "group"):
                self.assertEqual(info, json.loads((folder / f"capture{i}.json").read_bytes()))

    def test_deferred_capture_oom_rejects_all_prefixes(self):
        self.args.defer_capture = True
        self.args.counts = [1, 3, 4]
        self.capture_limit = 2
        run = self.run_sweep()
        self.assertEqual(run["status"], "oom")
        self.assertEqual(run["completed"], [])
        self.assertEqual(run["not_run"], [1, 3])
        self.assertFalse(run["inputs_verified"])
        self.assertEqual((len(run["requests"]), len(run["captures"])), (4, 2))
        failure = run["oom"]
        self.assertEqual(failure["phase"], "capture")
        self.assertEqual((failure["batch"], failure["request"], failure["resident_requests"]), (4, 2, 4))
        self.assertEqual(failure["message"], "CUDA out of memory")
        self.assertEqual(failure["capture_error"], "Previous error during capture")
        self.assertEqual(self.cuda.log, [])
        for folder in (self.args.out, self.args.out / "group"):
            self.assertFalse(list(folder.glob("b*.json")))
            self.assertEqual(failure, json.loads((folder / "oom.json").read_bytes()))
        self.args.out = self.args.out.with_name("smaller")
        self.args.counts, self.args.pool_size = [1, 3], 3
        self.cuda = Cuda()
        self.made, self.captures, self.capture_limit = [], [], None
        self.assertEqual(self.run_sweep()["completed"], [1, 3])
        self.assertEqual(self.captures, [3]*3)

    def test_deferred_prepare_oom_never_captures(self):
        self.args.defer_capture = True
        self.limit = 2
        run = self.run_sweep()
        self.assertEqual((run["oom"]["phase"], run["oom"]["batch"]), ("prepare", 3))
        self.assertEqual(run["not_run"], [1])
        self.assertEqual((run["captures"], self.captures, self.cuda.log, run["completed"]), ([], [], [], []))

    def test_deferred_fallback_captures_fresh_pool(self):
        self.args.defer_capture = True
        self.fault = 0
        run = self.run_sweep()
        self.assertTrue(run["fallback"] and run["verify_each"])
        self.assertEqual(self.captures, [4]*4+[8]*4)
        self.assertEqual(run["completed"], [1, 3])
        for i, info in enumerate(run["captures"]):
            name = f"capture{i}.json"
            self.assertEqual(info, json.loads((self.args.out / "fallback" / name).read_bytes()))
            self.assertEqual(info, json.loads((self.args.out / name).read_bytes()))

    def test_verify_each(self):
        self.args.workload = "ax"
        self.args.workers = 1
        self.args.verify_each = True
        run = self.run_sweep()
        self.assertEqual(self.made[0], 20261210+200000)
        self.assertTrue(run["verify_each"])
        self.assertEqual(self.checks.count(("q", "kv")), 2*(1+3))

    def test_deferred_verify_each(self):
        self.args.defer_capture = self.args.verify_each = True
        self.args.counts = [1, 2]
        run = self.run_sweep()
        self.assertTrue(run["verify_each"])
        self.assertEqual(self.captures, [4]*4)
        self.assertEqual(self.checks.count(("q", "kv")), 2*(1+2))

    def test_input_change_quarantines_and_rebuilds(self):
        self.fault = 0
        run = self.run_sweep()
        self.assertTrue(run["fallback"] and run["verify_each"])
        self.assertTrue((self.args.out / "group/rejected.json").exists())
        self.assertEqual(self.made[:4], self.made[4:])
        self.assertTrue(all(c["verify_each"] for c in run["cases"]))

    def test_failed_full_verification_is_fatal(self):
        self.args.verify_each = True
        self.fault = 0
        with self.assertRaises(sweep.InputMismatch):
            self.run_sweep()
        self.assertFalse((self.args.out / "run.json").exists())
        self.assertFalse((self.args.out / "b1.json").exists())

    def test_lse_mismatch_is_fatal(self):
        self.bad_output = 3
        with self.assertRaisesRegex(ValueError, "LSE"):
            self.run_sweep()
        self.assertFalse((self.args.out / "run.json").exists())

    def test_oom_keeps_every_viable_prefix(self):
        self.args.pool_size = 16
        self.args.counts = [2, 7, 9, 10, 11, 13, 16]
        self.limit = 10
        run = self.run_sweep()
        self.assertEqual(run["status"], "oom")
        self.assertEqual(run["completed"], [2, 7, 9, 10])
        self.assertEqual(run["not_run"], [13, 16])
        self.assertEqual((run["oom"]["batch"], run["oom"]["request"]), (11, 10))
        self.assertEqual(self.cuda.cleared, 1)
        self.assertEqual(len(run["memory"]), 10)
        self.assertFalse((self.args.out / "b11.json").exists())

    def test_unrelated_errors_are_not_oom(self):
        with self.assertRaisesRegex(RuntimeError, "invalid launch"):
            sweep.oom(self.cuda, RuntimeError("invalid launch"), {}, 0)


if __name__ == "__main__":
    unittest.main()

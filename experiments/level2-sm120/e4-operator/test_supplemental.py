"""CPU checks for joining verified private prefixes without estimating new timings."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import supplemental as audit


def sha(i):
    return f"{i:064x}"


def request(i):
    return dict(workload="mistral", context=131072, seed=20461210 + 97*i, rows=1024, contract="dsa",
                weights_sha256=sha(1), inputs_sha256=sha(100+i), ids_sha256=sha(200+i),
                hidden_sha256=sha(300+i), maps_sha256={}, lse_sha256=None, output_sha256=sha(400+i),
                results_sha256=sha(500+i), checked_sha256=sha(500+i),
                validation=dict(rows=1024, ids_exact=True, mapped_support_exact=True, backend="A",
                                selected_score_bits_sha256=sha(600+i)))


def memory():
    return dict(allocated_bytes=120, reserved_bytes=200, peak_bytes=180,
                peak_reserved_bytes=250, free_bytes=500, total_bytes=1024)


def case():
    telemetry = dict(timestamp="2026/12/21 15:32:56.264", uuid=audit.BOARD, driver_version="1")
    return dict(batch=2, rows=2048, finite_rows=2048, arms=["serial"], warmups=10,
                pairs=21, samples=[dict(pair=i, arm="serial", unmarked_us=i+1) for i in range(21)],
                before=telemetry, after=telemetry, verified=True, inputs_verified=True, memory=memory(),
                peak_bytes=180, serial_us=11, verify_each=False)


def save(file, data):
    file.write_text(json.dumps(data))


class PrefixTest(unittest.TestCase):
    key = "mistral", 131072, 200000

    def setUp(self):
        device = {k: "1" for k in audit.audit.ENV}
        device.update(uuid=audit.BOARD, gpu="RTX 5090", sms=170, sm=[12, 0])
        self.reference = dict(requests=[request(i) for i in range(4)], device=device)
        tmp = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def fragment(self, fallback=False, grouped=True, deferred=False):
        root = self.root
        driver = audit.GROUP_DRIVER if grouped else audit.CAPACITY_DRIVER
        start = dict(schema="sm120.native_serial.v1", boundary="prepared_sparse", tier="confirm",
                     rows=1024, counts=[2], bundle=audit.BUNDLE, device=self.reference["device"],
                     workload=self.key[0], context=self.key[1], seed_offset=self.key[2], source_sha256=driver)
        if deferred:
            driver = audit.DEFERRED_DRIVER
            start.update(defer_capture=True, source_sha256=driver)
        record = case()
        accepted = root
        if grouped:
            start.update(fallback=False, verify_each=False, pool_size=2, workers=2)
            (root/"group").mkdir()
            accepted = root/"group"
            if fallback:
                accepted = root/"fallback"
                accepted.mkdir()
                save(root/"group/rejected.json", {"reason": "Changed inputs"})
                save(root/"group/b2.json", dict(record, serial_us=999))
                record["verify_each"] = True
            save(accepted/"b2.json", dict(record, inputs_verified=False))
        save(root/"start.json", start)
        run = dict(start, requests=[], memory=[], cases=[record], completed=[2],
                   not_run=[], status="ok", oom=None)
        if grouped:
            run.update(fallback=fallback, verify_each=fallback, inputs_verified=True)
        for i in range(2):
            req = request(i)
            info = dict(memory(), request=i, seed=req["seed"], input_bytes=40, result_bytes=5, added_bytes=50)
            run["requests"].append(req)
            run["memory"].append(info)
            for parent in {accepted, root}:
                save(parent/f"request{i}.json", dict(record=req, memory=info))
        if deferred:
            run["captures"] = []
            for i, req in enumerate(run["requests"]):
                capture = dict(memory(), request=i, seed=req["seed"], added_bytes=10)
                run["captures"].append(capture)
                save(root/f"capture{i}.json", capture)
                save(accepted/f"capture{i}.json", capture)
        save(root/"b2.json", record)
        save(root/"run.json", run)
        return lambda: audit.verify_fragment(root, self.key, self.reference, audit.BUNDLE, driver, {})

    def test_receipt_and_driver_binding(self):
        directory = self.root / "fill-a"
        bundle = directory / "bundle"
        bundle.mkdir(parents=True)
        save(bundle / "manifest.json", {"operator_input.py": sha(1)})
        for name in ("native.sh", "serial_sweep.py", "matrix.txt"):
            (directory/name).write_text(name)
        job = self.root / "fetch-fill-a"
        data, inventory = job/"artifacts/data", job/"artifacts/inventory"
        data.mkdir(parents=True)
        inventory.mkdir()
        save(data/"b2.json", case())
        source_files = {name: {"sha256": audit.digest(directory/name)} for name in
                        ("bundle/manifest.json", "native.sh", "serial_sweep.py", "matrix.txt")}
        source_files["bundle/operator_input.py"] = {"sha256": sha(1)}
        save(job/"run.json", dict(state="succeeded", exit_code=0, source_files=source_files,
                                  request={"mode": "benchmark"}, resources={"devices": [0]}))
        (inventory/"output.sha256").write_text(f"{audit.digest(data/'b2.json')}  data/b2.json\n")
        hashes = {name: {"sha256": audit.digest(job/"artifacts"/name)}
                  for name in ("data/b2.json", "inventory/output.sha256")}
        save(job/"artifact-manifest.json", dict(status="verified", files=hashes))
        with patch.object(audit, "BUNDLE", audit.digest(bundle/"manifest.json")), patch.object(
                audit, "GROUP_DRIVER", audit.digest(directory/"serial_sweep.py")):
            self.assertEqual(audit.acquisition(job)[0], data)
            save(data/"b2.json", dict(case(), serial_us=0))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                audit.acquisition(job)

    def test_exclude_diagnostic_and_duplicate_plan(self):
        root = self.root / audit.SWEEP
        (root/"fetch-timing-long").mkdir(parents=True)
        self.assertEqual(list(audit.fragments(self.root, {}, {})), [])
        line = "mistral 131072 200000 --pool-size 16 --workers 4 --batches 2 3 5 6\n"
        path = self.root/"matrix.txt"
        path.write_text(line)
        self.assertEqual(audit.plan(path), {self.key: ([2, 3, 5, 6], 16, 4, False, False)})
        path.write_text(line.rstrip()+" --defer-capture")
        self.assertEqual(audit.plan(path)[self.key][-1], True)
        path.write_text(line+line)
        with self.assertRaisesRegex(ValueError, "Unexpected command"):
            audit.plan(path)

    def test_deferred_capture_integrity(self):
        verify = self.fragment(deferred=True)
        self.assertEqual(verify()[1], {2: 11})
        source = self.root/"group/capture1.json"
        save(source, dict(audit.read(source), seed=999))
        with self.assertRaisesRegex(ValueError, "Invalid graph allocation"):
            verify()
        (self.root/"capture1.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing or unexpected capture"):
            verify()

    def test_deferred_capture_oom_names_full_pool(self):
        failure = dict(phase="capture", request=3, batch=16, resident_requests=16,
                       error="OutOfMemoryError", message="CUDA out of memory")
        log = dict(counts=[2, 3, 16], completed=[], cases=[], requests=[None]*16, status="oom",
                   pool_size=16, defer_capture=True, oom=failure, not_run=[2, 3])
        self.assertEqual(audit.outcome(log), 16)
        with self.assertRaisesRegex(ValueError, "full-pool"):
            audit.outcome(dict(log, oom=dict(failure, batch=4), not_run=[2, 3, 16]))
        failure.update(phase="prepare", request=14, batch=15, resident_requests=14)
        log.update(requests=[None]*14, not_run=[2, 3, 16])
        self.assertEqual(audit.outcome(log), 15)
        self.assertEqual(audit.classify(14, {}, [(15, "prepare", self.root)], 8)[0], "missing")

    def test_recovered_measurement_retains_failure(self):
        first = self.root/"fetch-capacity"/"run.json"
        second = self.root/"fetch-fill-recheck"/"run.json"
        first.parent.mkdir()
        second.parent.mkdir()
        failure = dict(phase="prepare", request=15, batch=16, resident_requests=15)
        initial = dict(oom=failure, counts=[16])
        save(first, initial)
        save(second, {"defer_capture": True})
        save(second.with_name("b16.json"), {"serial_us": 256})
        runs = [(self.key, first, initial, {}, 16), (self.key, second, {}, {16: 256}, None)]
        history = []
        with patch.object(audit, "fragments", return_value=runs), patch.object(audit, "KEYS", [self.key]), \
                patch.object(audit, "controls", return_value=[]), \
                patch.object(audit, "anchors", return_value={self.key: (None, sha(7))}):
            rows, _ = audit.collect(self.root, history)
            self.assertEqual(rows[-1]["status"], "measured")
            self.assertEqual(rows[-1]["native_serial_us"], 256)
            self.assertEqual(len(history), 1)
            self.assertTrue(history[0]["recovered"])
            self.assertEqual(history[0]["sha256"], audit.digest(first))
            self.assertEqual(history[0]["timing_sha256"], rows[-1]["native_sha256"])
            runs.append(runs[-1])
            with self.assertRaisesRegex(ValueError, "Two eligible"):
                audit.collect(self.root)

    def test_isolated_capacity(self):
        verify = self.fragment(grouped=False)
        self.assertEqual(verify()[1], {2: 11})
        save(self.root/"b2.json", dict(case(), serial_us=90))
        with self.assertRaisesRegex(ValueError, "Changed observation"):
            verify()

    def test_shared_pool_guard(self):
        verify = self.fragment()
        self.assertEqual(verify()[1], {2: 11})
        save(self.root/"group/b2.json", case())
        with self.assertRaisesRegex(ValueError, "Stale observation"):
            verify()

    def test_reject_original_after_rollback(self):
        verify = self.fragment(fallback=True)
        self.assertEqual(verify()[1], {2: 11})
        (self.root/"group/rejected.json").unlink()
        with self.assertRaisesRegex(ValueError, "Unverified request pool"):
            verify()

    def test_serial_only_and_unmarked(self):
        for update in ({"arm": "pipeline"}, {"unmarked_us": float("inf")}, {"unmarked_us": -1},
                       {"pair": True}, {"pair": 10}, {"marked_us": 1}):
            data = case()
            data["samples"][1].update(update)
            with self.assertRaises(ValueError):
                audit.elapsed(data, 2)
        for update in ({"serial_us": 1}, {"inputs_verified": False}, {"pairs": 20},
                       {"memory": dict(memory(), peak_bytes=2000)}):
            with self.assertRaises(ValueError):
                audit.elapsed(dict(case(), **update), 2)

    def test_private_prefix_and_consistent_retries(self):
        group = [request(i) for i in range(5)]
        seen = {}
        audit.requests(group, self.reference, self.key, seen)
        for index, field in ((0, "inputs_sha256"), (2, "ids_sha256"), (4, "output_sha256")):
            altered = deepcopy(group)
            altered[index][field] = sha(999)
            with self.assertRaises(ValueError):
                audit.requests(altered, self.reference, self.key, seen)
        group[4]["inputs_sha256"] = group[0]["inputs_sha256"]
        with self.assertRaisesRegex(ValueError, "Reused inputs"):
            audit.requests(group, self.reference, self.key, {})

    def test_explicit_failure_and_larger_inference(self):
        failed = dict(request=12, resident_requests=12, phase="prepare", batch=16,
                      error="OutOfMemoryError", message="CUDA out of memory")
        sample = dict(counts=[16], completed=[], cases=[], requests=[None]*12,
                      status="oom", oom=failed, not_run=[])
        self.assertEqual(audit.outcome(sample), 13)
        failures = [(13, "prepare", self.root/"run.json")]
        statuses = [audit.classify(b, {}, failures, 8)[0] for b in (12, 13, 14, 16)]
        self.assertEqual(statuses, ["missing", "oom", "not_run", "not_run"])
        retry = {14: (2.0, self.root/"b14.json", self.root/"run.json")}
        self.assertEqual(audit.classify(14, retry, failures, 8)[:2], ("measured", 2.0))
        self.assertEqual(audit.classify(16, retry, failures, 8)[0], "missing")
        self.assertEqual(audit.classify(16, {}, [(13, "postcheck", self.root)], 8)[0], "missing")

    def test_partial_group(self):
        failed = dict(request=2, resident_requests=2, phase="prepare", batch=3,
                      error="RuntimeError", message="CUDA error: out of memory")
        data = dict(counts=[2, 3, 5], completed=[2], cases=[case()], requests=[None]*2,
                    status="oom", oom=failed, not_run=[5])
        self.assertEqual(audit.outcome(data), 3)
        for update in ({"not_run": [3, 5]}, {"completed": [5]}, {"status": "ok"},
                       {"oom": dict(failed, message="CUDA error: invalid launch")}):
            with self.assertRaises(ValueError):
                audit.outcome(dict(data, **update))


if __name__ == "__main__":
    unittest.main()

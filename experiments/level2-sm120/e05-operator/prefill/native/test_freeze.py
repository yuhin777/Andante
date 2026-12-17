"""Synthetic full-roster regression cases for the pilot and confirmation boundary."""

import csv
from hashlib import sha256
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmark import COUNTS, PROTOCOL, order
import evaluate
import suite
from test_dispatch import case


def write(path, data):
    path.write_bytes(evaluate.encode(data))


def token(key):
    return sha256(key.encode()).hexdigest()


class FreezeTests(unittest.TestCase):
    """Exercise real files and both gates. No GPU access or measurement data."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.uuid = "synthetic-board"
        self.bundle = self.root / "bundle"
        self.selection = self.root / "selection.json"
        (self.bundle / "package4").mkdir(parents=True)
        write(self.bundle / "package4/sources.json", {})
        for name in suite.FILES:
            (self.bundle / name).write_text(name)
        write(self.bundle / "manifest.json", suite.inventory(self.bundle))
        self.pins = {k: suite.digest(self.bundle / k) for k in
                     ("benchmark.py", "operator_input.py", "convert.py", "dispatch.py")}
        # All repetitions are equal, so every bootstrap draw has this same median.
        fast = patch.object(evaluate, "band", lambda x: [x[0], x[0]])
        fast.start()
        self.addCleanup(fast.stop)
        self.generate("pilot")
        write(self.selection, evaluate.campaign(self.root, self.bundle, "pilot"))
        self.generate("confirm")

    def generate(self, phase):
        pilot = phase == "pilot"
        selection = None if pilot else evaluate.read(self.selection)
        jobs = []
        for name, args in suite.jobs(phase, False, self.uuid, selection):
            path = self.root / name
            offset = 0 if pilot else int(name.split("/")[1])
            for n in suite.LENGTHS if pilot else [int(name.split("/")[2])]:
                for m in suite.MODELS:
                    self.fixture(path / str(n) / m, phase, m, n, offset)
            jobs.append(dict(job=name, returncode=0, files=suite.inventory(path),
                             command=["python", "-u", "-B", *args, "--output", str(path)]))
        write(self.root / (phase + ".json"), dict(
            phase=phase, jobs=jobs, uuid=self.uuid, max_b=32, check=False,
            bundle_sha256=suite.validate(self.bundle),
            selection_sha256=None if pilot else suite.digest(self.selection)))

    def fixture(self, path, phase, m, n, offset):
        path.mkdir(parents=True)
        r = case(m, n == 131072)
        gpu = dict(uuid=self.uuid, sm=[12, 0], sms=170, gpu="NVIDIA GeForce RTX 5090")
        reps, warm, short, long = PROTOCOL[phase]
        r.update(schema="sm120.operator.v1", context=n, tier=phase, seed_offset=offset,
                 rows=1024, device=gpu, source_hashes=self.pins, cases=[], counts=[1, 2],
                 spare="one", request_pool="cyclic_private_prefixes",
                 conversion=dict(verified=True, history_bytes=0, samples_us=[1]*reps))
        if phase == "pilot":
            r.update(counts=list(COUNTS), capacity_stop=dict(
                batch=4, pool_size=3, free=2, required=3, reserve=1))
        validation = r["requests"][0]["validation"]
        r["requests"] = []
        for i in range(3):
            seed = (713 if m == "csa" else 20261210) + offset + i*97
            key = f"{m}/{n}/{seed}"
            # Hidden vectors may be shared across lengths and GLM/ERNIE.
            family = "glm" if m == "ernie" else m
            r["requests"].append(dict(
                validation=validation, seed=seed, contract=m, weights_sha256=token(m),
                hidden_sha256=token(f"{family}-{seed}"), inputs_sha256=token(key),
                ids_sha256=token(key+"ids"), results_sha256=token(key+"out"),
                checked_sha256=token(key+"out")))
        (path / "first.i32").write_bytes((f"{m}/{n}/{r['requests'][0]['seed']}ids").encode())
        r["ids"] = dict(sha256=suite.digest(path / "first.i32"))
        for b in (1, 2):
            row = dict(batch=b, pool=b+1, steady=True, verified=True, before=gpu, after=gpu,
                       finite_rows=b*1024, pairs=reps, warm_epochs=warm, windows=[short, long],
                       rows_per_window=[b*w*1024 for w in (short, long)], rows_after_window=b*1024,
                       samples=[dict(pair=i, arm=a, t0_us=0, first_qk_us=3, final_us=11,
                                     index_to_output_us=8, index_us=5, map_attention_us=3,
                                     unmarked_us=10+int(a == "pipeline"),
                                     window_us=[b*w*(10 if a == "serial" else 8)
                                                for w in (short, long)])
                                for i in range(reps) for a in order(i)])
            r["cases"].append(row)
            write(path / f"b{b}.json", row)
        write(path / "run.json", r)

    def plan(self):
        args = SimpleNamespace(output=self.root, phase="confirm", selection=self.selection,
                               uuid=self.uuid, check=False, quick=False, max_b=32, plan=True)
        with patch.object(suite, "ROOT", self.bundle), patch("builtins.print"):
            suite.run(args)

    def score(self):
        return evaluate.campaign(self.root, self.bundle, "confirm", self.selection)

    def change_record(self, phase, path, mutate):
        data = evaluate.read(path)
        mutate(data)
        write(path, data)
        stamp_path = self.root / (phase + ".json")
        stamp = evaluate.read(stamp_path)
        for job in stamp["jobs"]:
            folder = self.root / job["job"]
            if path.is_relative_to(folder):
                job["files"] = suite.inventory(folder)
        write(stamp_path, stamp)

    def test_valid_independent_inputs_and_shared_weights(self):
        self.plan()
        report = self.score()
        self.assertFalse(report["eligible"])
        self.assertEqual(len(report["held_out"]), 45)
        for value in report["held_out"].values():
            self.assertEqual(value["batch"], 2)
            self.assertEqual(value["b1_arm"], "serial")
            self.assertEqual(value["policy"], dict(steady="pipeline", finite="serial"))

    def test_service_export(self):
        report = self.score()
        with self.assertRaises(ValueError):
            evaluate.export_services(self.root, evaluate.read(self.selection))
        with self.assertRaises(ValueError):
            evaluate.export_services(self.root, dict(report, check=True))
        evaluate.export_services(self.root, report)
        with (self.root / "scored/by-input.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 45)
        for row in rows:
            raw = evaluate.read(self.root / row["raw"] / "run.json")
            self.assertEqual((raw["workload"], raw["context"], raw["seed_offset"]),
                             (row["profile"], int(row["length"]), int(row["offset"])))
            self.assertEqual(row["steady_policy"], "pipeline")
            self.assertEqual(float(row["steady_rows_s"]), 128000000)
            self.assertEqual(float(row["steady_rows_s_high"]), 128000000)
            self.assertEqual(float(row["conversion_us"]), 1)
        with self.assertRaises(FileExistsError):
            evaluate.export_services(self.root, report)

    def test_rehashed_selection_rejected_at_both_gates(self):
        original = self.selection.read_bytes()
        for field in ("policy", "batch", "summary", "plateau"):
            with self.subTest(field=field):
                self.selection.write_bytes(original)
                pilot = evaluate.read(self.selection)
                choice = pilot["chosen"]["131072"]
                if field == "policy":
                    choice["policies"]["kimi"]["finite"] = "pipeline"
                elif field == "batch":
                    choice["batch"] = 1
                elif field == "plateau":
                    choice["native_plateau_candidate"] = True
                else:
                    pilot["records"]["0/131072"]["kimi"]["cells"]["1"]["serial"]["unmarked_us"] = 99
                write(self.selection, pilot)
                # Updating the final stamp used to bypass the old file-hash check.
                stamp = evaluate.read(self.root / "confirm.json")
                stamp["selection_sha256"] = suite.digest(self.selection)
                write(self.root / "confirm.json", stamp)
                for gate in (self.plan, self.score):
                    with self.assertRaisesRegex(ValueError, "Selection differs"):
                        gate()

    def test_missing_raw_pilot(self):
        (self.root / "pilot/131072/kimi/b2.json").unlink()
        for gate in (self.plan, self.score):
            with self.assertRaisesRegex(ValueError, "missing raw"):
                gate()

    def test_wrong_pilot_ladder_and_pool(self):
        path = self.root / "pilot/131072/kimi/run.json"
        original = evaluate.read(path)
        for change in (dict(counts=[1, 2]), dict(spare="double"),
                       dict(request_pool="aliased"), dict(capacity_stop=None)):
            self.change_record("pilot", path, lambda r: r.update({**original, **change}))
            with self.assertRaises(ValueError):
                evaluate.campaign(self.root, self.bundle, "pilot")

    def test_reused_nonfirst_input_despite_distinct_seeds(self):
        folder = self.root / "confirm/300000/131072/131072/kimi"
        original = evaluate.read(folder / "run.json")
        for phase in ("pilot", "confirm/200000/131072"):
            source = evaluate.read(self.root / phase / "131072/kimi/run.json")["requests"][2]
            for key in ("inputs_sha256", "hidden_sha256"):
                with self.subTest(phase=phase, key=key):
                    def reuse(record):
                        record["requests"][1] = {**original["requests"][1], key: source[key]}
                    self.change_record("confirm", folder / "run.json", reuse)
                    with self.assertRaisesRegex(ValueError, "Reused .* across offsets"):
                        self.score()


if __name__ == "__main__":
    unittest.main()

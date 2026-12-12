"""Offline checks for the source and input identity of the Stage 2 CSA driver."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bench_stage2_csa as bench
import eval_stage2_csa as evaluator


class Stage2CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.root = Path(scratch.name)
        bench.main(["--suite", "all", "--rows", "1,3", "--locality-rows", "2",
                    "--generate-only", "--out-dir", str(cls.root / "captures")])

    def test_driver_bytes_and_hashes(self):
        run = self.root / "captures"
        env = json.loads((run / "env.json").read_bytes())
        self.assertTrue(env["generate_only"])
        sources = env["source_sha256"]
        for name, expected in (("bench_stage2_csa.py", Path(bench.__file__).read_bytes()),
                               ("eval_stage2_csa.py", Path(evaluator.__file__).read_bytes()),
                               ("attention_row_bench.cu", bench._HOST_ROW_CU.encode())):
            self.assertEqual((run / "sources" / name).read_bytes(), expected)
            self.assertEqual(sources[name], hashlib.sha256(expected).hexdigest())

    def test_inputs_without_gpu(self):
        files = list((self.root / "captures").glob("*/capture_meta/**/manifest.json"))
        self.assertEqual(len(files), 5)
        for path in files:
            meta = json.loads(path.read_bytes())
            shape = meta["shape"]
            self.assertEqual(shape["capacity_rows"], 1024)
            self.assertEqual(shape["prefix"], 3 if meta["suite"] == "sweep" else 2)
            tensors = meta["tensors"]
            for key in ("local", "extra", "lens", "counts", "table_main", "table_extra"):
                file = path.parent / tensors[key]["file"]
                self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), tensors[key]["sha256"])
            layout = meta["layout"]
            real = bench._generate_payload_tensors(
                max_rows=shape["prefix"], pool_main_pages=layout["pool_main_pages"],
                pool_extra_pages=layout["pool_extra_pages"],
                seed=20261211 + (0 if meta["suite"] == "sweep" else 31 * shape["prefix"]),
                out_dir=self.root / meta["case"])
            for key in ("pool_main", "pool_extra", "query", "sink"):
                self.assertFalse((path.parent / tensors[key]["file"]).exists())
                generated = self.root / meta["case"] / real[key]["file"]
                self.assertEqual(tensors[key]["sha256"], hashlib.sha256(generated.read_bytes()).hexdigest())

    def test_archived_capacity_and_override(self):
        archive = self.root / "captures/locality/capture_meta/q2_shared"
        original = json.loads((archive / "manifest.json").read_bytes())

        def predicted_capacity(shape, *options):
            args = evaluator.build_parser().parse_args([
                "predict-archived", "--profile", "unused", "--archive-dir", str(archive),
                "--out-dir", str(self.root / "predict"), *options])
            with patch.object(evaluator, "_load_json", return_value={**original, "shape": shape}), \
                 patch.object(evaluator, "_run_prefix_case", return_value={}) as call, \
                 patch.object(evaluator, "_write_json"), patch.object(evaluator, "ensure_engine_binary"), \
                 redirect_stdout(io.StringIO()):
                evaluator._cmd_predict_archived(args)
            return call.call_args.kwargs["capacity_rows"]

        self.assertEqual(predicted_capacity(original["shape"]), 1024)
        self.assertEqual(predicted_capacity({"rows": 2}), 2)
        self.assertEqual(predicted_capacity(original["shape"], "--capacity-rows", "8"), 8)
        with self.assertRaises(ValueError):
            predicted_capacity({"rows": 2, "capacity_rows": 1})

    def test_slot_mirror(self):
        for n in (84, 86):
            for width, seed in ((128, 42), (512, 43)):
                params = dict(num_rows=n, width=width, page_tokens=64, seed=seed)
                self.assertEqual(bench._build_locality_slots_fallback(**params),
                                 evaluator.build_locality_control_slots(**params))

    def test_modified_launcher_forces_rebuild(self):
        root = self.root / "build"
        root.mkdir()
        obj = root / "attention.o"
        obj.write_bytes(b"registered object")
        (root / "time_row.cu").write_bytes(b"timing source")
        build = dict(nvcc_bin=Path("nvcc"), sparse_dir=root, attention_o_src=obj,
                     registered_sha=bench._sha256_file(obj), build_dir=root, arch="sm_120a",
                     rebuild=False)

        def compile_output(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"binary")

        with patch.object(bench.subprocess, "check_output", return_value="v1"), \
             patch.object(bench.subprocess, "run", side_effect=compile_output):
            self.assertFalse(bench._build_launchers(**build)["reused"])
            self.assertTrue(bench._build_launchers(**build)["reused"])
            for name in ("attention_ref", "attention_timed"):
                (root / name).write_bytes(b"unexpected executable")
                self.assertFalse(bench._build_launchers(**build)["reused"])

    def test_offline_probe_summary_does_not_build(self):
        from probes import run_stage2_probes as probes

        folder = self.root / "summary"
        folder.mkdir()
        report = dict(total_functions=2)
        (folder / "sass_audit.txt").write_text(
            "# Stage 2b SM120 SASS Audit Summary\n" + json.dumps(report) + "\n\n## Disassembly\n")
        with patch.object(probes, "_find_cuda_tool", side_effect=AssertionError), \
             patch.object(probes, "_summarize_results", side_effect=StopIteration) as summary:
            with self.assertRaises(StopIteration):
                probes.main(["--out-dir", str(folder), "--skip-run"])
            self.assertEqual(summary.call_args.kwargs["sass_summary"], report)

    def test_reject_stale_probe(self):
        from probes import run_stage2_probes as probes

        folder = self.root / "stale"
        (folder / "build").mkdir(parents=True)
        (folder / "env.json").write_text(json.dumps({"probe_sha256": "wrong"}))
        (folder / "build/probe_stage2").write_bytes(b"wrong executable")
        with self.assertRaisesRegex(ValueError, "Probe binary"):
            probes.main(["--out-dir", str(folder), "--skip-build"])


if __name__ == "__main__":
    unittest.main()

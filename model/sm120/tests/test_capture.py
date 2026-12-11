"""End-to-end validation, mutation and CLI tests for model.sm120."""

from __future__ import annotations

import array
import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from .. import CaptureError, check_bundle, read_bundle, write_bundle
from .fixtures import (
    build_csa_spec,
    mutate_i32_array,
    scale_valid_i32_array,
    write_spec,
)

_TIMING_KEYS = {
    "cycles",
    "ms",
    "us",
    "ns",
    "duration",
    "duration_ms",
    "duration_us",
    "elapsed_ms",
    "latency",
    "clock_mhz",
    "core_mhz",
    "sm_count",
    "wave",
    "waves",
    "occupancy",
}


def _assert_no_timing_keys(test: unittest.TestCase, obj: object) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            test.assertNotIn(k, _TIMING_KEYS, f"Unexpected timing-like key {k!r} in report")
            _assert_no_timing_keys(test, v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_timing_keys(test, item)


class TestCSACapture(unittest.TestCase):
    def test_csa_tiny_two_page_tables(self):
        spec = build_csa_spec(
            batch=2,
            rows=8,
            first=28,
            page_tokens=4,
            window=8,
            top_k=6,
            ratio=4,
            slot_bytes=64,
            scale_bytes=8,
            endpoint="index_to_output",
            seed=17,
        )
        with TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "csa_tiny"
            write_spec(bundle_dir, spec)
            bundle = read_bundle(bundle_dir)
            table_main = bundle.array("table_main")
            # Leading 5 pages [0..4] are non-resident (-1) for both requests; pages 5..8 are resident.
            for req in range(2):
                self.assertEqual(list(table_main[req * 9 : req * 9 + 5]), [-1] * 5)
                self.assertTrue(all(p >= 0 for p in table_main[req * 9 + 5 : req * 9 + 9]))

            report = check_bundle(bundle)
            self.assertEqual(report["schema"], "andante.sm120.capture-report.v1")
            totals = report["totals"]
            self.assertEqual(totals["rows"], 16)
            # Every row sees 7..9 > top_k=6, so all 16 rows saturate at 6 compressed IDs.
            self.assertEqual(totals["valid_compressed_ids"], 16 * 6)
            self.assertEqual(totals["local_tokens"], 16 * 8)
            self.assertEqual(totals["distinct_pages"]["main"], 8)
            self.assertEqual(totals["payload_bytes"]["main"], 16 * 8 * 64)
            self.assertEqual(totals["payload_bytes"]["extra"], 16 * 6 * 64)
            self.assertEqual(totals["footer_bytes"]["total"], (16 * 8 + 16 * 6) * 8)
            _assert_no_timing_keys(self, report)

    def test_csa_production_constants(self):
        spec = build_csa_spec(
            batch=2,
            rows=8,
            first=2044,
            page_tokens=64,
            window=128,
            top_k=512,
            ratio=4,
            slot_bytes=576,
            scale_bytes=8,
            endpoint="complete",
            include_out=False,
            seed=99,
        )
        with TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "csa_prod"
            write_spec(bundle_dir, spec)
            bundle = read_bundle(bundle_dir)
            table_main = bundle.array("table_main")
            counts = list(bundle.array("counts"))
            # 33 pages per request: 29 leading -1 pages and 4 resident pages.
            for req in range(2):
                self.assertEqual(list(table_main[req * 33 : req * 33 + 29]), [-1] * 29)
                self.assertTrue(all(p >= 0 for p in table_main[req * 33 + 29 : (req + 1) * 33]))
            # first=2044 -> visible = [511, 511, 511, 512, 512, 512, 512, 513] -> truncated to 512.
            expected_counts = [511, 511, 511, 512, 512, 512, 512, 512] * 2
            self.assertEqual(counts, expected_counts)

            report = check_bundle(bundle)
            totals = report["totals"]
            self.assertEqual(totals["rows"], 16)
            self.assertEqual(totals["valid_compressed_ids"], sum(expected_counts))
            self.assertEqual(totals["local_tokens"], 16 * 128)
            self.assertEqual(totals["distinct_pages"]["main"], 8)
            self.assertEqual(totals["payload_bytes"]["main"], 16 * 128 * 576)
            self.assertEqual(totals["footer_bytes"]["main"], 16 * 128 * 8)
            # Distinct local tokens [1917, 2052) = 135 slots per request -> 270 slots total.
            # Each slot payload is 576 B = 18 sectors; footers cover 34 distinct 32-B sectors per request.
            self.assertEqual(totals["sectors_32b"]["main_payload"], 270 * 18)
            self.assertEqual(totals["sectors_32b"]["main_footer"], 68)
            self.assertGreater(totals["sectors_32b"]["extra_payload"], 0)
            self.assertGreater(totals["sectors_32b"]["extra_footer"], 0)

    def test_csa_consumer_only_endpoint(self):
        spec = build_csa_spec(
            batch=1,
            rows=4,
            first=0,
            page_tokens=4,
            window=8,
            top_k=4,
            ratio=4,
            slot_bytes=32,
            scale_bytes=8,
            endpoint="consumer_only",
            include_scores=False,
            include_out=True,
        )
        with TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "csa_consumer"
            write_spec(bundle_dir, spec)
            bundle = read_bundle(bundle_dir)
            self.assertEqual(list(bundle.array("counts")), [0, 0, 0, 1])
            self.assertEqual(list(bundle.array("lens")), [1, 2, 3, 4])
            report = check_bundle(bundle)
            self.assertEqual([s["name"] for s in report["stages"]], ["attend"])
            self.assertEqual(report["totals"]["valid_compressed_ids"], 1)
            self.assertEqual(report["totals"]["local_tokens"], 1 + 2 + 3 + 4)


class TestMutationsAndInvariance(unittest.TestCase):
    def _check_fails(self, spec: dict, expected_regex: str) -> None:
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "mut"
            write_spec(p, spec)
            with self.assertRaisesRegex(CaptureError, expected_regex):
                check_bundle(p)

    def test_mutation_a_changed_slot(self):
        base_csa = build_csa_spec(
            batch=1, rows=4, first=12, page_tokens=4, window=8, top_k=4, ratio=4, slot_bytes=64, scale_bytes=8
        )
        # Alter one extra[r, k].
        m_extra = copy.deepcopy(base_csa)
        arr = array.array("i")
        arr.frombytes(m_extra["arrays"]["extra"]["data"])
        mutate_i32_array(m_extra, "extra", 0, arr[0] ^ 1)
        self._check_fails(m_extra, r"Array 'extra' slot mismatch at row 0 .*slot 0\): expected \d+, got \d+")

        # Alter one local[r, w].
        m_local = copy.deepcopy(base_csa)
        arr_l = array.array("i")
        arr_l.frombytes(m_local["arrays"]["local"]["data"])
        mutate_i32_array(m_local, "local", 0, arr_l[0] ^ 1)
        self._check_fails(m_local, r"Array 'local' slot mismatch at row 0 .*slot 0\): expected \d+, got \d+")

        # Non-resident main page accessed by local.
        m_nonres = copy.deepcopy(base_csa)
        mutate_i32_array(m_nonres, "table_main", 3, -1)
        self._check_fails(m_nonres, r"Array 'table_main' non-resident page -1 at request 0 logical_page 3")

    def test_mutation_b_swapped_id_unit(self):
        base_csa = build_csa_spec(
            batch=1, rows=8, first=28, page_tokens=4, window=8, top_k=6, ratio=4, slot_bytes=64, scale_bytes=8
        )
        # CSA ids written in raw-token units (ids*4) while declared compressed_entry.
        m_csa_vals = copy.deepcopy(base_csa)
        scale_valid_i32_array(m_csa_vals, "ids", 4)
        self._check_fails(m_csa_vals, r"Array 'ids' out of range at row 0 .*expected in \[0, \d+\), got \d+")

        # CSA manifest unit label changed to an unexpected unit (ids and extra).
        m_csa_unit = copy.deepcopy(base_csa)
        m_csa_unit["arrays"]["ids"]["unit"] = "raw_token"
        self._check_fails(m_csa_unit, r"Array 'ids' has unit 'raw_token', expected 'compressed_entry'")

        m_csa_extra_unit = copy.deepcopy(base_csa)
        m_csa_extra_unit["arrays"]["extra"]["unit"] = "raw_token"
        self._check_fails(m_csa_extra_unit, r"Array 'extra' has unit 'raw_token', expected 'physical_slot'")

    def test_mutation_c_missing_producer_and_required_array(self):
        base_csa = build_csa_spec(
            batch=1, rows=4, first=8, page_tokens=4, window=8, top_k=4, ratio=4, slot_bytes=64, scale_bytes=8,
            endpoint="index_to_output",
        )
        # Remove stage 'map' from stages while 'extra' keeps producer 'map'.
        m_no_map = copy.deepcopy(base_csa)
        m_no_map["stages"] = [s for s in m_no_map["stages"] if s["name"] != "map"]
        self._check_fails(
            m_no_map,
            r"Stage sequence mismatch for csa/index_to_output.*array 'extra' declares unrecorded producer stage 'map'",
        )

        # Relabel 'extra' producer as 'input' on index_to_output.
        m_extra_input = copy.deepcopy(base_csa)
        m_extra_input["arrays"]["extra"]["producer"] = "input"
        self._check_fails(
            m_extra_input,
            r"Producer mismatch for array 'extra' on csa/index_to_output: expected producer 'map', got 'input'",
        )

        # Required array 'counts' absent.
        m_no_counts = copy.deepcopy(base_csa)
        del m_no_counts["arrays"]["counts"]
        for st in m_no_counts["stages"]:
            if st["name"] == "count":
                st["outputs"] = []
        self._check_fails(m_no_counts, r"Missing required array\(s\) for workload 'csa': \['counts'\]")

    def test_mutation_d_duplicate_physical_page(self):
        spec = build_csa_spec(
            batch=2, rows=8, first=28, page_tokens=4, window=8, top_k=6, ratio=4, slot_bytes=64, scale_bytes=8
        )
        arr = array.array("i")
        arr.frombytes(spec["arrays"]["table_main"]["data"])
        # Copy request 0's first resident page (index 5) into request 1 (index 9 + 5 = 14).
        mutate_i32_array(spec, "table_main", 14, arr[5])
        self._check_fails(
            spec,
            r"Duplicate resident physical page \d+ in 'table_main': "
            r"first seen at request 0 logical_page 5, repeated at request 1 logical_page 5",
        )

    def test_mutation_e_digest_stray_file_and_layout_rejections(self):
        spec = build_csa_spec(
            batch=1, rows=4, first=8, page_tokens=4, window=8, top_k=4, ratio=4, slot_bytes=64, scale_bytes=8
        )
        # Digest mismatch on disk.
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_digest"
            write_spec(p, spec)
            counts_path = p / "arrays/counts.bin"
            raw = bytearray(counts_path.read_bytes())
            raw[0] ^= 0xFF
            counts_path.write_bytes(bytes(raw))
            with self.assertRaisesRegex(CaptureError, r"SHA-256 digest mismatch.*counts"):
                read_bundle(p)

        # Stray file in bundle root and in arrays/.
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "stray_root"
            write_spec(p, spec)
            (p / "notes.txt").write_text("stray", encoding="utf-8")
            with self.assertRaisesRegex(CaptureError, r"Stray entry.*notes\.txt"):
                read_bundle(p)

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "stray_arrays"
            write_spec(p, spec)
            (p / "arrays/extra_junk.bin").write_bytes(b"1234")
            with self.assertRaisesRegex(CaptureError, r"Stray file.*extra_junk\.bin"):
                read_bundle(p)

        # Unknown / missing manifest key, bad dtype, size mismatch, NaN, and non-identifier array name.
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_manifest"
            write_spec(p, spec)
            manifest = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            manifest["extra_key"] = 1
            (p / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(CaptureError, r"unknown keys.*extra_key"):
                read_bundle(p)

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "missing_key"
            write_spec(p, spec)
            manifest = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            del manifest["mode"]
            (p / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(CaptureError, r"missing keys.*mode"):
                read_bundle(p)

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_size"
            write_spec(p, spec)
            counts_path = p / "arrays/counts.bin"
            counts_path.write_bytes(counts_path.read_bytes()[:-1])
            with self.assertRaisesRegex(CaptureError, r"Size mismatch.*counts"):
                read_bundle(p)

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_dtype"
            write_spec(p, spec)
            manifest = json.loads((p / "manifest.json").read_text(encoding="utf-8"))
            manifest["arrays"]["counts"]["dtype"] = "float16"
            (p / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(CaptureError, r"Unknown dtype 'float16'.*counts"):
                read_bundle(p)

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "nan_manifest"
            write_spec(p, spec)
            text = (p / "manifest.json").read_text(encoding="utf-8").replace('"first": 8', '"first": NaN')
            (p / "manifest.json").write_text(text, encoding="utf-8")
            with self.assertRaisesRegex(CaptureError, r"non-finite JSON constant"):
                read_bundle(p)

        bad_name = copy.deepcopy(spec)
        bad_name["arrays"]["bad-name"] = bad_name["arrays"].pop("counts")
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(CaptureError, r"not a valid Python identifier"):
                write_bundle(Path(tmp) / "x", **bad_name)

        # Bad case/layout constraints (bool as int, non-divisible rows).
        bad_bool = copy.deepcopy(spec)
        bad_bool["case"]["batch"] = True
        self._check_fails(bad_bool, r"positive int for case\.batch")

        bad_div = copy.deepcopy(spec)
        bad_div["case"]["first"] = 6
        self._check_fails(bad_div, r"first=6 must be divisible by layout\.ratio=4")

    def test_descriptive_invariance_and_no_timing(self):
        spec_a = build_csa_spec(
            batch=1,
            rows=4,
            first=8,
            page_tokens=4,
            window=8,
            top_k=4,
            ratio=4,
            slot_bytes=64,
            scale_bytes=8,
            backend={"name": "backend-a", "revision": "rev1", "kernels": {"attend": ["k1"]}},
            source={"revision": "abc", "driver": "driver_a.py", "command": "cmd_a"},
            device={"name": "GPU-A", "sms": 170},
        )
        spec_b = copy.deepcopy(spec_a)
        spec_b["backend"] = {"name": "backend-b", "revision": "rev2", "kernels": {"attend": ["k2", "k3"]}}
        spec_b["source"] = {"revision": "def", "driver": "driver_b.py", "command": "cmd_b"}
        spec_b["device"] = {"name": "GPU-B", "sms": 999, "uuid": "GPU-0000"}

        with TemporaryDirectory() as tmp:
            pa = Path(tmp) / "a"
            pb = Path(tmp) / "b"
            write_spec(pa, spec_a)
            write_spec(pb, spec_b)
            ra = check_bundle(pa)
            rb = check_bundle(pb)

            self.assertNotEqual(ra["manifest_sha256"], rb["manifest_sha256"])
            ra_core = {k: v for k, v in ra.items() if k != "manifest_sha256"}
            rb_core = {k: v for k, v in rb.items() if k != "manifest_sha256"}
            self.assertEqual(ra_core, rb_core)
            _assert_no_timing_keys(self, ra)


class TestCLISmoke(unittest.TestCase):
    def test_cli_endpoints_and_check(self):
        repo_root = Path(__file__).resolve().parents[3]
        cli = [sys.executable, "-B", "-m", "model.sm120"]

        ep = subprocess.run([*cli, "endpoints"], cwd=repo_root, capture_output=True, text=True, check=True)
        self.assertIn("csa complete available", ep.stdout)

        spec = build_csa_spec(
            batch=2,
            rows=8,
            first=28,
            page_tokens=4,
            window=8,
            top_k=6,
            ratio=4,
            slot_bytes=64,
            scale_bytes=8,
            endpoint="index_to_output",
            seed=17,
        )
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle_dir = tmp_path / "bundle"
            report_path = tmp_path / "report.json"
            write_spec(bundle_dir, spec)

            subprocess.run(
                [*cli, "check", str(bundle_dir), str(report_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            parsed = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["schema"], "andante.sm120.capture-report.v1")
            self.assertEqual(parsed["totals"]["rows"], 16)
            self.assertEqual(parsed["totals"]["valid_compressed_ids"], 16 * 6)
            _assert_no_timing_keys(self, parsed)

            # Open mode "x" must refuse overwriting an existing report.
            dup = subprocess.run(
                [*cli, "check", str(bundle_dir), str(report_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(dup.returncode, 0)

            # Dash '-' or omitted report writes report to stdout.
            stdout_run = subprocess.run(
                [*cli, "check", str(bundle_dir), "-"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(stdout_run.stdout), parsed)
            omitted_run = subprocess.run(
                [*cli, "check", str(bundle_dir)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(omitted_run.stdout), parsed)

            # Mutated bundle fails nonzero with offending array/row in stderr and creates no report.
            bad_spec = copy.deepcopy(spec)
            mutate_i32_array(bad_spec, "extra", 0, 999999)
            bad_dir = tmp_path / "bad_bundle"
            bad_report = tmp_path / "bad_report.json"
            write_spec(bad_dir, bad_spec)
            fail = subprocess.run(
                [*cli, "check", str(bad_dir), str(bad_report)],
                cwd=repo_root,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(fail.returncode, 0)
            self.assertIn("extra", fail.stderr)
            self.assertIn("row 0", fail.stderr)
            self.assertFalse(bad_report.exists())


if __name__ == "__main__":
    unittest.main()

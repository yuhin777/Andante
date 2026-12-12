"""Corrupt inputs must fail before simulation, even when array sizes match."""

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import footprints as fp


class FootprintTests(unittest.TestCase):
    def test_page_boundaries_and_holes(self):
        self.assertEqual(fp.page_slots([63, 64, 65], [9, 0]), (639, 0, 1))
        with self.assertRaises(ValueError):
            fp.page_slots([0], [-1])

    def test_bad_array(self):
        data = struct.pack("<ii", -1, 42)
        spec = dict(sha256=hashlib.sha256(data).hexdigest(), shape=[1, 2], file="ids", dtype="<i4")
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            (directory / "ids").write_bytes(data)
            self.assertEqual(next(fp.read_array(directory, spec, (1, 2))), (-1, 42))
            for change in (dict(file="../ids"), dict(dtype="<u4"), dict(shape=[2, 1]),
                           dict(sha256="0" * 64)):
                with self.assertRaises(ValueError):
                    fp.read_array(directory, {**spec, **change}, (1, 2))

    def test_mismatched_provenance(self):
        meta = dict(workload="csa", context=131072, rows=1024, batch=1, topk=512, mode="check",
                    inputs="prepared", replay_exact=True, seed=713, source_hashes={},
                    device=dict(name="NVIDIA GeForce RTX 5080", sms=84, capability=[12, 0]),
                    validation=dict(rows=1024, selected_score_bits_sha256="a" * 64,
                                    backend="FlashInfer SparseMLASm120Wrapper, DSV4 FP8, base-2 LSE"))
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            for change in (dict(seed=0), dict(mode="measure"), dict(replay_exact=False),
                           dict(source_hashes={"a": 1}), dict(validation={**meta["validation"],
                                                                       "backend": "other"})):
                (directory / "csa.json").write_text(json.dumps({**meta, **change}))
                with self.assertRaises(ValueError):
                    fp.reduce_capture(directory, fp.PROFILES["csa"], 131072, {})

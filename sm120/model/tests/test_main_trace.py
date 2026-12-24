"""CPU checks for the V11 Main input maps and the optional B=8 archive audit."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import Mock

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy" or os.environ.get("ANDANTE_EXPERIMENTS"):
        raise
    raise unittest.SkipTest("install NumPy to test AM11 map generation") from exc

from sm120.model.v11 import main_trace as trace


def sample(*ids):
    return np.tile(np.asarray(ids, dtype="<i4"), (1024, 1))


class MainTrace(unittest.TestCase):
    def test_identity_slots_and_head_passes(self):
        for profile, stride, passes, heads in (
            ("ax", 656, 1, 64), ("mistral", 656, 1, 64),
            ("kimi", 1152, 3, 96), ("dots_bf", 1152, 4, 128)
        ):
            with self.subTest(profile=profile):
                self.assertEqual(trace.GEOMETRY[profile][:3], (stride, passes, heads))
                addresses, maps = trace._physical(profile, 131072, 0, sample(0, 9, 1024))
                self.assertEqual(maps, {})
                self.assertEqual(addresses[7].tolist(), [0, 9 * stride, 1024 * stride])

    def test_glm_expansion_causal_tail_and_padding(self):
        addresses, maps = trace._physical("glm", 131072, 0, sample(1, 7))
        self.assertEqual(set(maps), {"mapped"})
        for row in (0, 1, 2, 3, 1023):
            visible = 131072 - 1024 + row + 1
            expected = [4, 5, 6, 7, 28, 29, 30, 31] + list(range(visible & ~3, visible))
            valid = addresses[row][addresses[row] != -1]
            self.assertEqual(valid.tolist(), [i * 528 for i in expected])
            padding = addresses[row, len(expected):].astype("<u4")
            self.assertTrue(np.all(padding == trace.INVALID))

    def test_ernie_disjoint_window(self):
        addresses, _ = trace._physical("ernie", 131072, 0, sample(0, 63))
        for row in (0, 1023):
            visible = 131072 - 1024 + row + 1
            expected = [0, 63] + list(range(visible - 128, visible))
            self.assertEqual(addresses[row].tolist(), [1152 * i for i in expected])

    def test_csa_two_page_tables_and_split_scales(self):
        addresses, maps = trace._physical("csa", 131072, 200713, sample(0, 1, 63, 64))
        self.assertEqual(maps["local"],
                         "5c91fe681563692193d30259a2fe46b7ccc793858925b54ecba3b501a1705e8e")
        self.assertEqual(addresses[0, 0], 7 * 37376 + 576)
        self.assertTrue(np.all(addresses[:, :128] < 18 * 37376))
        self.assertTrue(np.all(addresses[:, 128:] >= 18 * 37376))
        self.assertEqual(trace.footer(0), 64 * 576)
        self.assertEqual(trace.footer(63 * 576), 37376 - 8)
        self.assertEqual(trace.footer(37376), 37376 + 64 * 576)
        self.assertEqual(trace.footer(addresses[0, 130]), addresses[0, 128] + 37376 - 8)
        # This seed actually exercises a duplicate CUDA random sort key.
        pages = trace._pages(4096, 300726)
        self.assertEqual(pages[2475:2477].tolist(), [2298, 287])
        self.assertEqual(sorted(pages.tolist()), list(range(4096)))

    def test_sector_and_line_unions_against_byte_enumeration(self):
        for width in (528, 584, 656, 1152):
            for size in (32, 128):
                locations = []
                seen = set()
                for slot in (0, 1, 2, 6, 63, 64, 127, 187):
                    if width == 584:
                        page, lane = divmod(slot, 64)
                        first = page * 37376 + lane * 576
                        scales = page * 37376 + 64 * 576 + lane * 8
                        seen.update(i // size for i in range(scales, scales + 8))
                    else:
                        first = slot * width
                    locations.append(first)
                    seen.update(i // size for i in range(first, first + (576 if width == 584 else width)))
                self.assertEqual(trace._union(np.array(locations), width, size), size * len(seen))

    def test_reject_corruption_unknown_grid_and_bad_ids(self):
        for profile, ids in (("ax", (3, 2)), ("glm", (1, 1)), ("csa", (-1, 3)),
                             ("ernie", (0, 131072 - 1023 - 128))):
            with self.assertRaisesRegex(ValueError, "candidate"):
                trace._physical(profile, 131072, 200713, sample(*ids))
        with self.assertRaisesRegex(ValueError, "Unknown"):
            trace.build(Path("."), "csa", 131072, 99)
        path = Mock()
        path.read_bytes.return_value = b"changed"
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            trace._read(path, hashlib.sha256(b"original").hexdigest())


@unittest.skipUnless(os.environ.get("ANDANTE_EXPERIMENTS"), "set ANDANTE_EXPERIMENTS to audit B=8")
class Archive(unittest.TestCase):
    def test_request_zero_equals_native_b8(self):
        root = Path(os.environ["ANDANTE_EXPERIMENTS"])
        table = root / trace.SPACE / "20261221-serial-sweep/raw-check.csv"
        data = trace._read(table, "d2992d415b2bc90dfed93b5cb8e1487f912493e334d209d21267ccbce308935b")
        refs = trace._table(root / trace.COUNTERS, trace.COUNTERS_SHA)
        chain = hashlib.sha256()
        for row in csv.DictReader(io.StringIO(data.decode())):
            if int(row["batch"]) != 8:
                continue
            profile, length, offset = row["profile"], int(row["length"]), int(row["offset"])
            ref = refs.pop((profile, length, offset))
            raw = root / "level2-sm120" / row["raw"]
            timing = json.loads(trace._read(raw, row["digest"]))
            self.assertEqual(timing["batch"], 8)
            self.assertTrue(timing["inputs_verified"])
            name = "requests.json" if row["origin"] == "heldout" else "run.json"
            native = raw.with_name(name).read_bytes()
            chain.update(hashlib.sha256(native).digest())
            requests = json.loads(native)["requests"]
            self.assertGreaterEqual(len(requests), 8)
            path = root / trace.OP / "20261221-prepared-batch/gpu/artifacts/confirmed"
            run = path / str(offset) / str(length) / profile / "run.json"
            self.assertEqual(requests[0], json.loads(trace._read(run, ref["sha256"]))["requests"][0])
        self.assertFalse(refs)
        self.assertEqual(chain.hexdigest(),
                         "45be57a11da053717fedbdb3037caaf94dca8d6e9b221ee4e343ae9f83c965f4")

    def test_serialized_layout(self):
        root = Path(os.environ["ANDANTE_EXPERIMENTS"])
        data = trace.build(root, "glm", 131072, 200000)
        self.assertEqual(data[:4], b"AM11")
        self.assertEqual(trace.HEADER.unpack_from(data)[1:], (1024, 2176, 528, 1, 64, 131072, 200000))
        matrix = np.frombuffer(data, dtype="<u4", offset=32).reshape(1024, 2176)
        self.assertEqual(matrix[0, :4].tolist(), [160512, 161040, 161568, 162096])
        self.assertEqual(matrix[0, 2048], (131072 - 1024) * 528)
        self.assertTrue(np.all(matrix[0, 2049:] == 0xFFFFFFFF))


if __name__ == "__main__":
    unittest.main()

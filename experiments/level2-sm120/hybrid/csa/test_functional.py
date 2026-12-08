"""Small synthetic negatives for the paper evidence join."""

from hashlib import sha256
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import functional as f


class FunctionalTests(unittest.TestCase):
    def test_sample_coverage_and_exact(self):
        length = 256 * 1024
        work = f.dispatch(32, 1024, length)
        chunks = [dict(c, pdl=True) for c in work["chunks"]]
        self.assertEqual(f.check_chunks(chunks, length), work["visible_scores"])
        for field, value in (("fallback_rows", 1), ("fallback_rows", False),
                             ("first_row", 0), ("sample_tile_lanes", 0), ("pdl", False)):
            bad = [*chunks[:-1], dict(chunks[-1], **{field: value})]
            with self.subTest(field=field), self.assertRaises(ValueError):
                f.check_chunks(bad, length)
        with self.assertRaises(ValueError):
            f.check_chunks(chunks[:-1], length)

    def test_final_quartet_and_order(self):
        # The first incoming compressed Key becomes visible only at end=2052.
        ids = list(range(1, 513))
        local = list(range(4, 132))
        f.check_row(ids, local, ids, 0, 2052, 1920, ([None] * 3, [None] * 9))
        for bad, end in ((ids, 2051), (ids[:-1] + [511], 2052), (ids[::-1], 2052),
                         ([-1] + ids[1:], 2052)):
            with self.assertRaises(ValueError):
                f.check_row(bad, local, bad, 0, end, 1920, ([None] * 3, [None] * 9))

    def test_page_offsets_request_isolation_and_consistency(self):
        table = [None] * 2
        f.check_pages([0, 1, 66], [192, 193, 130], table, 2)
        self.assertEqual(table, [1, 0])
        for slot in (0, 128, 193, 256):
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                f.check_pages([0], [slot], table, 2)

    @patch.multiple(f, BATCH=1, ROWS=4, QUERIES=4)
    def test_binary_join_and_page_alias(self):
        # Four rows include one new Key and a sliding window crossing two pages.
        packed = lambda values: struct.pack(f"<{len(values)}i", *values)
        ids = [packed(range(i == 4, 512 + (i == 4))) for i in range(1, 5)]
        local = [packed(range(i, i + 128)) for i in range(1, 5)]
        expected = sha256(b"".join(a + b for a, b in zip(local, ids))).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            specs = {}

            def write(key, rows, width):
                data = b"".join(rows)
                path = folder / (key + ".bin")
                path.write_bytes(data)
                specs[key] = dict(file=path.name, dtype="<i4", shape=[4, width],
                                  bytes=len(data), sha256=sha256(data).hexdigest())
                return [specs[key]["sha256"]]

            hashes = dict(ids_sha256=write("ids", ids, 512), slots_sha256=write("extra", ids, 512))
            record = dict(local_sha256=write("local", local, 128)[0], selected_incoming=1)
            case = dict(first_query=2048, main_start=1920, pool_pages=[3, 9], tensors=specs,
                        identity=dict(replay_hashes=hashes), correctness=[record])
            self.assertEqual(f.check_tensors(folder, case, case), (expected, 1, [3, 9]))
            with self.assertRaisesRegex(ValueError, "incoming"):
                f.check_tensors(folder, case, dict(correctness=[dict(selected_incoming=0)]))
            # Update even the expected digests. The independent bijection check must still fail.
            aliased = [packed([v + 64 if v < 64 else v for v in struct.unpack("<512i", row)])
                       for row in ids]
            hashes["slots_sha256"] = write("extra", aliased, 512)
            with self.assertRaisesRegex(ValueError, "aliased"):
                f.check_tensors(folder, case, case)
            (folder / "ids.bin").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "layout"):
                f.check_tensors(folder, case, case)

    def test_dense_boundaries(self):
        a = dict(elements=1024 * 64 * 512, atol=.005, rtol=.03, relative_rms_limit=.05,
                 archive_miss_fraction_limit=.0001, archive_tolerance_misses=1,
                 fp8_weight_bound_violations=0, relative_rms=.01, rms=.001, max_abs=.002)
        dot = dict(dot_dtype="torch.float32", max_integer_partial_bound=2**24)
        record = dict(request=0, rows=1024, index_arithmetic=dot, attention=a)
        self.assertEqual(f.check_dense(record, 0), 2**24)
        for field, value in (("fp8_weight_bound_violations", 1), ("relative_rms", .05),
                             ("archive_tolerance_misses", 3356), ("rms", float("nan"))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                f.check_dense(dict(record, attention=dict(a, **{field: value})), 0)
        dot["max_integer_partial_bound"] += 1
        with self.assertRaises(ValueError):
            f.check_dense(record, 0)

    def test_stock_output_and_boundary(self):
        case = dict(identity={"seed": 713}, environment={}, lse_sha256="a" * 64)
        control = dict(identity=case["identity"], capture_sha256="b" * 64, environment={},
                       actual_lse_sha256=case["lse_sha256"], expected_lse_sha256=case["lse_sha256"],
                       results=dict(stock=dict(correct=True), weights_pair_vec=dict(correct=True)),
                       boundary="Preparation start through output")
        f.check_fair(control, case, "b" * 64, True)
        marked_arms = dict(control["results"], stock=dict(correct=True, index_to_output={}))
        for marked in (dict(control, index_boundary="external"), dict(control, results=marked_arms)):
            with self.assertRaisesRegex(ValueError, "uninstrumented"):
                f.check_fair(marked, case, "b" * 64, True)
        for field, value in (("actual_lse_sha256", "c" * 64), ("boundary", "Frozen IDs"),
                             ("results", {"stock": {"correct": True}}), ("identity", {"seed": 714})):
            with self.subTest(field=field), self.assertRaises(ValueError):
                f.check_fair(dict(control, **{field: value}), case, "b" * 64, True)


if __name__ == "__main__":
    unittest.main()

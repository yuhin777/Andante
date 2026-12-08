"""Synthetic unit tests. No device or archived data required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import calibrate as c
import hardware


class HardwareTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_metadata_round_trip(self):
        db = hardware.database()
        path = self.root / "db.json"
        path.write_text(json.dumps(db))
        self.assertEqual(hardware.load(path), hardware.default())
        self.assertEqual(set(r["category"] for r in db["parameters"].values()), set("ACD"))
        for k, v in [("unit", "us"), ("value", float("nan")), ("source", "")]:
            bad = hardware.database()
            bad["parameters"]["launch"][k] = v
            with self.assertRaises(ValueError):
                hardware.values(bad)

    def test_pairing_and_work_units(self):
        for name, threads, ops, expected in [("ffma_dep", 32, 8, 3), ("ffma_ind", 512, 512, 1/3)]:
            data = [dict(rep=r, loops=n, duration=37 + n * ops * 3, blocks=1, threads=threads,
                         work=n * ops, unit="cycles") for r in range(13) for n in (160, 32)]
            self.assertEqual(c.paired(name, data, 1), [expected] * 13)
            for invalid in (data[1:], data + data[:1], [dict(data[0], work=1)] + data[1:],
                            [dict(data[0], duration=1)] + data[1:]):
                with self.assertRaises(ValueError):
                    c.paired(name, invalid, 1)

    def test_decimal_ms_to_cycles(self):
        data = [dict(rep=r, loops=1, duration=2, blocks=5440, threads=256,
                     work=8 * (96 << 20), unit="ms") for r in range(13)]
        self.assertEqual(c.paired("dram_copy", data, 2000)[0], 8 * (96 << 20) / 4_000_000)
        data[0]["unit"] = "us"
        with self.assertRaises(ValueError):
            c.paired("dram_copy", data, 2000)

    def test_bank_and_issue_limits(self):
        hw = dict(hardware.default(), shared_scalar_bw=48)
        self.assertEqual(c.shared_rate(hw, 3), 48)
        self.assertEqual(c.shared_rate(hw, 4), 32)
        self.assertEqual(c.shared_rate(hw, words=4), 128)
        with self.assertRaises(ValueError):
            c.shared_rate(hw, 2, 4)

    def test_separate_probe_families(self):
        self.assertFalse(c.TRAIN & c.DEV)
        self.assertEqual(len(c.TRAIN), 16)
        self.assertEqual(c.DEV, {"shared_stride2", "shared_stride8", "shared_stride32", "shared_v4"})

    def test_supplement_is_closed(self):
        db = hardware.database()
        log = self.root / "validation.log"
        log.write_text("device=Other GPU SMs=170\nPASS\n")
        with self.assertRaises(ValueError):
            c.supplement(self.root, db)
        valid = [dict(probe=k, value="1.5", unit=db["parameters"][k]["unit"])
                 for _ in range(13) for k in c.INDEPENDENT]
        self.assertEqual(c.independent_samples(valid, db)["launch"], [1.5] * 13)
        for bad in (dict(probe="attention"), dict(unit="us"), dict(value="nan")):
            with self.assertRaises(ValueError):
                c.independent_samples([dict(valid[0], **bad)] + valid[1:], db)
        with self.assertRaises(ValueError):
            c.independent_samples(valid[:-1], db)


if __name__ == "__main__":
    unittest.main()

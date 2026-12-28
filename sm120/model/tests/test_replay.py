"""Check the Ports path on synthetic inputs and optional archived traffic."""

from dataclasses import replace
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from sm120.model.frontend.prefill import CONTINUOUS_PROFILES
from sm120.model.heap import trace_tiles
from sm120.model.prefill import LENGTHS, Board, simulate
from sm120.model.replay import ENGINE, Study, aggregate, checked, key, read


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["make", "-C", ENGINE.parent.parent, "all"], check=True)
        work = TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.mapping = Path(work.name) / "fixture.bin"
        cls.profile = CONTINUOUS_PROFILES["ax"]
        cls.board = Board(170, 2730, 118, 1071, 136, 325, 852, 6241., 1669.)
        cls.trace = trace_tiles(cls.profile, 131072, cls.board)

    def setUp(self):
        self.header = [0x31314D41, 1024, 2048, 656, 1, 64, 131072, 200000]
        # A deterministic, intentionally hot set of aligned records.
        row = struct.pack("<2048I", *(656 * j for j in range(2048)))
        self.mapping.write_bytes(struct.pack("<8I", *self.header) + row * 1024)
        self.args = (str(self.mapping), "1024", "2048", "512", "256")

    def simulate(self, flags, records=None, *, batch=1, overlap=True, **changes):
        records, grid = self.trace if records is None else records
        return simulate(ENGINE, self.board, self.profile, records, 800, batch=batch,
                        overlap=overlap, grid=replace(grid, **changes), join_cycles=853,
                        engine_args=flags)

    def test_ports_on_overlap(self):
        joint = self.simulate(self.args, batch=2)
        self.assertGreater(joint["mixed_cycles"], 0)
        self.assertGreater(joint["scan_joint"], 0)
        self.assertGreater(joint["main_joint"], 0)
        self.assertEqual(len(joint["wall_cycles"]), 4)
        self.assertLessEqual(joint["peak_l2"], 1 + 1e-10)
        self.assertLessEqual(joint["peak_dram"], 1 + 1e-10)

    def test_no_overlap(self):
        for batch in (1, 2):
            output = self.simulate(self.args, batch=batch, overlap=False)
            self.assertEqual(output["mixed_cycles"], 0)
            self.assertEqual(output["scan_joint"], 0)
            self.assertEqual(output["main_joint"], 0)

    def test_lite_lengths(self):
        profile = CONTINUOUS_PROFILES["mistral"]
        for length in (32768, 65536, 131072):
            groups = sum((n + 15) // 16 for n in range(length - 1016, length + 1, 8))
            records, grid = trace_tiles(profile, length, self.board, logical_heads=8)
            self.assertEqual(grid.query_bytes, 8 * 32 * 72)
            self.assertEqual(sum(tile[2] for tile in records), 128 * grid.query_bytes + 1088 * groups)
        self.assertEqual(LENGTHS, (131072, 262144, 524288, 1048576))
        for p, n in ((self.profile, 32768), (profile, 16384), (profile, 65536.0)):
            with self.assertRaisesRegex(ValueError, "Unsupported prefill length"):
                trace_tiles(p, n, self.board)

    def test_request_maps(self):
        self.profile = CONTINUOUS_PROFILES["mistral"]
        self.trace = trace_tiles(self.profile, 32768, self.board, logical_heads=8)
        header = struct.pack("<8I", 0x31314D41, 1024, 2048, 1152, 1, 16, 32768, 1)
        rows = [struct.pack("<2048I", *(1152 * (i + j * 2048) for i in range(2048)))
                for j in range(8)]
        self.mapping.write_bytes(header + rows[0] * 1024)
        other = self.mapping.with_name("second.bin")
        other.write_bytes(header + b"".join(rows) * 128)
        broadcast = self.simulate(self.args, batch=2)
        duplicate = self.simulate((*self.args, str(self.mapping)), batch=2)
        for result in (broadcast, duplicate):
            del result["seconds"]
        self.assertEqual(broadcast, duplicate)
        varied = self.simulate((*self.args, str(other)), batch=2)
        self.assertNotEqual(varied["kv_fills"], broadcast["kv_fills"])
        self.assertEqual(varied["kv_logical"], 1024 * 2048 * 1152)
        self.assertAlmostEqual(varied["main_l2"], broadcast["main_l2"], delta=.01)

    def test_reject_mismatched_maps(self):
        with self.assertRaisesRegex(RuntimeError, "one map per request"):
            self.simulate((*self.args, str(self.mapping)), batch=3)
        other = self.mapping.with_name("second.bin")
        data = bytearray(self.mapping.read_bytes())
        struct.pack_into("<I", data, 20, 96)  # Different Main head count, identical traffic.
        other.write_bytes(data)
        with self.assertRaisesRegex(RuntimeError, "incompatible request maps"):
            self.simulate((*self.args, str(other)), batch=2)
        # Same visit count and total byte count with padding in different bins.
        data = self.mapping.read_bytes()
        pad = struct.pack("<I", 0xffffffff)
        self.mapping.write_bytes(data[:32] + pad + data[36:])
        other.write_bytes(data[:-4] + pad)
        with self.assertRaisesRegex(RuntimeError, "incompatible request maps"):
            self.simulate((*self.args, str(other)), batch=2)

    def test_reject_mismatched_inputs(self):
        flags = self.args
        for bad in ((), ("--model", "v10"), ("--model", "v11-base", *flags),
                    flags[:-1], (*flags[:-1], "nan"), (*flags[:-1], "12x")):
            with self.assertRaises(RuntimeError):
                self.simulate(bad)
        for options in (dict(query_bytes=32), dict(id_bytes=4096), dict(ack_cycles=1)):
            with self.assertRaises(ValueError):
                self.simulate(flags, **options)
        records, grid = self.trace
        with self.assertRaises(ValueError):
            self.simulate(flags, ([(*r, 1.) for r in records], grid))
        with self.assertRaises(ValueError):
            self.simulate(flags, (records[:-1], grid))
        with self.mapping.open("r+b") as stream:
            stream.seek(24)
            stream.write(struct.pack("<I", 1048576))
        with self.assertRaisesRegex(RuntimeError, "scan length"):
            self.simulate(flags)

    def test_serial_and_async_handoffs(self):
        records, grid = self.trace
        for overlap in (True, False):
            result = self.simulate(self.args, batch=2, overlap=overlap)
            first, second = result["timeline"]
            self.assertEqual(result["peak_scans"], 170 if overlap else 128)
            self.assertAlmostEqual(result["scan_l2"], 2 * sum(t[2] for t in records), delta=.01)
            self.assertAlmostEqual(result["stores"], 256 * grid.id_bytes)
            self.assertEqual((result["joins"], result["admissions"]), (2, 256))
            for row in (first, second):
                self.assertAlmostEqual(row["joined"] - row["visible"], 853)
                self.assertLessEqual(row["joined"], row["consume"])
            self.assertEqual(first["scan"], 0)
            self.assertEqual(second["scan"], 0 if overlap else first["complete"])
            self.assertLessEqual(first["complete"], second["consume"])
            self.assertEqual(second["complete"], result["cycles"])

    def test_writer_and_key_boundaries(self):
        records, grid = self.trace
        body, retirement, ingress = records[-1]
        minimum = grid.ack_cycles + 8 * (11 * self.profile.k + 131) - 1
        self.simulate(self.args, (records[:-1] + [(body, minimum, ingress)], grid))
        for row in ((body, minimum - 1, ingress), (self.board.launch + 4096, retirement, ingress)):
            with self.assertRaisesRegex(RuntimeError, "invalid prefill"):
                self.simulate(self.args, (records[:-1] + [row], grid))

    def test_ratio_aggregation(self):
        rows = [dict(profile="ax", length=n, speedup=x)
                for n, values in [(1, [1, 4, 9]), (2, [4, 9, 16])] for x in values]
        self.assertAlmostEqual(aggregate(rows), 6)


@unittest.skipUnless(os.environ.get("ANDANTE_EXPERIMENTS"), "requires archived 5080 maps")
class MainCounters(unittest.TestCase):
    def test_isolated_5080(self):
        subprocess.run(["make", "-C", ENGINE.parent.parent, "all"], check=True)
        archive = Path(os.environ["ANDANTE_EXPERIMENTS"]) / "level2-sm120"
        study = Study(archive)
        root = archive / "e05-operator/results/20261224-v11/main"
        observed = read(checked(root / "bench.csv",
                                "a6d8972d57280167ad664a47f5c1c44646d35c33f7c7f2e05537dbd3eb3f9271"))
        holdout = checked(study.root / "20261224-v11/new/holdout.csv",
                          "57d711aae85bee0528dfa9772f3984f9d57267b7510fc5e8b30488cea268e819")
        expected = {key(r): r for r in read(holdout)}
        self.assertEqual(len(expected), 7)
        for row in observed:
            with self.subTest(profile=row["profile"]):
                path = checked(root / row["file"], row["map_sha256"])
                with path.open("rb") as stream:
                    _, rows, slots, width, passes, _, _, _ = struct.unpack("<8I", stream.read(32))
                # Keep the frozen arrival prior independent of measured times and counters.
                duration = rows * slots * width * passes * 2.73 / 911.4752071876343
                aux = study.aux[row["profile"]]
                args = [ENGINE, "solo", path, *aux]
                out = json.loads(subprocess.check_output(args, input=str(duration), text=True))
                ref = expected.pop(key(row))
                for field, value in out.items():
                    if field != "seconds":
                        self.assertAlmostEqual(value, float(ref[field]), delta=1e-12, msg=field)
                rd, wr, wb, cold = map(float, aux)
                predicted = (out["kv_rounded"] + out["id_bytes"] + rd, wr,
                             out["kv_fraction"] * out["kv_rounded"] + out["id_bytes"] + cold, wb)
                links = ("l2_read", "l2_write", "dram_read", "dram_write")
                for short, link, pred in zip(("lr", "lw", "dr", "dw"), links, predicted):
                    measured = (int(row["rep1_" + short]) + int(row["rep2_" + short])) / 2
                    self.assertEqual(measured, float(ref["obs_" + link + "_bytes"]))
                    self.assertAlmostEqual(pred, float(ref["pred_" + link + "_bytes"]), delta=.001)
                    self.assertAlmostEqual(100 * (pred / measured - 1),
                                           float(ref["err_" + link + "_bytes"]), delta=1e-10)
        self.assertFalse(expected)

"""Check the replay fixture's published query positions and odd result footprint."""
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent


@unittest.skipUnless(shutil.which("g++"), "fixture tests require a C++17 compiler")
class MsaFixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.build.cleanup)
        cls.fixture = Path(cls.build.name) / "fixture"
        subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off",
                        str(HERE / "fixture.cpp"), "-o", str(cls.fixture)], check=True)

    def test_query_positions_per_stream(self):
        cases = (
            # The final position of a four-block context is 511 for every decode stream.
            (1, 1, True, False, [511]),
            (1, 2, True, True, [511, 511]),
            # Consecutive prefill jobs advance within each logical stream.
            (8, 4, True, False, [384, 392, 400, 408]),
            (8, 4, True, True, [384, 384, 392, 392]),
            (1, 4, False, False, [384, 385, 386, 387]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for rows, jobs, full, distinct, expected in cases:
                with self.subTest(rows=rows, jobs=jobs, full=full, distinct=distinct):
                    subprocess.run([self.fixture, "prepare", tmp, "3", str(rows), "2",
                                    str(jobs), str(int(full)), "0", str(int(distinct))], check=True)
                    with (Path(tmp) / "input.bin").open("rb") as src:
                        descriptors = src.read(128 * jobs)
                    positions = [struct.unpack_from("<I", descriptors, 128 * job + 4)[0]
                                 for job in range(jobs)]
                    self.assertEqual(positions, expected)

    def test_empty_history_checks_odd_padding_and_sentinel(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            args = [tmp, "0", "1", "1", "1", "0", "0", "0"]
            subprocess.run([self.fixture, "prepare", *args], check=True)
            output = path / "output.bin"
            shutil.copyfile(path / "input.bin", output)
            (path / "scores0.bin").touch()
            (path / "copies0.bin").touch()
            ids_base = 0x100000
            with output.open("r+b") as data:
                data.seek(ids_base)
                data.write(struct.pack("<32I", 0, *([0xffffffff] * 31)))
            for arm in ("native", "idx"):
                subprocess.run([self.fixture, arm, *args], check=True, capture_output=True)
            for offset, original in ((64, 0xff), (128, 0xa5)):
                with self.subTest(offset=offset), output.open("r+b") as data:
                    data.seek(ids_base + offset)
                    data.write(b"\0")
                    data.flush()
                    for arm in ("native", "idx"):
                        result = subprocess.run([self.fixture, arm, *args], capture_output=True)
                        self.assertNotEqual(result.returncode, 0, f"{arm} accepted invalid byte {offset}")
                    data.seek(ids_base + offset)
                    data.write(bytes([original]))


if __name__ == "__main__":
    unittest.main()

"""Archive integrity checks for the RTX 5090 board inputs."""

from pathlib import Path
import tempfile
import unittest

import board


class BoardTests(unittest.TestCase):
    def test_provenance_and_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.json"
            board.write(path, dict(board={}))
            digest = board.sha(path)
            self.assertEqual(board.verified(path, digest), dict(board={}))
            with self.assertRaises(FileExistsError):
                board.write(path, {})
            path.write_text("{}")
            with self.assertRaises(ValueError):
                board.verified(path, digest)


if __name__ == "__main__":
    unittest.main()

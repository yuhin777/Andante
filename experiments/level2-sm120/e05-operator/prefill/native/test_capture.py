"""CPU-only checks for the device gate, sampling and pinned-source staging."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import capture
import stage


class CaptureTests(unittest.TestCase):
    def test_device_gate(self):
        device = ["measure", "NVIDIA GeForce RTX 5090", (12, 0), 170, "abc", "GPU-abc"]
        capture.check_mode(*device)
        capture.check_mode("check", "NVIDIA GeForce RTX 5080", (12, 0), 84, "abc", None)
        for i, value in [(1, "NVIDIA GeForce RTX 5080"), (1, "NVIDIA GeForce RTX 5090 D"),
                         (2, (10, 0)), (3, 84), (5, None), (5, "GPU-def")]:
            with self.subTest(field=i, value=value), self.assertRaises(ValueError):
                capture.check_mode(*device[:i], value, *device[i + 1:])

    def test_events(self):
        for marked in (False, True):
            torch, graph = Mock(), Mock()
            events = [Mock(), Mock(), Mock()] if marked else []
            for i, event in enumerate(events):
                event.elapsed_time.return_value = i + 1
            torch.cuda.Event.return_value.elapsed_time.return_value = 1
            stages = ["index", "attention"] if marked else ["total"]
            samples = capture.measure(torch, graph, stages, events)
            self.assertEqual(graph.replay.call_count, 31)
            for i, name in enumerate(stages):
                self.assertEqual(samples[name]["samples_us"], [1000 * (i + 1)] * 21)

    def test_stage_pinned_consumer_and_local_kernels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            source = path / "upstream.py"
            source.write_text("untrusted")
            output = path / "out"
            with self.assertRaisesRegex(ValueError, "source mismatch"):
                stage.stage(source, output)
            self.assertFalse(output.exists())
            expected = hashlib.sha256(source.read_bytes()).hexdigest()
            with patch.object(stage, "SGLANG_SHA256", expected):
                stage.stage(source, output)
            hashes = json.loads((output / "sources.json").read_text())
            self.assertEqual(hashes["dsa_sglang_upstream.py"], expected)
            self.assertEqual(set(hashes), {"batch.py", "prep.py", "reference.py", "capture.py",
                                           "dsa.py", "dsa_native.py", "dsa_sglang.py",
                                           "dsa_sglang_upstream.py"})
            for name, digest in hashes.items():
                self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()

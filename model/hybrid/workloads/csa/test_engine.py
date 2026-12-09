"""The common-engine CSA path must reproduce the serial calibrated schedule.

These tests compare `engine.evaluate` against `baseline.predict` on the same
inputs. They pin nothing of their own: the baseline is the reference, and the
baseline's own tests and the golden files pin that reference.
"""

import unittest

from model.hybrid.core import Hardware
from model.hybrid.workloads.csa import baseline
from model.hybrid.workloads.csa.engine import evaluate
from model.hybrid.workloads.csa.test_baseline import case


class TestEngineMatchesBaseline(unittest.TestCase):
    def test_serial_schedule_matches(self):
        hardware = Hardware.load("rtx5090")
        for k in (128, 512):
            with self.subTest(k=k):
                trace, calibration = case(k)
                reference = baseline.predict(trace, calibration)
                summary = evaluate(
                    hardware, calibration,
                    {"rows_per_request": 1024, "length": k * 1024},
                )
                self.assertEqual(summary.complete_cycles, reference["cycles"]["complete"])

                # Grids of one phase are contiguous in the schedule, so the
                # span from the first to the last equals the summed phase.
                by_phase = {}
                for grid, stage in zip(reference["launches"], summary.stages.values()):
                    phase = grid["phase"]
                    span = by_phase.setdefault(phase, [stage.start, stage.end])
                    span[0] = min(span[0], stage.start)
                    span[1] = max(span[1], stage.end)
                for phase, (start, end) in by_phase.items():
                    self.assertEqual(end - start, reference["cycles"][phase], phase)

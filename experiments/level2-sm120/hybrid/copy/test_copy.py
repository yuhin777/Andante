"""Prove that only the two calibration sizes can change the copy predictor."""

from copy import deepcopy
import unittest

import evaluate as driver
from model.hybrid import predict


def capture():
    rows = [dict(role="calibration" if size in driver.CALIBRATION else "holdout",
                 size_bytes=size, traffic_bytes=2 * size, elapsed_ms=[2 * size / 1e9] * 21)
            for size in (*driver.CALIBRATION, driver.HOLDOUT)]
    device = dict(name="NVIDIA GeForce RTX 5090", compute_capability="12.0", sm_count=170,
                  l2_bytes=96 * driver.MIB)
    return dict(device=device, schema="sm120-copy-v1", validated=True, cases=rows, samples=21, warmups=5)


class TestCopy(unittest.TestCase):
    def test_holdout_isolation(self):
        data = capture()
        job = driver.prepare(data)
        self.assertEqual(job["calibration"]["logical_gbs"], 1000)
        result = predict(job)
        observed = driver.score(data, result)
        self.assertAlmostEqual(observed["signed_error_pct"], 0, places=4)
        data["cases"][-1]["elapsed_ms"] = [2.0] * 21
        self.assertEqual(driver.prepare(data), job)
        self.assertNotEqual(observed, driver.score(data, result))
        data["cases"][-1]["elapsed_ms"] = []
        self.assertEqual(driver.prepare(data), job)
        with self.assertRaises(ValueError):
            driver.score(data, result)

    def test_integrity(self):
        data = capture()
        result = predict(driver.prepare(data))
        forged = deepcopy(result)
        forged["results"][0]["ms"]["complete"] *= 2
        with self.assertRaises(ValueError):
            driver.score(data, forged)
        data["cases"][0]["elapsed_ms"] = [0.75] * 21
        with self.assertRaises(ValueError):
            driver.score(data, result)

    def test_capture_contract(self):
        for changes in (dict(elapsed_ms=[1]*20), dict(traffic_bytes=10), dict(role="holdout"),
                        dict(elapsed_ms=[1]*20+[float("nan")]), dict(elapsed_ms=[True]*21)):
            data = capture()
            data["cases"][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                driver.prepare(data)
        data = capture()
        for changes in (dict(validated=False), dict(warmups=3), dict(cases=data["cases"][:-1]),
                        dict(device=dict(data["device"], sm_count=169))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                driver.prepare(dict(data, **changes))

    def test_range_and_duplicate_cases(self):
        for sizes in ([driver.CALIBRATION[0]], [driver.CALIBRATION[1]], [driver.HOLDOUT+1],
                      [driver.HOLDOUT]*2, []):
            job = driver.prepare(capture())
            job["inputs"]["sizes_bytes"] = sizes
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                predict(job)


if __name__ == "__main__":
    unittest.main()

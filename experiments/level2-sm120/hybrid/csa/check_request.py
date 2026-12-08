"""Check a complete CSA request against software-only and deliberately invalid variants."""

import argparse
from copy import deepcopy
from pathlib import Path

from replay import read, require
from model.hybrid import predict


def check(job):
    results = predict(job)["results"]
    require(len(results) == 21, "Expected all seven arms at three contexts")
    sw = deepcopy(job)
    del sw["inputs"]["schedules"]
    for key in ("selection", "consumer_ms", "sustained_gbs"):
        del sw["calibration"][key]
    expected = [r for r in results if r["design"] in ("B0", "B1")]
    require(predict(sw)["results"] == expected, "Joint services changed the software prediction")

    def reject(path, value):
        changed = deepcopy(job)
        current = changed
        for key in path[:-1]:
            current = current[key]
        current[path[-1]] = value
        try:
            predict(changed)
        except (ValueError, AssertionError):
            return
        raise ValueError(f"Accepted a changed {'/'.join(path)}")

    for name in ("P2", "P3"):
        path = ("inputs", "schedules", "128", name)
        incomplete = job["inputs"]["schedules"]["128"][name].copy()
        del incomplete["score_sum"]
        reject(path, incomplete)
        if name == "P3":
            reject(path, dict(incomplete, calibrated_first_grant=1))

    p3 = ("inputs", "schedules", "128", "P3")
    reject((*p3, "calibrated_first_grant"), 1)
    reject((*p3, "clock_scale"), 0.5)
    reject((*p3, "no_overlap"), True)
    reject(("calibration", "selection", "512", "scores"),
           job["inputs"]["schedules"]["256"]["P2"]["score_elements"])
    reject(("calibration", "consumer_ms", "128"), 0.001)
    reject(("inputs", "study", "profile"), "paper-e3")
    reject(("inputs", "traces", "128", "identity", "gpu"), "other")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    check(read(parser.parse_args().request))
    print("Verified six software arms and rejected ten mismatched requests")

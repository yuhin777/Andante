"""Freeze the arbitration choice using only the training cohorts."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from validate import TARGETS, require


def select(scores):
    with scores.open() as f:
        rows = list(csv.DictReader(f))
    require(all(r["case"].startswith("train") for r in rows), "selection needs training scores")
    require(len({(r["case"], r["delay_pct"], r["model"]) for r in rows}) == len(rows), "duplicate rows")
    selected = {}
    for method in ("equal_client", "per_source"):
        sample = [r for r in rows if r["model"] == method and abs(int(r["delay_pct"])) < 100]
        require(len(sample) == 225 and {int(r["split"]) for r in sample} == {42, 84, 128}, "incomplete")
        def signed(k, s):
            return mean(float(r[k+"_error_pct"]) for r in s)
        heavy = [r for r in sample if r["layout"] in ("CC", "PC") and
                 int(r["delay_pct"]) == int(r["i_math"]) == int(r["a_math"]) == 0]
        require(len(heavy) == 6, "missing saturation controls")
        selected[method] = dict(
            mape=[mean(abs(float(r[k+"_error_pct"])) for r in sample) for k in TARGETS],
            bias=[signed(k, sample) for k in TARGETS],
            minority_bias=[signed("index" if n < 85 else "main",
                                  [r for r in heavy if int(r["split"]) == n]) for n in (42, 84, 128)])
    old, new = (selected[m]["mape"] for m in ("equal_client", "per_source"))
    adopt = (max(selected["equal_client"]["minority_bias"]) < -5 and
             mean(old[:2])-mean(new[:2]) >= 1 and old[0] > new[0] and old[1] > new[1]
             and new[2] <= old[2]+1)
    choice = "per_source" if adopt else "equal_client"
    residual = max(map(abs, selected[choice]["bias"][:2]))
    return dict(choice=choice, scores_sha256=sha256(scores.read_bytes()).hexdigest(),
                targets=TARGETS, minority_splits=[42, 84, 128], methods=selected,
                check_residual_by_split=residual > 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    print(json.dumps(select(parser.parse_args().scores), indent=2))

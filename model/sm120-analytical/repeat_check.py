"""Test control repeatability at unchanged hardware parameters, without refitting."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import controls
import hardware


def study(first, second, h):
    a,b = [controls.evaluate(d/"controls.csv", d/"controls.log", h) for d in (first, second)]
    changes = []
    for p,q in zip(a["points"], b["points"], strict=True):
        if p["id"] != q["id"] or p["predicted_us"] != q["predicted_us"]:
            raise ValueError("prediction or workload drift")
        changes.append(dict(id=p["id"], ratio=q["measured_us"]/p["measured_us"],
                            disjoint=abs(q["measured_us"]-p["measured_us"])>3*(p["mad_us"]+q["mad_us"])))
    axes = {}
    for axis in ("tile","depth","locality","competitor"):
        pairs = []
        for p,q in zip(a["pairs"][axis], b["pairs"][axis], strict=True):
            if (p["left"],p["right"]) != (q["left"],q["right"]):
                raise ValueError("pair drift")
            if None not in (p["correct"],q["correct"]):
                pairs.append(dict(left=p["left"],right=p["right"],first=p["measured_ratio"],
                                  second=q["measured_ratio"],
                                  flipped=(p["measured_ratio"]-1)*(q["measured_ratio"]-1)<0))
        axes[axis] = dict(both_significant=len(pairs), flips=sum(p["flipped"] for p in pairs), pairs=pairs)
    return dict(elapsed_mape=[r["elapsed"]["mape"] for r in (a,b)],
                slowdown_mape=[r["slowdown"]["mape"] for r in (a,b)],
                direction_accuracy=[r["direction_accuracy"] for r in (a,b)],
                median_ratio=median(r["ratio"] for r in changes), mean_abs_change=mean(abs(r["ratio"]-1) for r in changes),
                disjoint=sum(r["disjoint"] for r in changes), points=changes, axes=axes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("first","second","hardware"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    print(json.dumps(study(args.first, args.second, hardware.load(args.hardware)), indent=2))

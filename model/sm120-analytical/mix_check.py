"""Independent issue hypothesis test. No timings are exported as parameters."""
import csv
import itertools
import json
from pathlib import Path
from statistics import mean, median
import sys

import hardware


def compare(path, h):
    if (path/"check.log").read_text().strip() != "PASS NVIDIA GeForce RTX 5090 mixed tensor and scalar arithmetic":
        raise ValueError("invalid result")
    with (path/"mix.csv").open() as f:
        data = list(csv.DictReader(f))
    rows = []
    for k, w, phase in itertools.product((64, 16), (4, 8, 16), range(4)):
        raw = [r for r in data if (int(r["K"]), int(r["warps"]), int(r["phase"])) == (k,w,phase)]
        if sorted(int(r["rep"]) for r in raw) != list(range(13)):
            raise ValueError("incomplete experiment")
        observed = median(float(r["cycles"]) for r in raw)
        tensor = (16*w/h["fp4_rate" if k == 64 else "bf16_rate"]) if phase != 1 else 0.
        scalar = 96*w if phase else 0.
        compute = scalar/h["ffma_rate"]
        before = max(tensor, compute)
        after = max(tensor+scalar/h["issue_rate"], compute)
        rows.append(dict(k=k, warps=w, phase=phase, cycles=observed, before=before, after=after,
                         old_ape=abs(before/observed-1), ape=abs(after/observed-1)))
    return dict(points=rows, mixed={key: mean(r[key] for r in rows if r["phase"] in (2,3))
                                   for key in ("old_ape", "ape")})


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1]), hardware.load(sys.argv[2])), indent=2))

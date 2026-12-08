"""Report shared atomic slopes and withheld intermediate lengths, outside calibration."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
from statistics import median


def study(root):
    if ((root/"check.log").read_text().strip() != "PASS NVIDIA GeForce RTX 5090 shared atomic counts"
            or (root/"histogram.cu").read_bytes() != (Path(__file__).parent/"probes/histogram.cu").read_bytes()):
        raise ValueError("unverified shared histogram run")
    groups = [(n,c,s) for n,c,s in product((384,1024),(1,2,4,8,32,256),(1,32))
              if s == 1 or 1 < c <= 8]
    data = {}
    with (root/"probe.csv").open() as f:
        for row in csv.DictReader(f):
            k = tuple(int(row[x]) for x in ("threads","cells","stride","rounds","rep"))
            if k in data or not 0 < int(row["median_cycles"]) <= int(row["max_cycles"]):
                raise ValueError("duplicate or invalid reading")
            data[k] = int(row["median_cycles"])
    records = []
    for g in groups:
        values = [[data.pop(g+(n,r)) for n in (1,9,33)] for r in range(13)]
        slopes = [(c-a)/32 for a,b,c in values]
        forecasts = [a+8*s for (a,b,c),s in zip(values,slopes,strict=True)]
        obs = median(b for a,b,c in values)
        records.append(dict(threads=g[0],cells=g[1],stride=g[2],cycles_per_round=median(slopes),
                            low=min(slopes),high=max(slopes),observed_9=obs,predicted_9=median(forecasts),
                            ape=abs(median(forecasts)/obs-1)))
    if data:
        raise ValueError("unrecognized shared histogram input")
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(json.dumps(study(p.parse_args().root), indent=2))

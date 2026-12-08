"""Independent CTA and warp allocation envelopes with two reserved geometries."""
import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

import hardware


def read(root):
    from calibrate import rows
    if (root/"check.log").read_text().strip() != "PASS NVIDIA GeForce RTX 5090 uniform CTA stores":
        raise ValueError("invalid CTA marker check")
    values = {}
    for line in rows(root/"probe.csv"):
        if list(line) != "threads blocks rep microseconds mhz".split():
            raise ValueError("invalid CTA fields")
        k = tuple(int(line[x]) for x in ("threads","blocks","rep"))
        cost = float(line["microseconds"])*float(line["mhz"])
        if not 0 < cost < float("inf") or k in values:
            raise ValueError("invalid or duplicate CTA result")
        values[k] = cost
    if values.keys() != set(product((32,128,384,1024),(1,85,170,680,5440,43520),range(13))):
        raise ValueError("incomplete CTA marker grid")
    return values


def calibrate(root, db):
    from calibrate import record, verify_probe
    verify_probe(root, db, "dispatch", "dispatch.cu")
    values = read(root)
    for threads, key in ((32, "cta_rate"), (1024, "warp_rate")):
        items = 1 if key=="cta_rate" else 32
        rates = [(43520-5440)*items/(values[threads,43520,rep]-values[threads,5440,rep])
                 for rep in range(13)]
        record(db, key, rates, "dispatch/probe.csv#"+str(threads),
               "Paired large-grid work delta per device cycle from 32-node graph replays",
               f"{threads} threads per CTA, one lane writes a marker, 5440 to 43520 CTAs")


def validate(root,h):
    values = read(root)
    cases = []
    for t,b in product((32,128,384,1024),(1,85,170,680,5440,43520)):
        if t in (32,1024) and b >= 5440:
            continue
        y = median(values[t,b,r] for r in range(13))
        floor = max(b/h["cta_rate"], b*(t//32)/h["warp_rate"])
        pred = h["launch"] + max(floor, h["l2_latency"])
        cases.append(dict(threads=t,ctas=b,cycles=y,predicted=pred,ape=abs(pred/y-1),
                          absolute_us=abs(pred-y)/h["mhz"]))
    return dict(cases=cases,mape=mean(x["ape"] for x in cases))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("hardware", type=Path)
    args = p.parse_args()
    print(json.dumps(validate(args.root, hardware.load(args.hardware)), indent=2))

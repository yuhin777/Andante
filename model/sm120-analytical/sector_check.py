"""Assess synthetic warp references and unique sector demand. Never import workload data."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
from statistics import mean, median

import hardware


def load(root, cache, middle):
    if not (root/"check.log").read_text().strip().endswith("cache=."+cache):
        raise ValueError("wrong load cache mode")
    for row in (root/"SHA256SUMS").read_text().splitlines():
        digest, name = row.split()
        if name != Path(name).name or sha256((root/name).read_bytes()).hexdigest() != digest:
            raise ValueError("inconsistent manifest")
    with gzip.open(root/"sector.sass.gz", "rt") as f:
        code = f.read()
    suffix = ".STRONG." + ("GPU" if cache=="cg" else "SM")
    if any(code.count("LDG.E"+width+suffix) != 48 for width in ("", ".U16", ".128")):
        raise ValueError("expected six kernels with eight loads for each width")
    if (root/"build.log").read_text().count("0 bytes spill stores, 0 bytes spill loads") != 19:
        raise ValueError("unexpected spills")
    rows = defaultdict(dict)
    with (root/"probe.csv").open() as f:
        for row in csv.DictReader(f):
            b,w,d,p = [int(row[k]) for k in ("blocks","warps","lane_bytes","pitch_bytes")]
            key = row["regime"], b,w,d,p,row["layout"],row["dependency"]
            idx = int(row["rep"])
            value = float(row["median_cycles"])
            unique = w * d * 8
            if (idx in rows[key] or not 0 < value <= float(row["max_cycles"]) < math.inf or
                    int(row["unique_sectors"]) != unique or int(row["rounds"])*2*w*d != 8192
                    or int(row["issued_sectors"]) != unique*(1 if row["layout"]=="full" else 2)):
                raise ValueError("invalid synthetic series")
            rows[key][idx] = value
    expected = set()
    for r,p,dep in itertools.product(["middle"] if middle else ["warm","stream"],
                                      (128,576,768), ("independent","chain")):
        for w,d in itertools.product((1,8), (2,4,16)):
            for layout in (("full","half") if w==1 else ("full","half","paired")):
                expected.add((r,170,w,d,p,layout,dep))
                if w == 1 and d == 16 and r != "stream":
                    expected.add((r,1,w,d,p,layout,dep))
    if rows.keys()!=expected or any(s.keys()!=set(range(9)) for s in rows.values()):
        raise ValueError("incomplete synthetic grid")
    return {k:median(v.values()) for k,v in rows.items()}


def compare(root, h):
    # Project both sector hypotheses with the original independent L2 rates.
    # Only transiting bursts whose pressure remains in the middle footprint
    # enter this contrast. They are kept separate by cache policy.
    cases = []
    for cache in ("cg","ca"):
        data = load(root/("sector-"+cache), cache, False)
        data.update(load(root/("mid-"+cache), cache, True))
        for (r,b,w,d,p,l,dep),cycles in sorted(data.items()):
            same = data[r,b,w,d,p,"full",dep]
            independent = data[r,b,w,d,p,l,"independent"]
            entry = dict(cache=cache, regime=r, blocks=b, warps=w, width=d, pitch=p, layout=l,
                         dependency=dep, cycles=cycles, layout_ratio=cycles/same,
                         chain_ratio=cycles/independent)
            if r=="middle" and dep=="independent":
                for policy in ("unique","issued"):
                    sectors = w*d*8*(2 if policy=="issued" and l!="full" else 1)
                    predicted = max(h["l2_latency"], sectors*h["l2_latency"]/h["mlp"],
                                    b*sectors*32/h["l2_scatter_bw"])
                    entry[policy] = dict(predicted=predicted, ape=abs(predicted/cycles-1))
            cases.append(entry)
    summary = []
    for cache,w in itertools.product(("cg","ca"), (1,8)):
        rows = [x for x in cases if x["cache"]==cache and x["warps"]==w
                and x["blocks"]==170 and "unique" in x and x["layout"]!="full"]
        summary.append(dict(cache=cache,warps=w,n=len(rows),
                            **{k:mean(x[k]["ape"] for x in rows) for k in ("unique","issued")}))
    return dict(summary=summary, cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("db", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = compare(args.root, hardware.load(args.db))
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["summary"])

"""Compare alternative instructions-in-flight bounds on independent aligned streams."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

import hardware


def compare(path, h):
    if ((path/"check.log").read_text().strip() != "PASS NVIDIA GeForce RTX 5090 vector reads and all lane sums"
            or (path/"vector.cu").read_bytes() != (Path(__file__).parent/"probes/vector.cu").read_bytes()):
        raise ValueError("unverified vector probe")
    samples = {}
    with (path/"probe.csv").open() as f:
        for row in csv.DictReader(f):
            k = tuple(int(row[i]) for i in ("mib","blocks","warps","words","depth","rep"))
            if k in samples:
                raise ValueError("duplicate vector observation")
            samples[k] = float(row["median_cycles"])
    cases = []
    for mib,b,w,width,depth in product((32,512), (32,170), (4,8), (1,4), (1,3,6)):
        key = mib,b,w,width,depth
        observed = median(samples.pop(key+(j,)) for j in range(9))
        sectors = w*4*width*depth
        footprint = min(mib<<20, b*sectors*32*512)
        cold = footprint > h["l2_bytes"]
        lat = h["dram_latency" if cold else "l2_latency"]
        bw = min(h["l2_bw"], h["fabric_bw"], h["dram_bw"] if cold else float("inf"))
        def estimate(per):
            return max(lat, sectors*lat/min(h["mlp"], w*depth*per), b*sectors*32/bw)
        cases.append(dict(geometry=key, footprint=footprint, measured_cycles=observed,
                          scalar=estimate(4), vector=estimate(4*width),
                          scalar_ape=abs(estimate(4)/observed-1),
                          vector_ape=abs(estimate(4*width)/observed-1)))
    if samples:
        raise ValueError("unexpected vector observation")
    return dict(cases=cases, **{k:mean(r[k] for r in cases) for k in ("scalar_ape","vector_ape")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("hardware", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.path, hardware.load(args.hardware)), indent=2))

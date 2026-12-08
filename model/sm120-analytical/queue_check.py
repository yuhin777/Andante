"""Test a closed-queue alternative on independent unsaturated dependent chains."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

from calibrate import loaded
import hardware


def response(population, delay, service):
    """Single exponential server with a nonqueued delay, one customer per warp."""
    if type(population) is not int or population <= 0 or min(delay,service) <= 0:
        raise ValueError("positive population and service required")
    queue = 0
    for n in range(1,population+1):
        residence = service * (1+queue)
        queue = n * residence / (delay+residence)
    return delay+residence


def study(root, h):
    # Reuse the raw identity and completeness verifier. Its scratch estimates
    # must never overwrite the independent database passed to this study.
    loaded(root, hardware.database())
    with (root/"probe.csv").open() as f:
        rows = list(csv.DictReader(f))
    report = {}
    for mib, kind in ((8,"l2"),(512,"dram")):
        points = []
        # The 32-warp endpoint supplied the capacity. Hold it out here.
        for warps in (1,2,4,8,16):
            key = (mib, 1, 170, warps)
            obs = [float(r["max_cycles"]) for r in rows if
                   tuple(int(r[k]) for k in ("mib","words_per_step","blocks","warps")) == key]
            observed = median(obs)
            service = 170*32*32/h[kind+"_scatter_bw"]
            delay = h[kind+"_latency"]
            forecasts = dict(envelope=max(delay,warps*service),
                             queue=response(warps,delay,service))
            points.append(dict(warps=warps,measured=observed,cycles=forecasts,
                               ape={k:abs(v/observed-1) for k,v in forecasts.items()},
                               absolute_us={k:abs(v-observed)/h["mhz"] for k,v in forecasts.items()}))
        report[kind] = dict(points=points, mape={k:mean(p["ape"][k] for p in points)
                                               for k in ("envelope","queue")})
    return report


def bursts(root, h):
    if ((root/"check.log").read_text().strip() != "PASS NVIDIA GeForce RTX 5090 dependent bursts and lane sums"
            or (root/"burst.cu").read_bytes() != (Path(__file__).parent/"probes/burst.cu").read_bytes()):
        raise ValueError("unverified burst capture")
    with (root/"probe.csv").open() as f:
        records = {}
        for r in csv.DictReader(f):
            key = tuple(int(r[k]) for k in ("mib","warps","depth","rep"))
            if key in records or not 0 < float(r["median_cycles"]) <= float(r["max_cycles"]) < float("inf"):
                raise ValueError("invalid burst sample")
            records[key] = float(r["max_cycles"])
    report = {}
    for mib,kind in ((8,"l2"),(512,"dram")):
        points = []
        for w,d in product((2,4,8,16),(1,2,4)):
            obs = median(records.pop((mib,w,d,r)) for r in range(9))
            delay = h[kind+"_latency"]
            service = d*170*32*32/h[kind+"_scatter_bw"]
            estimates = dict(envelope=max(delay,w*service), queue=response(w,delay,service))
            points.append(dict(warps=w,depth=d,observed=obs,cycles=estimates,
                               absolute_us={k:abs(v-obs)/h["mhz"] for k,v in estimates.items()},
                               ape={k:abs(v/obs-1) for k,v in estimates.items()}))
        report[kind] = dict(points=points, mape={k:mean(p["ape"][k] for p in points)
                                               for k in ("envelope","queue")})
    if records:
        raise ValueError("extra burst samples")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("database", type=Path)
    p.add_argument("--bursts", action="store_true")
    a = p.parse_args()
    print(json.dumps((bursts if a.bursts else study)(a.root,hardware.load(a.database)),indent=2))

"""Compare warm prefix-load slopes with independent L2 credit hypotheses."""
import argparse
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from statistics import median

import hardware


ARMS = ("stride_cg", "consecutive_cg", "stride_ca", "consecutive_ca")
GRIDS = (1, 170)
WARPS = (1, 4, 8)
STEPS = (64, 256, 1024)
REPS = range(9)
FIELDS = "arm blocks warps steps rep cta sm cycles ns registers".split()


def verify(root):
    files = set()
    for line in (root/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if (name != Path(name).name or name in files or
                sha256((root/name).read_bytes()).hexdigest() != digest):
            raise ValueError("invalid prefix load manifest")
        files.add(name)
    required = {"prefix_load.cu", "prefix_load", "prefix_load.sass.gz", "environment.txt",
                "build.log", "check.log", "probe.csv"}
    if not required <= files or (root/"prefix_load.cu").read_bytes() != (
            Path(__file__).parent/"probes/prefix_load.cu").read_bytes():
        raise ValueError("missing evidence or mismatched prefix load source")
    if (root/"check.log").read_text().strip() != (
            "PASS NVIDIA GeForce RTX 5090 prefix loads, all lane sums and SM placements"):
        raise ValueError("unverified prefix load endpoints")
    if (root/"build.log").read_text().count("0 bytes spill stores, 0 bytes spill loads") != 4:
        raise ValueError("expected four spill-free kernels")
    with gzip.open(root/"prefix_load.sass.gz", "rt") as f:
        bodies = re.split(r"Function\s*:\s*", f.read())[1:]
    seen = set()
    for body in bodies:
        name = body.split()[0]
        match = re.search(r"prefix_loadIL3Arm([0-3])E", name)
        if not match:
            raise ValueError(f"unknown prefix load kernel {name}")
        arm = ARMS[int(match[1])]
        suffix = "GPU" if arm.endswith("_cg") else "SM"
        loads = re.findall(r"\bLDG\.[A-Z0-9_.]+", body)
        if arm in seen or loads != ["LDG.E.STRONG."+suffix]*8:
            raise ValueError(f"duplicate or unexpected scalar loads in {name}: {loads}")
        seen.add(arm)
    if seen != set(ARMS):
        raise ValueError("incomplete prefix load disassembly")


def read(root):
    verify(root)
    launches, registers = {}, {}
    with (root/"probe.csv").open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != FIELDS:
            raise ValueError("invalid prefix load header")
        for blocks, warps, rep, k, j in product(GRIDS, WARPS, REPS, range(3), range(4)):
            arm = ARMS[(rep+k+j) % 4]
            steps = STEPS[(rep+k) % 3]
            key = arm, blocks, warps, steps, rep
            seen, ticks, clocks = set(), [], []
            for cta in range(blocks):
                row = next(reader, None)
                if not row or len(row) != len(FIELDS):
                    raise ValueError(f"missing or malformed CTA in {key}")
                b, w, n, i, c, sm, cycles, ns, regs = map(int, row[1:])
                if (row[0], b, w, n, i, c) != (*key, cta):
                    raise ValueError(f"unexpected CTA or launch order in {key}")
                if (sm < 0 or sm in seen or min(cycles, ns, regs) <= 0 or
                        registers.setdefault(arm, regs) != regs):
                    raise ValueError(f"invalid interval, placement or register count in {key}")
                seen.add(sm)
                ticks.append(cycles)
                clocks.append(1000*cycles/ns)
            launches[key] = dict(rep=rep, steps=steps, median_cycles=median(ticks),
                                 max_cycles=max(ticks), clock_mhz=median(clocks), registers=regs)
        if next(reader, None) is not None:
            raise ValueError("unexpected extra prefix load samples")
    return launches


def spread(values):
    x = list(values)
    m = median(x)
    return dict(median=m, mad=median(abs(v-m) for v in x), minimum=min(x), maximum=max(x))


def forecast(h, blocks, sectors):
    trip = h["l2_latency"]
    local = max(trip, sectors*trip/h["mlp"])
    device = blocks*32*sectors/h["l2_scatter_bw"]
    return dict(local_cycles=local, device_cycles=device, cycles=max(local, device))


def compare(root, h):
    if (h["sms"], h["warp_size"]) != (170, 32):
        raise ValueError("incompatible prefix load hardware")
    launches = read(root)
    cases, slopes, contrasts = [], {}, []
    for blocks, warps, arm in product(GRIDS, WARPS, ARMS):
        runs = [launches[arm, blocks, warps, n, rep] for rep in REPS for n in STEPS]
        short, long = [], []
        for rep in REPS:
            a, b, c = (launches[arm, blocks, warps, n, rep]["median_cycles"] for n in STEPS)
            short.append((b-a)/192)
            long.append((c-b)/768)
        if min(long) <= 0:
            raise ValueError(f"nonpositive long slope in {(blocks, warps, arm)}")
        slopes[blocks, warps, arm] = long
        unique = 32*warps
        counts = dict(unique=unique, issued=unique*(8 if arm.startswith("stride") else 1))
        case = dict(blocks=blocks, warps=warps, arm=arm, sectors=counts,
                    short=spread(short), long=spread(long), short_by_rep=short, long_by_rep=long,
                    clock_mhz=spread(r["clock_mhz"] for r in runs), launches=runs)
        if arm.endswith("_cg"):
            case["prediction"] = {k: forecast(h, blocks, s) for k, s in counts.items()}
            case["observed_over_predicted"] = {
                k: median(long)/v["cycles"] for k, v in case["prediction"].items()}
        cases.append(case)
    for blocks, warps in product(GRIDS, WARPS):
        for test, ref in ((0, 1), (2, 3), (0, 2), (1, 3)):
            a, b = (slopes[blocks, warps, ARMS[i]] for i in (test, ref))
            contrasts.append(dict(blocks=blocks, warps=warps, test=ARMS[test], reference=ARMS[ref],
                                  delta=spread(x-y for x, y in zip(a, b)),
                                  ratio=spread(x/y for x, y in zip(a, b))))
    return dict(unit="CTA cycles per eight-load step", cases=cases, contrasts=contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--database", required=True, type=Path)
    args = parser.parse_args()
    report = compare(args.root, hardware.load(args.database))
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for x in report["cases"]:
        print(x["blocks"], x["warps"], x["arm"], "short", x["short"]["median"],
              "long", x["long"]["median"], "MAD", x["long"]["mad"],
              {k: v["cycles"] for k, v in x.get("prediction", {}).items()})

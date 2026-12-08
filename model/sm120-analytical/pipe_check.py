"""Check paired BF16 update slopes against the existing phase service model."""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

import hardware
from phases import _service


ARMS = ("reg", "shared", "shared_fb", "convert", "convert_fb")
PAIRS = (1, 2, 4)
STEPS = (64, 256, 1024)
REPS = range(9)
SMS = 170
FIELDS = "arm pairs steps rep cta sm cycles ns registers median_cycles max_cycles".split()


def verify(root):
    files = set()
    for row in (root/"SHA256SUMS").read_text().splitlines():
        digest, name = row.split()
        if (name != Path(name).name or name in files or
                sha256((root/name).read_bytes()).hexdigest() != digest):
            raise ValueError("inconsistent pipe manifest")
        files.add(name)
    if not {"probe.csv", "check.log", "build.log"} <= files:
        raise ValueError("missing pipe evidence")
    if (root/"check.log").read_text().strip() != (
            "PASS NVIDIA GeForce RTX 5090 paired updates, all lane fragments and SM placements"):
        raise ValueError("invalid pipe validation marker")
    if (root/"build.log").read_text().count("0 bytes spill stores, 0 bytes spill loads") != 15:
        raise ValueError("expected fifteen spill-free specializations")


def read(root):
    verify(root)
    launches = {}
    registers = {}
    with (root/"probe.csv").open(newline="") as f:
        rows = csv.reader(f)
        if next(rows, None) != FIELDS:
            raise ValueError("invalid pipe header")
        for pairs, arm, rep, slot in product(PAIRS, ARMS, REPS, range(3)):
            steps = STEPS[(slot+rep) % 3]
            key = arm, pairs, steps, rep
            cycles, clocks, seen = [], [], set()
            for cta in range(SMS):
                row = next(rows, None)
                if not row or len(row) != len(FIELDS):
                    raise ValueError(f"missing or malformed CTA in {key}")
                p, n, r, block, sm, ticks, ns, regs, mid, peak = map(int, row[1:])
                if (row[0], p, n, r, block) != (*key, cta):
                    raise ValueError(f"unexpected launch order or CTA in {key}")
                if (sm < 0 or sm in seen or min(ticks, ns, regs) <= 0 or
                        registers.setdefault((arm, pairs), regs) != regs):
                    raise ValueError(f"invalid timing, placement or register count in {key}")
                seen.add(sm)
                cycles.append(ticks)
                clocks.append(1000*ticks/ns)
                if cta == 0:
                    summary = mid, peak
                elif summary != (mid, peak):
                    raise ValueError(f"inconsistent launch summaries in {key}")
            cycles.sort()
            if summary != (cycles[SMS//2], cycles[-1]):
                raise ValueError(f"wrong median or maximum in {key}")
            launches[key] = dict(rep=rep, slot=slot, steps=steps, registers=regs,
                                 median_cycles=mid, max_cycles=peak, clock_mhz=median(clocks),
                                 max_over_median=peak/mid)
        if next(rows, None) is not None:
            raise ValueError("unexpected extra samples")
    return launches


def structural(h, arm, pairs):
    # Per CTA step. Two halfword loads occupy the same banks as two word
    # loads, adding one 128-byte service round per warp over useful bytes.
    work = dict(bf16=16, shared=0)
    args = dict(chain=h["bf16_latency"]/pairs, scalar_loads=0, bank_extra=0)
    if arm == "shared":
        work.update(other=8*4, shared=8*(1024+256))
        args.update(scalar_loads=16)
    elif arm == "convert":
        work.update(other=8*(4+2+4+2), ffma=8*4, shared=8*(1024+128))
        args.update(scalar_loads=16, bank_extra=8)
    elif arm != "reg":
        raise ValueError("no independent model for a feedback-dependent gather")
    return dict(work=work, limits=args, predicted=_service(h, work, **args))


def spread(values):
    x = list(values)
    m = median(x)
    return dict(median=m, mad=median(abs(v-m) for v in x), minimum=min(x), maximum=max(x))


def compare(root, h):
    launches = read(root)
    cases, slopes = [], {}
    for arm, pairs in product(ARMS, PAIRS):
        runs = [launches[arm, pairs, n, rep] for rep in REPS for n in STEPS]
        series = []
        for rep in REPS:
            a, b, c = (launches[arm, pairs, n, rep]["median_cycles"] for n in STEPS)
            short, long = (b-a)/192, (c-b)/768
            series.append(dict(rep=rep, short=short, long=long, difference=short-long))
        case = dict(arm=arm, pairs=pairs, registers=runs[0]["registers"],
                    clock_mhz=spread(x["clock_mhz"] for x in runs),
                    max_over_median=spread(x["max_over_median"] for x in runs),
                    slopes=series, launches=runs)
        for k in ("short", "long", "difference"):
            case[k] = spread(x[k] for x in series)
        # The first length cycles across repetitions. Retain the three
        # scheduling cohorts separately to expose possible order effects.
        case["long_by_first_length"] = {
            n: spread(x["long"] for x in series if STEPS[x["rep"] % 3] == n)
            for n in STEPS}
        measured = case["long"]["median"]
        if measured <= 0:
            raise ValueError(f"nonpositive median long slope for {arm} {pairs}")
        slopes[arm, pairs] = measured
        if not arm.endswith("_fb"):
            case.update(structural(h, arm, pairs))
            case["ape"] = abs(case["predicted"]/measured-1)
        cases.append(case)
    for case in cases:
        arm, pairs = case["arm"], case["pairs"]
        value = slopes[arm, pairs]
        case["over_one_pair"] = value/slopes[arm, 1]
        if arm != "reg":
            ref = {"shared": "reg", "convert": "shared"}.get(arm, arm.removesuffix("_fb"))
            case.update(reference=ref, over_reference=value/slopes[ref, pairs],
                        minus_reference=value-slopes[ref, pairs])
    mape = {arm: mean(x["ape"] for x in cases if x["arm"] == arm)
            for arm in ("reg", "shared", "convert")}
    return dict(unit="CTA cycles per paired step across eight warps", mape=mape, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("db", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = compare(args.root, hardware.load(args.db))
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    for x in result["cases"]:
        print(x["arm"], x["pairs"], "short", x["short"]["median"], "long", x["long"]["median"],
              "MAD", x["long"]["mad"], "predicted", x.get("predicted"), "ratio", x.get("over_reference"))
    print("MAPE", result["mape"])

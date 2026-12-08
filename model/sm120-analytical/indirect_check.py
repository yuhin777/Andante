"""Validate synthetic indirect loads and compare paired CTA cycle slopes."""
import argparse
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from statistics import median


ARMS = ("direct", "generic", "early", "late")
SPANS = (64, 2048)
GROUPS = (1, 4)
LENGTHS = (64, 256, 1024)
REPS = range(9)
SMS = 170
FIELDS = "arm rows groups steps rep cta sm cycles ns registers median_cycles max_cycles".split()


def verify(root):
    files = set()
    for line in (root/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if (name != Path(name).name or name in files or
                sha256((root/name).read_bytes()).hexdigest() != digest):
            raise ValueError("invalid indirect manifest")
        files.add(name)
    required = {"indirect.cu", "indirect.sass.gz", "build.log", "probe.csv", "check.log"}
    if not required <= files:
        raise ValueError("missing indirect evidence")
    if (root/"check.log").read_text().strip() != (
            "PASS NVIDIA GeForce RTX 5090 indirect loads, all lane groups and SM placements"):
        raise ValueError("invalid indirect validation marker")
    if (root/"build.log").read_text().count("0 bytes spill stores, 0 bytes spill loads") != 9:
        raise ValueError("expected eight spill-free kernels and an initializer")
    with gzip.open(root/"indirect.sass.gz", "rt") as f:
        functions = re.split(r"Function\s*:\s*", f.read())[1:]
    seen = set()
    for body in functions:
        name = body.split()[0]
        if "indirect" not in name:
            continue
        match = re.search(r"indirectIL3Arm([0-3])ELj([14])E", name)
        if not match:
            raise ValueError(f"unknown indirect specialization {name}")
        arm, groups = map(int, match.groups())
        counts = tuple(len(re.findall(r"\b"+op+r"\b", body))
                       for op in (r"LDG\.E\.U16", r"LD\.E\.U16", r"LDS\.64"))
        expected = (16, 0, 0) if arm == 0 else (0, 16, 0 if arm == 1 else 16)
        if counts != expected or (arm, groups) in seen:
            raise ValueError(f"unexpected LDG, LD, LDS counts or duplicate {name}: {counts}")
        seen.add((arm, groups))
    if seen != set(product(range(4), GROUPS)):
        raise ValueError("incomplete indirect disassembly")


def read(root):
    verify(root)
    launches, registers = {}, {}
    with (root/"probe.csv").open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != FIELDS:
            raise ValueError("invalid indirect header")
        for span, groups, rep, k, j in product(SPANS, GROUPS, REPS, range(3), range(4)):
            arm = ARMS[(rep+k+j) % 4]
            steps = LENGTHS[(rep+k) % 3]
            key = arm, span, groups, steps, rep
            seen, cycles, clocks = set(), [], []
            for cta in range(SMS):
                row = next(reader, None)
                if not row or len(row) != len(FIELDS):
                    raise ValueError(f"missing or malformed CTA in {key}")
                r, g, n, i, b, sm, ticks, ns, regs, mid, peak = map(int, row[1:])
                if (row[0], r, g, n, i, b) != (*key, cta):
                    raise ValueError(f"unexpected CTA or launch order in {key}")
                if (sm < 0 or sm in seen or min(ticks, ns, regs) <= 0 or
                        registers.setdefault((arm, groups), regs) != regs):
                    raise ValueError(f"invalid interval, placement or register count in {key}")
                if cta == 0:
                    summary = mid, peak
                elif summary != (mid, peak):
                    raise ValueError(f"inconsistent CTA summaries in {key}")
                seen.add(sm)
                cycles.append(ticks)
                clocks.append(1000*ticks/ns)
            cycles.sort()
            if summary != (cycles[SMS//2], cycles[-1]):
                raise ValueError(f"incorrect launch summary in {key}")
            launches[key] = dict(steps=steps, rep=rep, length_slot=k, arm_slot=j, registers=regs,
                                 median_cycles=mid, max_cycles=peak, clock_mhz=median(clocks))
        if next(reader, None) is not None:
            raise ValueError("unexpected extra indirect samples")
    return launches


def spread(values):
    x = list(values)
    m = median(x)
    return dict(median=m, mad=median(abs(v-m) for v in x), minimum=min(x), maximum=max(x))


def compare(root):
    launches = read(root)
    cases, slopes, contrasts = [], {}, []
    for span, groups, arm in product(SPANS, GROUPS, ARMS):
        runs = [launches[arm, span, groups, n, rep] for rep in REPS for n in LENGTHS]
        series = []
        for rep in REPS:
            a, b, c = (launches[arm, span, groups, n, rep]["median_cycles"] for n in LENGTHS)
            short, long = (b-a)/192, (c-b)/768
            series.append(dict(rep=rep, short=short, long=long, difference=short-long))
        case = dict(rows=span, groups=groups, arm=arm, registers=runs[0]["registers"],
                    clock_mhz=spread(x["clock_mhz"] for x in runs),
                    max_over_median=spread(x["max_cycles"]/x["median_cycles"] for x in runs),
                    slopes=series, launches=runs)
        for field in ("short", "long", "difference"):
            case[field] = spread(x[field] for x in series)
        slopes[span, groups, arm] = [x["long"] for x in series]
        cases.append(case)

    def pair(test, ref):
        pairs = list(zip(slopes[test], slopes[ref]))
        if any(min(a, b) <= 0 for a, b in pairs):
            raise ValueError(f"nonpositive long slope in {test} or {ref}")
        delta = [a-b for a, b in pairs]
        ratio = [a/b for a, b in pairs]
        contrasts.append(dict(test=test, reference=ref, delta=spread(delta), ratio=spread(ratio),
                              paired_deltas=delta, paired_ratios=ratio))

    for span, groups in product(SPANS, GROUPS):
        for arm, ref in (("generic", "direct"), ("early", "generic"), ("late", "early"),
                         ("late", "direct")):
            pair((span, groups, arm), (span, groups, ref))
    for span, arm in product(SPANS, ARMS):
        pair((span, 4, arm), (span, 1, arm))
    for groups, arm in product(GROUPS, ARMS):
        pair((2048, groups, arm), (64, groups, arm))
    return dict(unit="CTA cycles per 16-load step across eight warps", cases=cases,
                contrast_key=["rows", "groups", "arm"], contrasts=contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = compare(args.root)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for x in report["cases"]:
        print(x["rows"], x["groups"], x["arm"], "short", x["short"]["median"],
              "long", x["long"]["median"], "MAD", x["long"]["mad"])
    for x in report["contrasts"]:
        print(x["test"], "vs", x["reference"], "delta", x["delta"]["median"],
              "ratio", x["ratio"]["median"])

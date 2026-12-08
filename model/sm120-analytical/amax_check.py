"""Check the shared atomicMax probe and compare independent service scenarios."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from statistics import median

import hardware


SMS = 170
ARMS = tuple(product((1, 2, 4), (1, 7), (0, 1), (0, 1)))
WIDE = tuple(product((4, 8, 16), (3, 5), (0, 1), (0, 1)))
STEPS = (1, 8, 32)
REPS = range(9)
FIELDS = "lanes chunks private join steps rep cta sm cycles ns registers".split()


def geometry(lanes, chunks, private):
    """Enumerate requested words, counting same-word atomic contenders separately."""
    width = 32//lanes
    addresses, banks = Counter(), Counter()
    rounds = 0
    for warp, group, vc, half in product(range(8), range(2), range(chunks), range(2)):
        base = ((warp*28 if private else 0) + group*14 + vc*2 + half)*width
        words = [base + lane//lanes for lane in range(32)]
        occupancy = Counter(word % 32 for word in words)
        if len(occupancy) != width or set(occupancy.values()) != {lanes}:
            raise ValueError("unexpected bank aliasing within a warp")
        rounds += max(occupancy.values())
        addresses.update(words)
        banks.update(occupancy)
    updates = 256*4*chunks
    fan_in = lanes*(1 if private else 8)
    if (len(addresses)*fan_in != updates or set(addresses.values()) != {fan_in} or
            max(addresses)*4 >= 52*1024 or sum(banks.values()) != updates):
        raise ValueError("invalid shared atomic geometry")
    return dict(warp_instructions=32*chunks, lane_updates=updates, words=len(addresses),
                updates_per_word=fan_in, bank_updates=[banks[i] for i in range(32)],
                busiest_bank=max(banks.values()), warp_bank_rounds=rounds)


def service(h, geo, join):
    if (h["sms"], h["warp_size"], h["shared_banks"], h["bank_word"]) != (SMS, 32, 32, 4):
        raise ValueError("incompatible shared atomic hardware")
    issue = geo["warp_instructions"]/h["issue_rate"]
    # All scenarios charge one read and one write per lane update.
    def cycles(rounds):
        return max(issue, 2*rounds*128/h["shared_bw"]) + join*h["barrier"]
    # Read and write traffic conserves bytes, while a bank can retire at most
    # one conflicting lane of a warp instruction per service round.
    concurrent = max(geo["lane_updates"]/32, geo["warp_bank_rounds"]/2)
    return dict(bank_floor=cycles(concurrent),
                payload=cycles(geo["lane_updates"]/32), packed_banks=cycles(geo["busiest_bank"]),
                warp_serial=cycles(geo["warp_bank_rounds"]))


def verify(root, arms):
    files = set()
    for line in (root/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if (name != Path(name).name or name in files or
                sha256((root/name).read_bytes()).hexdigest() != digest):
            raise ValueError("invalid shared atomic manifest")
        files.add(name)
    required = {"amax.cu", "amax.sass.gz", "build.log", "probe.csv", "check.log"}
    if not required <= files or (root/"amax.cu").read_bytes() != (
            Path(__file__).parent/"probes/amax.cu").read_bytes():
        raise ValueError("missing evidence or mismatched shared atomic source")
    if (root/"check.log").read_text().strip() != (
            "PASS NVIDIA GeForce RTX 5090 shared maxima, all lanes and SM placements"):
        raise ValueError("unverified shared atomic endpoints")
    if (root/"build.log").read_text().count("0 bytes spill stores, 0 bytes spill loads") != len(ARMS):
        raise ValueError("expected 24 spill-free kernels")
    with gzip.open(root/"amax.sass.gz", "rt") as f:
        bodies = re.split(r"Function\s*:\s*", f.read())[1:]
    seen = set()
    for body in bodies:
        name = body.split()[0]
        if "maxima" not in name:
            continue
        match = re.search(r"maximaILi(\d+)ELi(\d+)ELb([01])ELb([01])E", name)
        if not match:
            raise ValueError(f"unknown specialization {name}")
        key = tuple(map(int, match.groups()))
        count = len(re.findall(r"\bATOMS\.MAX\.S32\b", body))
        if key in seen or count != 4*key[1]:
            raise ValueError(f"unexpected shared maxima count or duplicate {name}: {count}")
        seen.add(key)
    if seen != set(arms):
        raise ValueError("incomplete shared atomic disassembly")


def read(root, arms):
    verify(root, arms)
    launches, registers = {}, {}
    with (root/"probe.csv").open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != FIELDS:
            raise ValueError("invalid shared atomic header")
        for arm, rep, slot in product(arms, REPS, range(3)):
            steps = STEPS[(slot+rep) % 3]
            key = (*arm, steps, rep)
            seen, ticks, clocks = set(), [], []
            for cta in range(SMS):
                row = next(reader, None)
                if not row or len(row) != len(FIELDS):
                    raise ValueError(f"missing or malformed CTA in {key}")
                *prefix, sm, cycles, ns, regs = map(int, row)
                if tuple(prefix) != (*key, cta):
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
            raise ValueError("unexpected extra shared atomic sample")
    return launches


def spread(values):
    x = list(values)
    m = median(x)
    return dict(median=m, mad=median(abs(v-m) for v in x), minimum=min(x), maximum=max(x))


def compare(root, h, arms=ARMS):
    launches = read(root, arms)
    cases, slopes, contrasts = [], {}, []
    for arm in arms:
        lanes, chunks, private, join = arm
        geo = geometry(lanes, chunks, private)
        prediction = service(h, geo, join)
        runs = [launches[(*arm, n, rep)] for rep in REPS for n in STEPS]
        short, long = [], []
        for rep in REPS:
            a, b, c = (launches[(*arm, n, rep)]["median_cycles"] for n in STEPS)
            short.append((b-a)/7)
            long.append((c-b)/24)
        if min(long) <= 0:
            raise ValueError(f"nonpositive long slope in {arm}")
        slopes[arm] = long
        cases.append(dict(lanes=lanes, chunks=chunks, private=private, join=join, geometry=geo,
                          prediction=prediction, observed_over_predicted={
                              k: median(long)/v for k, v in prediction.items()},
                          single=spread(r["median_cycles"] for r in runs if r["steps"] == 1),
                          short=spread(short), long=spread(long), long_by_rep=long,
                          clock_mhz=spread(r["clock_mhz"] for r in runs), launches=runs))
    for arm in arms:
        for i, baseline in ((0, arms[0][0]), (2, 1), (3, 0)):
            if arm[i] == baseline:
                continue
            ref = arm[:i]+(baseline,)+arm[i+1:]
            pairs = list(zip(slopes[arm], slopes[ref]))
            contrasts.append(dict(test=arm, reference=ref, delta=spread(a-b for a, b in pairs),
                                  ratio=spread(a/b for a, b in pairs)))
    return dict(unit="CTA cycles per step", cases=cases, contrast_key=FIELDS[:4], contrasts=contrasts,
                manifest_sha256=sha256((root/"SHA256SUMS").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    report = compare(args.root, hardware.load(args.database) if args.database else hardware.default(),
                     WIDE if args.wide else ARMS)
    report["database"] = sha256(args.database.read_bytes()).hexdigest() if args.database else "default"
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for x in report["cases"]:
        print(*(x[k] for k in FIELDS[:4]), "single", x["single"]["median"],
              "short", x["short"]["median"], "long", x["long"]["median"],
              "MAD", x["long"]["mad"], "prediction", x["prediction"])

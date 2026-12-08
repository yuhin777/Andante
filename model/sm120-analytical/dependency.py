"""Independent paired measurements of a warp loop with a runtime trip count."""
import argparse
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

SOURCE = Path(__file__).parent / "probes" / "dependency.cu"
DEVICE = "device=NVIDIA GeForce RTX 5090 SMs=170 l2_bytes=100663296"
PASS = "PASS single-warp stream, all lane sums and SM placements"
HEADER = "arm,steps,span,rep,median_cycles,max_cycles,mhz,registers,sms,validated".split(",")
ARMS = {("register", 1536): "register", ("cg", 1536): "warm", ("cg", 24576): "oversized"}
SPANS = (1, 3, 6)
REPS = range(13)


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _samples(path):
    samples = {name: {r: {} for r in REPS} for name in ARMS.values()}
    regs = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != HEADER:
            raise ValueError("unexpected dependency probe columns")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("malformed dependency record")
            steps, span, rep = (int(row[k]) for k in ("steps", "span", "rep"))
            cycles, tail, registers = (int(row[k]) for k in ("median_cycles", "max_cycles", "registers"))
            mhz = float(row["mhz"])
            arm = ARMS.get((row["arm"], steps))
            if (not arm or span not in SPANS or rep not in REPS or span in samples[arm][rep]
                    or not 0 < cycles <= tail or not 0 < mhz or not isfinite(mhz)
                    or not 0 < registers <= 255 or regs.setdefault(row["arm"], registers) != registers
                    or row["sms"] != "170" or row["validated"] != "1"):
                raise ValueError("invalid or duplicate dependency record")
            samples[arm][rep][span] = cycles / steps
    if any(set(row) != set(SPANS) for pairs in samples.values() for row in pairs.values()):
        raise ValueError("incomplete dependency probe")
    return samples


def _contrast(pairs):
    # Group transitions occur steps/span times. Keep span three out of both
    # endpoint differences so a non-additive split can be observed directly.
    group, stripe, check = [], [], []
    for rep, row in pairs.items():
        delta = (row[1] - row[6]) / (1 - 1/6)
        base = row[6] - delta/6
        pred = base + delta/3
        group.append(delta)
        stripe.append(base)
        check.append(dict(rep=rep, actual=row[3], predicted=pred, ape=abs(pred/row[3]-1)))
    return dict(group=group, stripe=stripe, median_group=median(group), median_stripe=median(stripe),
                span3=check, span3_median_ape=median(r["ape"] for r in check))


def measure(root):
    root = Path(root)
    if ((root / "dependency.cu").read_bytes() != SOURCE.read_bytes()
            or (root / "check.log").read_text().splitlines() != [DEVICE, PASS]):
        raise ValueError("wrong source, device or incomplete dependency probe")
    samples = _samples(root / "probe.csv")
    evidence = {"dependency/" + name: _digest(root / name)
                for name in ("probe.csv", "check.log", "dependency.cu")}
    return dict(unit="SM cycles", evidence=evidence,
                arms={k: _contrast(v) for k, v in samples.items()})


def import_stream(root, db):
    """Only the register-arm contrast calibrates the loop transition."""
    from calibrate import record

    report = measure(root)
    groups = report["arms"]["register"]["group"]
    db["evidence"].update(report["evidence"])
    record(db, "warp_group", groups, "dependency/probe.csv#register",
           "Paired median warp cycles at spans 1 and 6 divided by the difference in group counts",
           "One warp per SM, runtime nested loops, register recurrence and outer-loop transition")
    return db


def stream_floor(groups, stripes_per_group, depth, intensity, miss, h):
    """Per-warp recurrence, in cycles. SM issue and link budgets apply separately."""
    if (any(type(n) is not int or n < 1 for n in (groups, stripes_per_group, depth, intensity))
            or not 0 <= miss <= 1):
        raise ValueError("invalid stream geometry or miss fraction")
    latency = h["l2_latency"] + miss * (h["dram_latency"] - h["l2_latency"])
    stripe = latency + intensity * max(depth, h["ffma_latency"])
    return groups * (stripes_per_group * stripe + h["warp_group"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(measure(parser.parse_args().run), indent=2, allow_nan=False))

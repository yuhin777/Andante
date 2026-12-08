"""Predict and evaluate the frozen Development warp-contention controls."""
import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median

import custody
import engine
from dependency import stream_floor
import hardware
from schema import Node, Traffic, Unsupported

AXES = tuple(custody.DEV_CONTROL)
CASES = [c for c in custody.manifest("development") if c["family"] == "control"]
REPS = 9
HEADER = ("tile,depth,warps,locality,competitor,intensity,working_set_mib,rep,elapsed_us,"
          "aux_us,words,aux_loads,sectors,aux_sectors,ffma,aux_ffma_per_word,overlap_sms,"
          "registers,validated").split(",")
DEVICE = "device=NVIDIA GeForce RTX 5090 SMs=170 l2_bytes=100663296"
PASS = "PASS 432 development controls, 9 repetitions, per-lane sums and co-residency"


def check_locality(c):
    if c["locality"] not in ("contiguous", "random"):
        raise Unsupported("this control implements only the development address permutations")
    n = c["working_set_mib"]
    if c["locality"] == "random" and (n <= 0 or n & (n-1)):
        raise Unsupported("the masked affine permutation requires a power-of-two array")


def counts(c):
    check_locality(c)
    n = c["working_set_mib"] << 18
    kind = c["competitor"]
    return dict(words=n, aux_loads=n if kind == "memory" else 0,
                sectors=n if c["locality"] == "random" else n // 8,
                aux_sectors=n // 8 if kind == "memory" else 0,
                ffma=n * c["intensity"], aux_ffma_per_word={"compute": 64, "memory": 1, "none": 0}[kind],
                overlap_sms=170 if kind != "none" else 0, validated=1)


def load(csv_path, log_path):
    log = Path(log_path).read_text().splitlines()
    if log != [DEVICE, PASS]:
        raise ValueError("wrong GPU, incomplete run or probe diagnostics")
    expected = {tuple(str(c[k]) for k in AXES): c for c in CASES}
    records = defaultdict(dict)
    with Path(csv_path).open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != HEADER:
            raise ValueError("unexpected control columns")
        for row in reader:
            key = tuple(row[k] for k in AXES)
            if key not in expected or None in row or None in row.values():
                raise ValueError("unexpected or malformed configuration")
            c = expected[key]
            rep = int(row["rep"])
            values = records[c["id"]]
            if rep not in range(REPS) or rep in values:
                raise ValueError("duplicate or invalid repetition")
            fg, aux = float(row["elapsed_us"]), float(row["aux_us"])
            if (not isfinite(fg) or fg <= 0 or not isfinite(aux) or aux < 0
                    or (aux == 0) != (c["competitor"] == "none")):
                raise ValueError("invalid foreground or competitor interval")
            if (any(int(row[k]) != v for k, v in counts(c).items())
                    or not 1 <= int(row["registers"]) <= 128):
                raise ValueError("wrong work, ownership or validation record")
            values[rep] = fg
    if len(records) != len(CASES) or any(len(values) != REPS for values in records.values()):
        raise ValueError("incomplete control family")
    return {key: [values[r] for r in range(REPS)] for key, values in records.items()}


def _group(c, aux):
    """One warp group on every SM. The kernel also reserves 52 KiB per combined CTA."""
    check_locality(c)
    n, w, tile, d = c["working_set_mib"] << 18, c["warps"], c["tile"], c["depth"]
    lanes = min(32, tile)
    compute = aux and c["competitor"] == "compute"
    scattered = not aux and c["locality"] == "random"
    intensity = (64 if compute else 1) if aux else c["intensity"]
    tag = "competitor" if aux else "foreground"
    stripes, tiles = n // lanes, n // (d * tile)
    sectors = lanes if scattered else lanes // 8
    # Per warp stripe, count a base address increment and the scatter multiply
    # and mask where applicable. Loop update, branch and sync recur per tile group.
    work = dict(ffma=stripes * intensity, imad=stripes * (1 + 2 * scattered) + tiles,
                other=stripes * int(not compute) + 2 * tiles)
    traffic = [] if compute else [Traffic(tag, stripes * sectors * 32, n * 4, scattered=scattered)]
    traffic.append(Traffic(tag + "_sums", 170 * w * 128, 170 * w * 128, True))
    return Node(tag, "index", ctas=170, threads=w * 32, depth=d, sectors_per_warp=sectors,
                work=work, traffic=tuple(traffic), launch=False)


def predict(c, h):
    """Completion time of the foreground warps, excluding launch and the auxiliary tail."""
    if h["sms"] != 170 or h["smem_block"] < 52 * 1024:
        raise ValueError("controls require the 170-SM one-CTA placement")
    groups = [_group(c, False)]
    if c["competitor"] != "none":
        groups.append(_group(c, True))
    cache = engine.Cache(h["l2_bytes"])
    for group in groups:
        engine.memory(group, cache, 0, 170, 170, h)
    jobs, demands = [], []
    for group in groups:
        local, links, traffic = engine.demands(group, h, cache, 0, 170)
        if traffic["reads"] != sum(traffic[k] for k in ("misses", "hits", "merges")):
            raise AssertionError("control request conservation")
        # A dependent accumulator and the outer-loop transition constrain
        # latency hiding independently of the aggregate issue/MLP ceilings.
        n, d, w, t = c["working_set_mib"] << 18, c["depth"], c["warps"], c["tile"]
        batches = ceil(n / (170 * w * d * t))
        rounds = batches * ceil(t / 32)
        if traffic["reads"]:
            miss = traffic["misses"] / traffic["reads"]
            steps = c["intensity"] if group.name == "foreground" else 1
            local["critical"] = stream_floor(batches, ceil(t/32), d, steps, miss, h)
        else:
            local["critical"] = rounds * d * max(64, 16 * h["ffma_latency"]) + batches*h["warp_group"]
        # The binary branches on the active mask and the competitor
        # role inside each stripe. The register-only differential already
        # subtracts a plain loop, so do not add another inner loop cost.
        local["critical"] += rounds*(h["warp_gate"] + (h["partial_mask"] if t < 32 else 0))
        if traffic["scattered"]:
            # Waiting warps repopulate a finite closed stream. Its recurrence
            # includes arithmetic between bursts. Concurrent work is still
            # arbitrated on the physical links, never charged a second time.
            bandwidth = max(1/h["fabric_bw"], 1/h["l2_scatter_bw"], miss/h["dram_scatter_bw"])
            burst = group.sectors_per_warp*d*32*h["sms"]*bandwidth
            local["critical"] = rounds*engine.response(w, local["critical"]/rounds, burst)
        # Warp groups share native issue, FP32 and integer ports as well as
        # the memory links. Each group's own dependency floor stays private.
        links.update({k: local[k] for k in ("issue", "ffma", "imad")})
        jobs.append((max(local.values()), links))
        demands.append(dict(group=group.name, requests=dict(traffic), local=local, shared=links))
    rates = engine.fair_rates(jobs)
    first = 1 / max(rates)
    remaining = max(0., 1 - first * rates[0])
    solo = max(jobs[0][0], *jobs[0][1].values())
    return dict(elapsed_us=(first + remaining * solo) / h["mhz"], demands=demands)


def _compare(a, b):
    ratio = b["measured_us"] / a["measured_us"]
    predicted = b["predicted_us"] / a["predicted_us"]
    noisy = abs(a["measured_us"] - b["measured_us"]) <= 3 * (a["mad_us"] + b["mad_us"])
    return dict(left=a["id"], right=b["id"], measured_ratio=ratio, predicted_ratio=predicted,
                ape=abs(predicted / ratio - 1),
                correct=None if noisy else (predicted - 1) * (ratio - 1) > 0)


def _summary(rows):
    return dict(**custody.summarize(r["ape"] for r in rows), worst_sample=max(rows, key=lambda r: r["ape"]))


def evaluate(csv_path, log_path, h):
    predictions = {c["id"]: predict(c, h) for c in CASES}
    samples = load(csv_path, log_path)
    points, slowdowns, pairs, directions = {}, [], {}, {}
    matched = defaultdict(dict)
    for c in CASES:
        key = c["id"]
        a = samples[key]
        y = median(a)
        estimate = predictions[key]["elapsed_us"]
        points[key] = dict(**c, predicted_us=estimate, measured_us=y, mad_us=median(abs(x-y) for x in a),
                           absolute_us=abs(estimate-y), ape=abs(estimate/y-1))
        matched[tuple(c[k] for k in AXES if k != "competitor")][c["competitor"]] = points[key]
    for triplet in matched.values():
        for kind in ("compute", "memory"):
            slowdowns.append(dict(competitor=kind, **_compare(triplet["none"], triplet[kind])))
    for axis in AXES:
        neighbors = defaultdict(list)
        for row in points.values():
            neighbors[tuple(row[k] for k in AXES if k != axis)].append(row)
        pairs[axis] = [_compare(a, b) for group in neighbors.values() for a, b in combinations(group, 2)]
        kept = [p["correct"] for p in pairs[axis] if p["correct"] is not None]
        directions[axis] = dict(total=len(pairs[axis]), significant=len(kept),
                                accuracy=mean(kept) if kept else None,
                                ratio_mape=mean(p["ape"] for p in pairs[axis]))
    main = [p["correct"] for k in ("tile", "depth", "locality", "competitor")
            for p in pairs[k] if p["correct"] is not None]
    return dict(split="development", manifest_sha256=custody.checksum(CASES),
                elapsed=_summary(points.values()), slowdown=_summary(slowdowns),
                by_competitor={k: _summary([s for s in slowdowns if s["competitor"] == k])
                               for k in ("compute", "memory")},
                directions=directions, direction_accuracy=mean(main) if main else None,
                points=list(points.values()), slowdowns=slowdowns, pairs=pairs, predictions=predictions,
                observations=[dict(id=k, times=dict(elapsed=v), validated=True) for k, v in samples.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("csv", "log", "hardware"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.csv, args.log, hardware.load(args.hardware)), allow_nan=False))

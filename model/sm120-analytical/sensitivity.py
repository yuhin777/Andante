"""Audit paired model predictions on two fixed development inputs."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import combinations, product
import json
from math import ceil, isclose, isfinite
from pathlib import Path

import hardware
from predict import predict
from schema import Unsupported, Workload
from software import validate_gemm


CASES = {"smoke": (1, 4), "development": (32, 32)}
MODES = ("native", "remap", "persistent")
DESIGNS = ("P1", "P2", "P3")
VARIANTS = {"B0": ("B0", "native"), "B1": ("B1", "native")}
VARIANTS.update({f"{d}.{m}": (d, m) for d, m in product(DESIGNS, MODES)})
METRICS = ("complete_us", "index_to_output_us")
LINKS = ("fabric", "l2", "dram", "credits")


def workload(case, grid=None):
    b, k = CASES[case]
    split = json.loads(Path(__file__).with_name("protocol.json").read_text())["development"]["legacy"]
    if b not in split["batch"] or k not in split["context_k"] or split["rows"] != [128]:
        raise ValueError("case outside legacy development split")
    if grid is not None:
        validate_gemm(grid, b*128)
    return Workload(b, 128, 1024*k, seed=split["seed"], gemm=grid)


def scenarios(db):
    """Each point is a delta against the same center, shared by all variants."""
    h = hardware.values(db)
    if h["sms"] != 170:
        raise ValueError("expected 170 SMs")
    points = {"center": {}}
    axes = {}
    joint = {"constrained": {}, "relaxed": {}}
    for key, r in sorted(db["parameters"].items()):
        if r["low"] == r["high"]:
            continue
        axis = {h[key]: "center"}
        for side in ("low", "high"):
            value = r[side]
            if value != h[key]:
                name = key + "." + side
                points[name] = {key: value}
                axis[value] = name
            if r["category"] == "D":
                constrained = (side == "low") == (key == "dma_credits")
                joint["constrained" if constrained else "relaxed"][key] = value
        axes[key] = sorted(axis.items())
    for name, delta in joint.items():
        if delta and any(h[k] != v for k, v in delta.items()):
            points["private." + name] = delta
    return h, points, axes


def require(test, message):
    if not test:
        raise AssertionError(message)


def close(x, y):
    return isclose(x, y, rel_tol=1e-9, abs_tol=1e-6)


def audit(w, h, result):
    """Check realized traffic, capacity and elapsed-time identities per replay."""
    t = result["timeline"]
    s = Counter(result["stats"])
    wall = result["cycles"]
    output = result["final_output_cycles"]
    require(0 < output <= wall and close(output, result["complete_us"] * h["mhz"])
            and close(output, max(x["end"] for x in t.values() if x["stage"] == "attention")),
            "output boundary")
    require(0 < result["first_qk_to_output_us"] <= result["index_to_output_us"]
            <= result["complete_us"], "sparse timing boundaries")
    events, traffic, demand, solo, last = (Counter() for _ in range(5))
    for rec in sorted(t.values(), key=lambda r: r["start"]):
        start, end, engine = rec["start"], rec["end"], rec["engine"]
        require(last[engine] <= start < end <= wall and close(end-start, rec["cycles"]),
                "engine order or node duration")
        last[engine] = end
        events[start] += 1
        events[end] -= 1
        traffic.update(rec["traffic"])
        demand.update(rec["demand"])
        service = rec["cycles"] - rec["arbitration_stall"]
        require(0 <= rec["arbitration_stall"] < rec["cycles"] and
                max(rec["demand"].values()) <= service + 1e-6, "node service or stall")
        solo[engine] += service
    # Integrate interval multiplicity, including launches and serial delays.
    previous = active = overlap = 0
    for edge, delta in sorted(events.items()):
        require(active or edge == previous, "idle gap in a ready DAG")
        overlap += (edge-previous) * max(active-1, 0)
        active += delta
        previous = edge
    busy = sum(result["stages_us"].values()) * h["mhz"]
    stall = s["arbitration_stall_cycles"]
    require(previous == wall and active == 0 and close(busy-overlap, wall)
            and close(sum(solo.values()) + stall, busy), "overlap accounting")
    require(0 <= s["overlap_cycles"] <= overlap + 1e-6 and 0 <= stall <= overlap + 1e-6,
            "arbitration or simultaneous service exceeds overlapping intervals")
    require(w.design == "P3" or close(overlap, 0), "unexpected concurrency")
    for key in ("reads", "hits", "misses", "merges", "stores"):
        require(s[key] == traffic[key] >= 0, "traffic total " + key)
    require(s["reads"] == s["hits"] + s["misses"] + s["merges"]
            and s["dram_bytes"] == 32 * (s["misses"] + s["stores"])
            and s["fabric_bytes"] == 32 * (s["reads"] + s["stores"]), "sector balance")
    for key in ("fabric", "l2", "dram"):
        size = s["dram_bytes" if key == "dram" else "fabric_bytes"]
        require(size / h[key+"_bw"] <= demand[key] + 1e-6, "link undercharge " + key)
    lower = max(*solo.values(), *(demand[k] for k in LINKS))
    upper = sum(solo.values())
    require(lower <= wall + 1e-6 and wall <= upper + 1e-6, "graph service envelope")
    for k in ("tensor_utilization", "issue_utilization", "dedicated_utilization"):
        require(0 <= s[k] <= 1 + 1e-9, "capacity " + k)
    visible = [(w.length-w.rows+j+1)//4 for j in range(w.rows)]
    require(s["attention_rows"] == w.total and s["visible_scores"] == w.batch*sum(visible)
            and s["compressed_entries"] == w.batch*sum(min(512, v) for v in visible)
            and s["local_entries"] == 128*w.total, "causal work")
    if w.design in DESIGNS:
        longest = [visible[i:i+w.tile][-1] for i in range(0, w.rows, w.tile)]
        groups = w.batch * sum(ceil(v/16) for v in longest)
        requests = w.batch * sum(2*v + ceil(v/8) for v in longest)
        scans = [r for name, r in t.items() if name.endswith(".scan")]
        require(sum(r["traffic"]["reads"] for r in scans) == requests
                == s["dma_requests"] == s["dma_writes"], "Key sector balance")
        require(s["dma_groups"] == groups and s["dma_grants"] == s["dma_results"]
                == groups*16*w.tile and s["private_compute_cycles"] == groups*64*w.tile
                and s["dedicated_macs"] == 2048*s["private_compute_cycles"]
                and not s["k64_mma"], "private compute accounting")
        require(s["dma_finals"] == (0 if w.design == "P1" else w.total)
                and s["descriptors"] == s["scan_tiles"] == w.batch*len(longest),
                "tile or selector accounting")
        held = 2*(1+ceil(h["dram_latency"]/64)) if w.design == "P1" else 0
        require(0 < s["max_pending"] <= min(h["dma_credits"], h["mlp"]) - held
                and 0 < s["max_fifo"] <= 8 and 0 < s["max_slots"] <= w.slots,
                "private capacity")
        require(0 <= s["dma_first_misses"] <= min(groups, s["dma_misses"])
                and s["private_stall_cycles"] == s["dma_misses"]*64*w.tile
                and s["private_compute_cycles"] + s["private_stall_cycles"]
                <= h["sms"]*sum(r["cycles"] for r in scans) + 1e-6, "scan service")
    return dict(graph_lower_cycles=lower, graph_upper_cycles=upper,
                link_cycles={k: demand[k] for k in LINKS}, solo_cycles=dict(solo),
                overlap_excess_cycles=overlap, tail_cycles=wall-output)


def comparisons():
    for name in VARIANTS:
        for base in ("B0", "B1"):
            if name not in ("B0", base):
                yield base, name
    for mode in MODES:
        yield "P1."+mode, "P2."+mode
        yield "P2."+mode, "P3."+mode
    for design in DESIGNS:
        for a, b in combinations(MODES, 2):
            yield design+"."+a, design+"."+b


def reversals(axis, ratios):
    """Never infer a crossing across an unsupported point or extrapolate."""
    brackets, ties, missing = [], [], []
    previous = None
    for x, point in axis:
        y = ratios.get(point)
        if y is None:
            missing.append(x)
            previous = None
        elif isclose(y, 1., rel_tol=1e-10):
            ties.append(x)
            previous = None
        else:
            if previous and (previous[1]-1)*(y-1) < 0:
                brackets.append([previous[0], x])
            previous = x, y
    return dict(brackets=brackets, ties=ties, unsupported=missing,
                censored=not (brackets or ties))


def summarize(samples, axes):
    out = {}
    for base, alt in comparisons():
        pair = out[base+"/"+alt] = {}
        for metric in METRICS:
            ratios = {p: row[base][metric]/row[alt][metric] for p, row in samples.items()
                      if metric in row[base] and metric in row[alt]}
            pair[metric] = dict(ratios=ratios,
                                sampled_range=[min(ratios.values()), max(ratios.values())]
                                if ratios else None,
                                by_axis={k: reversals(a, ratios) for k, a in axes.items()})
    return out


def sample(args):
    w, hw = args
    row = {}
    for name, (design, mode) in VARIANTS.items():
        task = replace(w, design=design, mode=mode)
        try:
            result = predict(task, hw, warm=1)
        except Unsupported as exc:
            row[name] = dict(status="unsupported", reason=str(exc))
            continue
        checks = audit(task, hw, result)
        row[name] = {k: result[k] for k in (*METRICS, "first_qk_to_output_us",
                     "graph_us", "stages_us", "stats", "work_source", "status")}
        row[name]["accounting"] = checks
    return row


def study(case, db, grid=None, workers=1):
    w = workload(case, grid)
    h, points, axes = scenarios(db)
    tasks = [(w, h | delta) for delta in points.values()]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            samples = dict(zip(points, pool.map(sample, tasks), strict=True))
    else:
        samples = dict(zip(points, map(sample, tasks), strict=True))
    intervals = {}
    for name in VARIANTS:
        intervals[name] = {}
        for metric in METRICS:
            values = [row[name][metric] for row in samples.values() if metric in row[name]]
            require(all(isfinite(v) and v > 0 for v in values), "invalid timing")
            intervals[name][metric] = dict(supported=len(values),
                                          sampled_range=[min(values), max(values)] if values else None)
    return dict(status="unvalidated development predictions", accepted=False,
                case=case, input_template=asdict(w), warm_replays=1, feedback=False,
                hardware_revision=db["revision"], variants=VARIANTS, deltas=points,
                axes={k: dict(unit=db["parameters"][k]["unit"],
                              category=db["parameters"][k]["category"], points=a)
                      for k, a in axes.items()},
                samples=samples, latency_us=intervals, comparisons=summarize(samples, axes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hardware", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    raw = args.hardware.read_bytes()
    report = study(args.case, json.loads(raw), json.loads(args.grid.read_bytes()) if args.grid else None, args.workers)
    report["hardware_sha256"] = sha256(raw).hexdigest()
    payload = json.dumps(report, allow_nan=False, sort_keys=True)
    with args.out.open("x") as f:
        f.write(payload + "\n")

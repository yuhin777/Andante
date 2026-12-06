#!/usr/bin/env python3
"""Audit one packed CSA simulation. Usage: packed_report.py CASE_DIR OUTPUT_DIR.

CASE_DIR contains sim.log, out/request-NNN/validation.json and, for endpoint
runs, trace/. Native, dual and shipping runs produce JSON only. Only stalls.json has exact simultaneous activity. The sparse
timeline contains counts per window, with no cycle or group attribution for MMA.
The completion read reply marks the mapper's observation, not an attention load.
"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re

DEPTH = {"pipeline": 1, "pipeline2": 2, "pipeline4": 4}
ORDER = ("submit_cycle", "desc_done_cycle", "admit_cycle", "first_dot_cycle",
         "last_dot_cycle", "topk_done_cycle", "id_publish_cycle",
         "first_dep_gather_cycle", "slot_release_cycle", "final_writeback_cycle")
COUNTS = ("endpoint_dot_count", "sm_bf16_mma_count", "endpoint_dma_sectors")
DOT_MMA = "concurrent_dot_and_bf16_mma_cycles"
EP_MMA = "concurrent_endpoint_and_bf16_mma_cycles"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_log(path):
    workload = plan = None
    rows = {}
    ends = []
    lists = []
    with path.open() as f:
        for line in f:
            if line.startswith("group_plan="):
                value = line.rstrip("\n").split("=", 1)[1]
                require(plan is None and re.fullmatch(r"[0-9]+(,[0-9]+)*", value), "invalid group plan")
                plan = list(map(int, value.split(",")))
            elif line.startswith("exact_list="):
                lists.append(line.strip())
            elif line.startswith("PASS mode="):
                require(not workload, "multiple packed runs in sim.log")
                fields = dict(item.split("=") for item in line.split()[1:])
                mode = fields.pop("mode")
                workload = dict(mode=mode, **{k: int(v) for k, v in fields.items()})
            elif line.startswith("andante_b_row "):
                row = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
                gen = row["generation"]
                require(gen not in rows, f"duplicate generation {gen}")
                rows[gen] = row
            elif match := re.match(r"^gpu_tot_sim_cycle\s*=\s*(\d+)\s*$", line):
                ends.append(int(match[1]))
    require(workload and ends and ends == sorted(ends) and ends[-1] > 0,
            "missing packed PASS or invalid global simulation clock")
    w = workload
    require(w["mode"] in {"native", "dual", "shipping", "serial", *DEPTH} and
            w["packing"] in (1, 2, 4) and 1 <= w["batch"] <= 32 and
            1 <= w["rows"] <= 1024 and (w["batch"] == 1 or w["rows"] == 1024) and
            1 <= w["group"] <= 1024 and 4096 <= w["length"] <= 1048576 and
            w["length"] % 256 == 0, "invalid packed workload")
    require(w.get("prep", 0) in (0, 1, 2, 3), "invalid preparation order")
    require(w.get("prep") != 3 or w["mode"] in DEPTH,
            "early preparation requires a pipeline")
    require(w.get("fused", 0) in (0, 1) and
            (not w.get("fused") or (w["mode"] in DEPTH and w["packing"] <= 2)),
            "invalid fused refill")
    if plan is not None:
        require(w["mode"] != "shipping" and all(0 < n <= w["group"] for n in plan)
                and sum(plan) == w["batch"] * w["rows"], "invalid group plan")
        w["group_plan"] = plan
    if w["mode"] in ("serial", *DEPTH):
        require(w["group"] <= 42 * w["packing"], "group exceeds active domains")
    if DEPTH.get(w["mode"], 1) > 1:
        require(w["packing"] <= 2 and w["group"] <= 42 * w["packing"],
                "concurrent groups require distinct tags")
    if w["mode"] == "shipping":
        require(w["batch"] in (1, 32) and w["length"] in (131072, 262144) and
                w["group"] == w["rows"], "invalid shipping shape")
        n = w["rows"] * w["batch"]
        scan = w["length"] == 262144
        require(not scan or n > 170, "unsupported fused scan")
        chunks = (n + 4095) // 4096 if scan else 0
        require(lists == ["exact_list=0 overflow=0"] * chunks, "unverified exact path")
    return w, ends[-1], rows


def receipts(out, w):
    paths = [out / f"request-{i:03d}" / "validation.json" for i in range(w["batch"])]
    require(set(paths) == set(out.glob("request-*/validation.json")), "wrong request set")
    records = []
    for path in paths:
        r = json.loads(path.read_text())
        require(r["rows"] == w["rows"] and r["id_mismatches"] == r["slot_mismatches"] == 0
                and 0 <= r["bf16_bit_mismatches"] <= r["rows"] * 64 * 512
                and 0 <= r["max_row_rel_l2"] <= 0.01 and 0 <= r["max_abs"] <= 0.05,
                f"failed validation receipt {path}")
        records.append(r)
    return records


def check_events(path, w, cycles, logged):
    total = w["batch"] * w["rows"]
    size = w["group"]
    require(len(logged) == total, "wrong number of logged generations")
    events = {}
    with path.open() as f:
        for record in csv.DictReader(f):
            e = {k: int(v) for k, v in record.items()}
            key = e["group_id"], e["row_id"]
            require(key not in events, f"duplicate event {key}")
            events[key] = e
    require(len(events) == total, "wrong event count")
    groups = []
    scores = Counter()
    depth = DEPTH.get(w["mode"], 1)
    releases = {}
    prior_publication = {}
    start = 0
    widths = w.get("group_plan") or [min(total-i, size) for i in range(0, total, size)]
    for g, n in enumerate(widths):
        # A partial group anywhere can change the number of slots per domain.
        packing = w["packing"] if n == size else (1 if n <= 42 else 2 if n <= 84 else 4)
        group = []
        for i in range(n):
            gen = start + i + 1
            require((g, i) in events and gen in logged, f"missing row {gen}")
            e = events[g, i]
            t = [e[k] for k in ORDER]
            require(0 < t[0] and t == sorted(t) and t[-1] <= cycles,
                    f"invalid event order for generation {gen}: {t}")
            domain, sub = divmod(i, packing)
            slot = 4 * domain + sub * (2 if packing == 2 else 1)
            tag = slot % 2 if packing == 4 else g % max(2, depth)
            candidates = (w["length"] - 1024 + (gen - 1) % 1024 + 1) // 4
            expected = dict(domain=domain, slot=slot, pair=slot // 2 % 2, tag=tag,
                            mode=0, candidates=candidates)
            require(all(e[k] == v for k, v in expected.items()) and e["valid_count"] == 512,
                    f"wrong row placement or work for generation {gen}")
            expected.update(family=2, count=512, admitted=e["admit_cycle"], ready=e["id_publish_cycle"])
            require(all(logged[gen][k] == v for k, v in expected.items()),
                    f"sim.log disagrees with generation {gen}")
            require(prior_publication.get(slot, 0) < e["desc_done_cycle"],
                    "descriptor fetched before previous slot publication")
            prior_publication[slot] = e["id_publish_cycle"]
            key = domain, expected["pair"], tag
            require(releases.get(key, 0) <= e["admit_cycle"], "reused live result tag")
            releases[key] = e["slot_release_cycle"]
            scores[domain] += candidates
            group.append(e)
        summary = dict(group_id=g, rows=n, packing=packing,
                       last_submit_cycle=max(e["submit_cycle"] for e in group))
        for k in ("submit_cycle", "first_dot_cycle", "first_dep_gather_cycle"):
            summary[k] = min(e[k] for e in group)
        for k in ("last_dot_cycle", "id_publish_cycle", "slot_release_cycle", "final_writeback_cycle"):
            summary[k] = max(e[k] for e in group)
        require(summary["slot_release_cycle"] <= min(e["final_writeback_cycle"] for e in group),
                f"group {g} wrote output before mapping completed")
        if groups:
            prev = groups[-1]
            if g >= depth:
                old = groups[g-depth]
                release = old["slot_release_cycle"]
                if w.get("fused"):
                    for i, e in enumerate(group):
                        # Reconstruct the owner from physical slots independently of the driver.
                        owner = e["slot"] // (4 if old["packing"] == 1 else 2)
                        if owner >= old["rows"] or events[g-depth, owner]["slot"] != e["slot"]:
                            owner = i % old["rows"]
                        require(events[g-depth, owner]["slot_release_cycle"] <= e["submit_cycle"],
                                f"group {g} submitted before owner {owner} released")
                    summary["early_refills_before_last_release"] = sum(
                        e["submit_cycle"] < release for e in group)
                    summary["first_dots_before_last_release"] = sum(
                        e["first_dot_cycle"] < release for e in group)
                else:
                    require(release <= summary["submit_cycle"],
                            f"group {g} reused its descriptor bank before mapping")
                if w["mode"] != "serial":
                    require(summary["last_submit_cycle"] <= min(
                        events[g-depth, j]["final_writeback_cycle"] for j in range(old["rows"])),
                        "refill after consumer writeback")
                    if g > depth:
                        require(groups[g-depth-1]["final_writeback_cycle"] <= summary["submit_cycle"],
                                "refill before preceding attention retired")
            require(prev["last_submit_cycle"] <= summary["submit_cycle"] and
                    prev["final_writeback_cycle"] <= summary["first_dep_gather_cycle"],
                    f"group {g} violated stream ordering")
            if w["mode"] == "serial":
                require(prev["final_writeback_cycle"] <= summary["submit_cycle"],
                        f"serial group {g} submitted before previous output")
            # Inclusive bounds. This interval includes idle cycles and polling.
            summary["dot_span_in_previous_gather_to_writeback_cycles"] = max(
                0, min(summary["last_dot_cycle"], prev["final_writeback_cycle"])
                - max(summary["first_dot_cycle"], prev["first_dep_gather_cycle"]) + 1)
        groups.append(summary)
        start += n
    if w["mode"] in DEPTH:
        require(groups[min(depth, len(groups))-1]["last_submit_cycle"] <= groups[0]["first_dep_gather_cycle"],
                "initial submissions outlived first mapper reply")
    return groups, scores


def overlap_bounds(groups, depth, early):
    """Count the union of possible dot cycles separately for prep and attention."""
    def union(intervals):
        end, total = -1, 0
        for a, b in sorted(intervals):
            total += max(0, b - max(a - 1, end))
            end = max(end, b)
        return total

    # Only the initially submitted groups can intersect preparation. The
    # first response to the mapper occurs after the last prep kernel.
    cut = groups[0]["first_dep_gather_cycle"]
    prep = union((g["first_dot_cycle"], min(cut - 1, g["last_dot_cycle"]))
                 for g in groups[:depth]) if early else 0
    attention = []
    for i, g in enumerate(groups):
        for prev in groups[max(0, i-depth):i]:
            attention.append((max(g["first_dot_cycle"], prev["first_dep_gather_cycle"]),
                              min(g["last_dot_cycle"], prev["final_writeback_cycle"])))
    return prep, union(attention)


def check_stalls(stats, hw, scores, cycles):
    agg, domains = stats["aggregate"], stats["domains"]
    require(agg["gpu_tot_sim_cycle"] == cycles, "inconsistent global clock")
    require(sorted(d["domain"] for d in domains) == list(range(hw["num_domains"]))
            and max(scores) < len(domains), "invalid domain set")
    for d in domains:
        count = scores[d["domain"]]
        require(d["candidate_scores"] == count and d["dots"] == count * 64 and
                d["dots"] <= d["scanner_dot_busy"] * hw["fp4_lanes"] and
                d["outstanding_high"] <= hw["max_credits"] and
                d["fifo_high"] <= hw["cmd_fifo_depth"], f"bad counters for domain {d['domain']}")
    for k in ("scanner_dot_busy", "scanner_wait_key", "rank_backpressure", "credit_wait",
              "icnt_full_wait", "slot_release_wait", "sram_residency_wait",
              "mem_read_sector_bytes", "mem_write_sector_bytes", "total_dots"):
        field = "dots" if k == "total_dots" else k
        require(agg[k] == sum(d[field] for d in domains), f"domain sum mismatch for {k}")
    for k in ("gpu_tot_sim_cycle", DOT_MMA, EP_MMA, "scanner_dot_busy", "scanner_wait_key",
              "rank_backpressure", "credit_wait", "icnt_full_wait", "slot_release_wait",
              "sram_residency_wait"):
        require(stats[k] == agg[k], f"stalls.json disagrees on {k}")
    require(0 <= agg[DOT_MMA] <= agg[EP_MMA] <= cycles and agg[DOT_MMA] <= agg["scanner_dot_busy"],
            "inconsistent simultaneous activity counters")
    return agg


def timeline(path, window, cycles, agg, groups):
    # Group adjacent windows for display only. Omitted windows have zero activity.
    stride = math.ceil(cycles / (window * 960)) * window
    bins = [[0] * 3 for _ in range(cycles // stride + 1)]
    required = {g[k] // window for g in groups for k in ("first_dot_cycle", "last_dot_cycle")}
    both = upper = last = 0
    with path.open() as f:
        for r in csv.DictReader(f):
            a, b = int(r["cycle_start"]), int(r["cycle_end"])
            counts = [int(r[k]) for k in COUNTS]
            require(last <= a <= cycles and a % window == 0 and b == a + window and min(counts) >= 0,
                    f"invalid timeline window at {a}")
            last = b
            for i, count in enumerate(counts):
                bins[a // stride][i] += count
            if counts[0]:
                required.discard(a // window)
            if counts[0] and counts[1]:
                both += 1
                upper += min(counts[0], counts[1], window, cycles - a + 1)
    require(not required, "missing dot activity at a group boundary")
    totals = dict(zip(COUNTS, map(sum, zip(*bins))))
    require(totals[COUNTS[0]] == agg["total_dots"], "timeline dot mismatch")
    require(totals[COUNTS[2]] * 32 == agg["mem_read_sector_bytes"] + agg["mem_write_sector_bytes"],
            "timeline DMA mismatch")
    require(totals[COUNTS[1]] >= agg[EP_MMA] and totals[COUNTS[1]] > 0 and agg[DOT_MMA] <= upper,
            "timeline inconsistent with MMA activity")
    totals.update(mixed_dot_mma_windows=both, window_cycles=window, display_bin_cycles=stride)
    return totals, bins


def render(report, bins):
    w, cycles = report["workload"], report["gpu_tot_sim_cycle"]
    width = report["activity"]["display_bin_cycles"]
    agg = report["aggregate"]
    label = (f'plan of {len(w["group_plan"])} groups' if "group_plan" in w else f'group {w["group"]}')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="500" viewBox="0 0 1200 500">',
           '<rect width="1200" height="500" fill="white"/>',
           '<g font-family="sans-serif" fill="#172941" font-size="15">',
           f'<text x="28" y="38" font-size="24" font-weight="bold">CSA {w["mode"]} · '
           f'{w["batch"] * w["rows"]:,} rows · {label} · packing {w["packing"]}</text>',
           f'<text x="28" y="70">Same-cycle BF16 MMA occupancy with dot issue · {agg[DOT_MMA]:,} cycles'
           f'    |    With any endpoint activity · {agg[EP_MMA]:,} cycles</text>']
    scale = 965 / (cycles + 1)
    for i in range(6):
        tick = round(cycles * i / 5)
        x = 175 + scale * tick
        svg += [f'<path d="M{x:.2f} 96V405" stroke="#dfe6ef"/>',
                f'<text x="{x:.2f}" y="430" text-anchor="middle">{tick:,}</text>']
    for i, (label, color) in enumerate(zip(("Endpoint dots", "BF16 unit-cycles", "DMA sectors"),
                                           ("#087c74", "#6654bd", "#bd6422"))):
        y = 184 + 110 * i
        peak = max(v[i] for v in bins)
        svg += [f'<text x="28" y="{y-47}" font-weight="bold">{label}</text>',
                f'<text x="28" y="{y-24}" fill="#526781">Peak {peak:,}</text>',
                f'<path d="M175 {y}h965" stroke="#b8c5d6"/>']
        bars = []
        for j, v in enumerate(bins):
            if v[i]:
                x = 175 + j * width * scale
                dx = min(width, cycles + 1 - j * width) * scale
                bars.append(f'M{x:.2f} {y}v{-84*v[i]/peak:.2f}h{dx:.2f}V{y}Z')
        svg.append(f'<path d="{"".join(bars)}" fill="{color}"/>')
    svg += [f'<text x="28" y="472">Global simulation cycles · Counts per {width:,} cycles. '
            'Each track has its own scale. Shared bins do not establish simultaneity.</text>', '</g></svg>']
    return "\n".join(svg)


def analyze(case):
    w, cycles, logged = read_log(case / "sim.log")
    report = dict(case=str(case.resolve()), workload=w, gpu_tot_sim_cycle=cycles, audit="passed",
                  validation=receipts(case / "out", w))
    if w["mode"] in ("native", "dual", "shipping"):
        require(not logged, "unexpected endpoint rows for native run")
        return report, None
    trace = case / "trace"
    hw = json.loads((trace / "hw_config.json").read_text())
    stats = json.loads((trace / "stalls.json").read_text())
    groups, scores = check_events(trace / "events.csv", w, cycles, logged)
    agg = check_stalls(stats, hw, scores, cycles)
    activity, bins = timeline(trace / "timeline.csv", hw["timeline_window_cycles"], cycles, agg, groups)
    early = w.get("prep") == 3
    depth = DEPTH.get(w["mode"], 1)
    if depth == 4:
        require(hw["num_out_slots_per_pair"] == 4 and hw["cmd_fifo_depth"] >= 3,
                "four-group window requires four tags and three queued commands")
    prep_bound, envelope = overlap_bounds(groups, depth, early)
    require(not early or "dot_mma_before_first_reply" in agg, "missing preparation counter")
    startup = agg.get("dot_mma_before_first_reply", 0)
    attention = agg[DOT_MMA] - startup
    require(0 <= startup <= prep_bound and 0 <= attention <= envelope,
            "simultaneous dot/MMA cycles exceed group envelope")
    report.update(dot_with_preparation_mma_cycles=startup,
                  dot_with_attention_mma_cycles=attention, prep_envelope_cycles=prep_bound)
    report.update(hardware=hw, groups=groups, aggregate=agg, activity=activity,
                  candidate_scores=sum(scores.values()), dot_envelope_overlap_cycles=envelope,
                  notes=[
                      "Only stalls.json counts exact same-cycle activity. MMA counts are occupied unit-cycles.",
                      "The attention envelope intersects dot spans with earlier groups from first "
                      "completion reply to last observed output write, counting each cycle once.",
                      "Group packing is derived from the schedule and checked against observed slots and tags. "
                      "One tail row alone cannot distinguish packing 1 from 2.",
                      "Stall and scanner counters sum domain-cycles and can overlap. They do not partition wall time.",
                      "Validation uses the packed executable receipts. Output tensors were not recomputed.",
                  ])
    return report, render(report, bins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report, svg = analyze(args.case)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if svg:
        (args.output / "timeline.svg").write_text(svg + "\n")


if __name__ == "__main__":
    main()

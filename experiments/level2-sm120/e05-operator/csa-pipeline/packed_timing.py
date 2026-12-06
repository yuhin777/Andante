"""Recover packed simulation boundaries and traffic from completed E5 runs.

Keep incomplete boundaries explicit. A statistics block can cover several
kernels. Only its last kernel in a single stream has a known block end.
"""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

from packed_report import DEPTH, analyze, require

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "e04-validation/csa"))
try:
    from compare import ideal
finally:
    sys.path.pop(0)


def stage(name):
    if "submitEP20andante" in name:
        return "submit"
    if "map_ready_refill" in name:
        return "refill"
    if "map_ready" in name:
        return "map"
    if "sparse_mla_prefill_mg_dual_kernel" in name:
        return "attention"
    if "split_records" in name or "3csa4prep" in name:
        return "prepare"
    if "stock_" in name or "sm120_dsa_indexer" in name:
        return "select"
    raise ValueError("unknown packed kernel " + name)


def parse_log(path):
    with path.open() as f:
        return parse_lines(f)


def parse_lines(lines):
    blocks, observed, channels, options, totals = [], {}, {}, {}, {}
    names = ids = channel = None
    last_cycle = 0
    for line in lines:
        if m := re.match(r"^-gpgpu_(n_mem|n_mem_per_ctrlr|simple_dram_model)\s+(\d+)", line):
            options[m[1]] = int(m[2])
        elif line.startswith("kernel_name ="):
            require(names is None, "overlapping stats records")
            names = line.split("=", 1)[1].split()
        elif line.startswith("kernel_launch_uid ="):
            ids = list(map(int, line.split("=", 1)[1].split()))
        elif m := re.match(r"observed_kernel_uid=(\d+) first_issue=(\d+) retired=(\d+)", line):
            uid, issue, end = map(int, m.groups())
            require(uid not in observed and issue <= end, "bad observer record")
            observed[uid] = end
        elif line.startswith("gpu_tot_sim_cycle ="):
            end = int(line.split()[-1])
            require(names and ids and len(names) == len(ids) and end > last_cycle, "bad stats block")
            blocks.append((ids, [stage(name) for name in names], end))
            last_cycle, names, ids = end, None, None
            channels, totals = {}, {}
        elif m := re.match(r"DRAM\[(\d+)\]: \d+ bks, busW=(\d+) BL=(\d+)", line):
            channel, width, burst = map(int, m.groups())
        elif line.startswith("n_cmd="):
            require(channel is not None and channel not in channels, "bad controller dump")
            counts = {k: int(v) for k, v in re.findall(r"\b(n_rd|n_rd_L2_A|n_write|n_wr_bk)=(\d+)", line)}
            atom = width * burst * options["n_mem_per_ctrlr"]
            channels[channel] = (atom * (counts["n_rd"] + counts["n_rd_L2_A"]),
                                 atom * (counts["n_write"] + counts["n_wr_bk"]))
            channel = None
        elif m := re.match(r"(L2_total_cache_accesses|L2_total_cache_misses|icnt_total_pkts_mem_to_simt|"
                           r"icnt_total_pkts_simt_to_mem)\s*=\s*(\d+)", line):
            totals[m[1]] = int(m[2])
        elif m := re.match(r"gpu_tot_occupancy\s*=\s*([\d.]+)%", line):
            totals["occupancy_pct"] = float(m[1])
    uids = [i for block, _, _ in blocks for i in block]
    require(blocks and names is None and ids is None and sorted(uids) == list(range(1, len(uids)+1)),
            "incomplete or duplicate kernel table")
    require(not observed or set(observed) == set(uids), "partial completion observer")
    require(options["simple_dram_model"] == 0 and set(channels) == set(range(options["n_mem"]))
            and len(totals) == 5, "incomplete final traffic counters")
    # The latency-stat aggregate can be zero. Use cumulative physical commands
    # from each controller exactly once, including writebacks and allocations.
    totals.update(dram_read_B=sum(r for r, _ in channels.values()),
                  dram_write_B=sum(w for _, w in channels.values()))
    return blocks, observed, totals


def stages(blocks, observed, dual):
    if not dual:
        sequence = [uid for ids, _, _ in blocks for uid in ids]
        require(sequence == sorted(sequence), "single-stream issue inversion")
    result = []
    for ids, labels, end in blocks:
        for i, (uid, label) in enumerate(zip(ids, labels)):
            # A dual stream may complete in a different order from first issue.
            finish = observed.get(uid)
            if finish is None and (len(ids) == 1 or (not dual and i == len(ids)-1)):
                finish = end
            require(finish is None or 0 < finish <= end, "kernel outlives stats block")
            result.append((uid, label, finish))
    result.sort()
    times = [t for _, _, t in result if t is not None]
    require(dual or times == sorted(times), "single-stream completion inversion")
    return result


def serial_service(kernels, groups, start, total):
    require([role for _, role, _ in kernels] == ["submit", "map", "attention"] * len(groups),
            "unexpected serial kernel order")
    services = []
    previous = start
    for g, row in enumerate(groups):
        mapped, done = kernels[g*3+1][2], kernels[g*3+2][2]
        if mapped is None or done is None:
            return None
        publish = row["id_publish_cycle"]
        require(previous <= row["submit_cycle"] < publish <= row["slot_release_cycle"] <= mapped
                <= row["final_writeback_cycle"] <= done, "inconsistent serial timing")
        services.append(dict(producer=publish-previous, mapper=mapped-publish, attention=done-mapped))
        previous = done
    return dict(pre=start, groups=services, post=total-previous)


def service_record(service, w, total, depth):
    groups = service["groups"]
    return dict(rows=w["batch"]*w["rows"], group_rows=w["group"], slots=depth,
                group_plan=w.get("group_plan"), delivery="ordered-packed-map", pre_cycles=service["pre"],
                post_cycles=service["post"], C_cycles=total,
                producer_cycles=[g["producer"] for g in groups],
                mapper_cycles=[g["mapper"] for g in groups],
                consumer_cycles=[g["mapper"] + g["attention"] for g in groups])


def boundaries(report, kernels):
    w, total = report["workload"], report["gpu_tot_sim_cycle"]
    prep = w.get("prep", 0)
    if w["mode"] in ("serial", *DEPTH):
        groups = report["groups"]
        last = max(g["id_publish_cycle"] for g in groups)
        first = min(g["first_dot_cycle"] for g in groups)
        write = max(g["final_writeback_cycle"] for g in groups)
    else:
        selected = [end for _, role, end in kernels if role == "select"]
        require(selected, "no native selection")
        last = max(selected) if (w["mode"] == "dual" and None not in selected) else (
            None if w["mode"] == "dual" else selected[-1])
        first = write = None
    i = next(i for i, (_, role, _) in enumerate(kernels) if role in ("submit", "select"))
    require(bool(i) == bool(prep) and all(k[1] == "prepare" for k in kernels[:i]),
            "preparation scope mismatch")
    start = kernels[i-1][2] if i else 0
    require(any(k[1] == "prepare" for k in kernels[i:]) == (prep == 3), "unexpected late preparation")
    require(kernels[-1][1] == "attention" and (start is None or last is None or start < last <= total),
            "inconsistent output or selection edge")
    result = dict(A_cycles=None if start is None or last is None else last-start,
                  B_cycles=None if start is None else total-start, C_cycles=total if prep else None,
                  start_cycle=start, selection_end_cycle=last, includes_late_preparation=prep == 3,
                  first_dot_to_last_write_cycles=None if first is None else write-first+1)
    if w["mode"] == "serial" and start is not None:
        result["serial_service"] = serial_service(kernels[i:], groups, start, total)
    if w["mode"] == "shipping" or (w["mode"] == "native" and w["group"] == w["rows"] * w["batch"]
                                  and len(w.get("group_plan", [w["group"]])) == 1):
        maps = [end for _, role, end in kernels if role == "map"]
        require(len(maps) == 1, "unexpected whole-batch mapper count")
        if maps[0] is not None and last is not None:
            result.update(count_and_map_cycles=maps[0]-last, attention_cycles=total-maps[0])
    return result


def scan_bounds(groups, events, hw):
    """Optimistic search from the observed first dot through prior output.

    All domains may start immediately. Ignore DMA, rank, launch and drain.
    A paired scanner cannot combine two rows on a partially filled beat.
    """
    lanes, fanout = hw["fp4_lanes"], hw.get("q_fanout", 1)
    require(fanout in (1, 2) and lanes > 0 and lanes % 2 == 0, "bad dot geometry")
    work = defaultdict(lambda: defaultdict(list))
    for e in events:
        work[int(e["group_id"])][int(e["domain"])].append(int(e["candidates"]))
    result = []
    for i, group in enumerate(groups):
        rows = work[group["group_id"]].values()
        dots = max(sum(r) for r in rows) * 64
        pairs = max(sum((n+1)//2 for n in r) for r in rows)
        floor = (dots+lanes-1)//lanes if fanout == 1 else pairs * ((128+lanes-1)//lanes)
        span = group["last_dot_cycle"] - group["first_dot_cycle"] + 1
        require(floor <= span, "scan faster than physical dot floor")
        row = dict(group_id=group["group_id"], max_domain_dots=dots,
                   scan_floor_cycles=floor, elapsed_dot_span_cycles=span)
        if i:
            end = groups[i-1]["final_writeback_cycle"]
            window = max(0, end - group["first_dot_cycle"] + 1)
            minimum = 2*((dots+2*window-1)//(2*window)) if window else None
            paired = next((l for l in range(2, 65, 2) if pairs*((128+l-1)//l) <= window), None)
            row.update(window_through_previous_write_cycles=window,
                       min_even_lanes_plain=minimum, min_even_lanes_paired=paired,
                       unavoidable_dot_spill_cycles=max(0, floor-window),
                       id_lag_cycles=group["id_publish_cycle"]-end)
        result.append(row)
    return result


def check_launches(w, groups, kernels):
    depth = DEPTH[w["mode"]]
    expected = ["submit"] * min(depth, len(groups))
    for i in range(len(groups)):
        refill = i + depth < len(groups)
        expected.append("refill" if refill and w.get("fused") else "map")
        if refill and not w.get("fused"):
            expected.append("submit")
        expected.append("attention")
    roles = []
    for _, role, _ in kernels:
        if role == "prepare":
            require(not roles or (w.get("prep") == 3 and len(roles) == min(depth, len(groups))),
                    "preparation interrupts pipeline")
        else:
            roles.append(role)
    require(roles == expected, "unexpected pipeline launch order")
    return dict(launches=len(roles), fused_maps=roles.count("refill"),
                early_refills=sum(g.get("early_refills_before_last_release", 0) for g in groups),
                early_dots=sum(g.get("first_dots_before_last_release", 0) for g in groups))


def measure(case):
    report, _ = analyze(case)
    blocks, observed, counters = parse_log(case/"sim.log")
    w = report["workload"]
    kernels = stages(blocks, observed, w["mode"] == "dual")
    launches = None
    if w["mode"] in DEPTH:
        launches = check_launches(w, report["groups"], kernels)
    bounds = None
    if report.get("hardware"):
        with (case/"trace/events.csv").open() as f:
            bounds = scan_bounds(report["groups"], csv.DictReader(f), report["hardware"])
    return dict(case=str(case.resolve()), scan_bounds=bounds, schedule_counts=launches, workload=w, cycles=report["gpu_tot_sim_cycle"],
                hardware=report.get("hardware"), traffic=counters,
                retirement_source="observer" if observed else "statistics blocks",
                boundaries=boundaries(report, kernels))


def profile_hashes(case):
    paths = [case/name for name in ("gpgpusim.config", "config_ampere_islip.icnt", "sass_primary_hints.rules")]
    code = sorted(case.glob("*.ptx"))
    require(code, "missing program images")
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths + code}


def pair(serial, pipe):
    a, b = serial["workload"], pipe["workload"]
    require(a["mode"] == "serial" and b["mode"] in DEPTH, "schedule mismatch")
    require(all(a[k] == b[k] for k in ("batch", "rows", "length", "group", "packing")) and
            a.get("group_plan") == b.get("group_plan") and
            a.get("prep", 0) == b.get("prep", 0) and serial["hardware"] == pipe["hardware"],
            "unmatched shape, order or hardware")
    service = serial["boundaries"].get("serial_service")
    require(service, "serial mapper and attention ends require separate blocks or the observer")
    ts, tp = serial["cycles"], pipe["cycles"]
    target = ideal(service_record(service, a, ts, DEPTH[b["mode"]]))
    require(target <= ts, "ideal exceeds serial time")
    if b.get("fused"):
        return dict(serial_cycles=ts, pipeline_cycles=tp, unfused_ideal_cycles=target,
                    S_overlap=ts/tp, eta=None, includes_refill_fusion=True)
    return dict(serial_cycles=ts, pipeline_cycles=tp, ideal_cycles=target, S_overlap=ts/tp,
                eta=(ts-tp)/(ts-target) if ts > target else None)


def refill_pair(control, fused):
    w, v = control["workload"], fused["workload"]
    require(not w.get("fused") and v.get("fused") == 1 and w["mode"] in DEPTH
            and dict(w, fused=1) == v and control["hardware"] == fused["hardware"],
            "unmatched refill control")
    saved = control["schedule_counts"]["launches"] - fused["schedule_counts"]["launches"]
    require(saved == fused["schedule_counts"]["fused_maps"] > 0, "no matching refill launches")
    return dict(unfused_cycles=control["cycles"], fused_cycles=fused["cycles"],
                cycles_saved=control["cycles"]-fused["cycles"], launches_saved=saved,
                S_refill=control["cycles"]/fused["cycles"])


def depth_pair(shallow, deep):
    a, b = shallow["workload"], deep["workload"]
    require(a["mode"] in DEPTH and b["mode"] in DEPTH and DEPTH[a["mode"]] < DEPTH[b["mode"]]
            and dict(a, mode=b["mode"]) == b and shallow["hardware"] == deep["hardware"],
            "unmatched depth control")
    require(len(deep["scan_bounds"]) > DEPTH[a["mode"]], "unused extra depth")
    return dict(shallow_cycles=shallow["cycles"], deep_cycles=deep["cycles"],
                cycles_saved=shallow["cycles"]-deep["cycles"], S_depth=shallow["cycles"]/deep["cycles"])


def output_hashes(case):
    return {str(p.relative_to(case)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((case/"out").glob("request-*/*.bin"))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--serial", type=Path)
    parser.add_argument("--unfused", type=Path, help="matched pipeline without mapping fusion")
    parser.add_argument("--shallower", type=Path, help="matched pipeline with fewer groups in flight")
    args = parser.parse_args()
    result = measure(args.case)
    for label, path, metric, compare in (("serial", args.serial, "schedule", pair),
                                         ("unfused", args.unfused, "refill", refill_pair),
                                         ("shallower", args.shallower, "depth", depth_pair)):
        if path is None:
            continue
        other = measure(path)
        require(profile_hashes(args.case) == profile_hashes(path), "unmatched profile or PTX")
        ref = output_hashes(path)
        require(len(ref) == 4 * other["workload"]["batch"] and ref == output_hashes(args.case),
                "unmatched exact output files")
        result[metric] = compare(other, result)
        result[label] = other
    print(json.dumps(result, indent=2))

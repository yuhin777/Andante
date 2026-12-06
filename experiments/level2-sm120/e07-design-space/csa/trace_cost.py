#!/usr/bin/env python3
"""Price verified, full Top-512 E5 endpoint traces with E13 event costs."""

import argparse
import json
import sys
from pathlib import Path

from frontier import MHZ, Point, area, collect_inputs, div, energy, read, save


def rank_traffic(n, mode=0):
    """Endpoint score ingress, run sorting, retained merge, final reorder and ID copy."""
    if mode == 2:
        return n * 4096 + 4096 + 2 * 8192 + 128 + 4112
    traffic = n * 24
    retained = 0
    for i in range(0, n, 512):
        size = min(n - i, 512)
        heads = div(size, 32) + int(retained > 0)
        retained = min(512, retained + size)
        traffic += heads * 8 + retained * 16
    if mode == 1:
        return traffic + 2 * 4104
    return traffic + 2 * 512 * 8 + 512 * 16 + 16 * 8 + 2 * 2056


def packed_inputs(run):
    # Reuse the same receipt, stream-order and conservation checks as E5.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "e05-operator/csa-pipeline"))
    try:
        from packed_report import analyze
    finally:
        sys.path.pop(0)
    report, _ = analyze(run)
    w = report["workload"]
    if w["mode"] not in ("serial", "pipeline", "pipeline2", "pipeline4") or w["packing"] > 2:
        raise ValueError("Expected at most one scoring slot per pair")
    return dict(Q=w["batch"] * w["rows"], shards=1, rows_per_domain=w["packing"],
                fixture=f'b{w["batch"]}-h{w["length"]}-q{w["rows"]}-g{w["group"]}',
                schedule=w["mode"] + ("-fused" if w.get("fused") else "") + "-prep" + str(w.get("prep", 0)),
                group_plan=w.get("group_plan", []))


def paired_reads(p, events, domains):
    """Check physical beats including partially occupied head and Key tails."""
    expected = {d["domain"]: [0, 0, 0] for d in domains}
    beats = div(64, p.lanes // 2)
    for e in events:
        n = int(e["candidates"])
        row = expected[int(e["domain"])]
        row[0] += div(n, 2) * beats
        row[1] += div(n, 2) * 64 * 72
        row[2] += n * beats * 68
    for d in domains:
        if expected[d["domain"]] != [d["scanner_dot_busy"], d["q_read"], d["key_read"]]:
            raise ValueError("Paired scan counters disagree with candidate tails")
    return sum(row[1] for row in expected.values()) // 72


def price(run, base, prim):
    def load(path):
        return json.loads((run/path).read_text())

    packed = not (run / "metrics.json").exists()
    if packed:
        metrics = packed_inputs(run)
    else:
        metrics, check = load("metrics.json"), load("verify.json")
        if (metrics["mode"] != "andante" or metrics["real_gpu"] or not check["passed"]
                or not check["ids"]["exact_ok"] or not check["output"]["ok"]
                or not metrics["passed"] or check["Q"] != metrics["Q"]):
            raise ValueError(f"Expected a verified simulator run in {run}")
    hw, stats = load("trace/hw_config.json"), load("trace/stalls.json")
    events = read(run/"trace/events.csv")
    q, shards = metrics["Q"], metrics["shards"]
    if len(events) != q * (1 if shards == 1 else shards + 1):
        raise ValueError("Incomplete event list")
    modes = [int(e["mode"]) for e in events]
    if ((modes.count(0), modes.count(1), modes.count(2)) !=
            ((q, 0, 0) if shards == 1 else (0, q * shards, q))
            or any(int(e["valid_count"]) != 512 for e in events)):
        raise ValueError("Complete Top-512 commands required")
    p = Point("B", hw["fp4_lanes"], metrics["rows_per_domain"], hw["key_banks"], hw["max_credits"],
              hw["vectors_per_bank"], hw["index_kib"], hw["rank_sram_bytes_per_pair"] // 1024,
              hw["cmd_fifo_depth"], hw["score_fifo_depth"], hw["num_out_slots_per_pair"],
              lookahead=hw.get("score_lookahead", 0), q_fanout=hw.get("q_fanout", 1))
    if not p.fits() or hw["num_sms"] != 170 or hw["num_domains"] != 43:
        raise ValueError("Unsupported resource profile")
    if p.lookahead and (shards != 1 or p.group > 2):
        raise ValueError("Staged multi-row arbitration is not costed")
    if hw["q_port_bytes_per_cycle"] != 72 * (p.lanes // p.q_fanout):
        raise ValueError("Unexpected Q port width")
    if (p.q_fanout == 2 or p.rank_kib == 64) and (shards != 1 or any(int(e["slot"]) % 2 for e in events)):
        raise ValueError("Paired or compact mode requires even-slot CSA scoring")
    a = area(p, base["center"])
    die = area(p, base["center"], sms=192)
    agg = stats["aggregate"]
    dots = sum(int(e["candidates"]) for e in events if int(e["mode"]) != 2) * 64
    if dots != agg["total_dots"] or sum(d["dots"] for d in stats["domains"]) != dots:
        raise ValueError("Trace and counter work disagree")
    # One 96-byte descriptor and 4,608 Q/weight bytes per command.
    if "key_fill_bytes" in stats["domains"][0]:
        fill = sum(d["key_fill_bytes"] for d in stats["domains"])
    elif shards == 1:
        fill = agg["mem_read_sector_bytes"] - q * (96 + 4608)
    else:
        raise ValueError("Sharded runs require explicit Key fill counters")
    if fill <= 0:
        raise ValueError("Invalid DMA counters")
    busy = agg["scanner_dot_busy"]
    link = sum((4608 if int(e["slot"]) % 4 else 0) + (2056 if int(e["slot"]) % 2 else 0)
               + (8 * int(e["candidates"]) if int(e["pair"]) else 0) for e in events)
    if "link_bytes" in stats["domains"][0]:
        link = sum(d["link_bytes"] for d in stats["domains"])
    elif shards > 1:
        raise ValueError("Sharded runs require explicit link counters")
    rank = sum(rank_traffic(int(e["candidates"]), int(e["mode"])) for e in events)
    rank_cycles = sum(d["rank0_busy"] + d["rank1_busy"] for d in stats["domains"])
    dt = stats["gpu_tot_sim_cycle"] / MHZ / q
    # A 144-byte Key port admits one or two distinct 68-byte records per busy edge.
    reads = (busy, busy * 2)
    if "key_read" in stats["domains"][0]:
        actual = sum(d["key_read"] for d in stats["domains"]) / 68
        if not busy <= actual <= busy * 2:
            raise ValueError("Key port exceeded")
        reads = (actual, actual)
    # rank already includes one 8-byte enqueue and dequeue per score.
    # Replace those bytes by paired or masked 128-bit bank transactions.
    scores = [int(e["candidates"]) for e in events] if p.lookahead else []
    low_bytes = rank + sum(32 * div(n, 2) - 16 * n for n in scores)
    high_bytes = rank + 16 * sum(scores)
    q_reads = paired_reads(p, events, stats["domains"]) if p.q_fanout == 2 else dots
    low, high = (energy(prim, dots, k, fill, b, rank_cycles, link, q * shards, q_reads=q_reads) / q
                 for k, b in zip(reads, (low_bytes, high_bytes)))
    active = sum(d["dots"] > 0 for d in stats["domains"])
    periods = busy + agg["scanner_wait_key"] + agg["rank_backpressure"]
    owner = next((p for p in run.parents if (p / "run.json").exists()), None)
    if owner is None:
        owner = run.parent.parent if run.parent.name == "snapshot" else run.parent.parent.parent
    return dict(run=owner.name if packed else run.name, fixture=metrics["fixture"],
                schedule=metrics["schedule"], group_plan=",".join(map(str, metrics.get("group_plan", []))),
                rows=q, lanes=p.lanes,
                q_fanout=p.q_fanout, q_read_bytes=q_reads*72, rank_kib=p.rank_kib,
                cmd_depth=p.cmd_depth, tags_per_pair=p.id_depth,
                shards=shards, banks=p.banks, credits=p.credits, domains_used=active, cycles=stats["gpu_tot_sim_cycle"], simulated_us_per_row=dt,
                active_scan_fraction=busy / periods, key_wait_fraction=agg["scanner_wait_key"] / periods,
                rank_wait_fraction=agg["rank_backpressure"] / periods, credit_wait=agg["credit_wait"],
                dot_and_bf16=agg["concurrent_dot_and_bf16_mma_cycles"], dot_count=dots,
                key_refill_bytes=fill, rank_bytes=rank, link_bytes=link, net_pct=a["net_pct"],
                lookahead=p.lookahead, rank_reservation_B=p.live_rank_bytes,
                min_rank_macro_B=p.physical_rank_min, low_rank_macro_B=low_bytes,
                high_rank_macro_B=high_bytes, physical_gross_mm2=die["gross_mm2"],
                physical_net_mm2=die["net_mm2"], physical_net_pct=die["net_pct"],
                low_dynamic_uj=low, high_dynamic_uj=high, low_dynamic_w=low / dt, high_dynamic_w=high / dt,
                **{f"retention_{mw}mw_uj": dt * a["gross_mm2"] / base["center"]["domain_mm2"] * mw / 1000
                   for mw in (1, 10, 50)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiments", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("runs", nargs="+", type=Path, help="E5 verified diagnostic or packed case directories")
    args = ap.parse_args()
    _, base, prim = collect_inputs(args.experiments)
    save(args.output, [price(path, base, prim) for path in args.runs])

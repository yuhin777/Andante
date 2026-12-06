#!/usr/bin/env python3
"""Screen CSA mappings under whole-die caps. All service and PPA outputs are estimates."""

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import product
from pathlib import Path

SMS, MHZ, DIE, CHUNK = 170, 2895, 750, 1024
# SMs served by one scanner, SMs served by one rank slice.
PLACEMENTS = {"local": (1, 1), "pair": (2, 2), "quad": (4, 4), "B": (4, 2),
              "pair_quad": (2, 4), "multicast": (1, 1), "tree": (1, 1)}
E1 = "level1-rtx5090/e01-e02-matrix/results/20261204-pr23-3326929/results/prefill-matrix/summary.csv"
E13 = "level3-rtl/e13-ppa/results/20261205-b-b20-estimate"
SCENARIOS = {"low": (.75, .02), "center": (.65, .07), "high": (.50, .15)}


def div(n, d):
    return (n + d - 1) // d


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


@dataclass(frozen=True)
class Point:
    placement: str
    lanes: int
    group: int
    banks: int
    credits: int
    tile: int = 32
    index_kib: int = 64
    rank_kib: int = 96
    cmd_depth: int = 16
    score_depth: int = 32
    id_depth: int = 2
    run: int = 32
    lookahead: int = 0
    q_fanout: int = 1

    @property
    def scan(self):
        return PLACEMENTS[self.placement][0]

    @property
    def rank(self):
        return PLACEMENTS[self.placement][1]

    @property
    def shards(self):
        return 4 if self.placement == "tree" else 1

    @property
    def fanout(self):
        return 4 if self.placement == "multicast" else 1

    @property
    def streams(self):
        if self.shards * self.fanout > 1 or self.placement == "B":
            return SMS // 4
        return SMS // self.scan + min(1, (SMS % self.scan) // self.group)

    @property
    def engines(self):
        return self.streams * self.shards * self.fanout

    @property
    def active_rank(self):
        return min(self.engines * self.group, div(self.engines * self.scan, self.rank))

    @property
    def live_rank(self):
        return div(self.group * self.rank, self.scan)

    @property
    def key_bytes(self):
        return self.banks * self.tile * 144

    @property
    def q_bytes(self):
        return self.index_kib * 1024 - self.key_bytes

    @property
    def live_rank_bytes(self):
        return self.live_rank * 16384 * (1 + bool(self.lookahead)) + self.id_depth * 4096

    @property
    def physical_rank_min(self):
        # Two 128-bit banks form the independent staging read and write paths.
        work = self.live_rank * 16384 + self.id_depth * 4096
        return (div(work, 16384) + (2 if self.lookahead else 0)) * 16384

    def fits(self):
        return (1 <= self.group <= self.scan and self.lanes % 2 == 0 and self.lanes > 0
                and (self.q_fanout == 1 or (self.q_fanout == 2 and self.placement == "B"
                     and self.group <= 2 and self.lanes <= 64))
                and self.group * 4608 <= self.q_bytes and self.live_rank <= self.id_depth
                and self.live_rank_bytes <= self.rank_kib * 1024 and self.score_depth >= self.run
                and self.lookahead in range(0, 513, 32)
                and (not self.lookahead or (self.placement == "B" and
                     self.physical_rank_min <= self.rank_kib * 1024)))


def area(p, base, scenario="center", sms=SMS):
    """Scale E13 B components, then place logic and integrate the new macro mix."""
    util, halo = SCENARIOS[scenario]
    ns = div(sms, p.scan)
    nr = ns * (p.scan // p.rank) if p.scan >= p.rank else div(sms, p.rank)
    width = p.lanes / 16
    # 64 x 64-bit 1R1W Q banks, nine per unique head read. Preserve the advertised capacity.
    q_heads = p.lanes // p.q_fanout
    qb = 9 * q_heads * div(p.q_bytes, 512 * 9 * q_heads)
    kb = 18 * p.banks * div(p.tile, 32)
    rb = div(p.rank_kib, 16)
    # One 64-bit descriptor pointer per ring entry. Active command and FIFO flops
    # are charged even if a mapping does not sustain full slot occupancy.
    slot_bits = p.scan * (64 * p.cmd_depth + 96 * 8 + 64 * p.score_depth)
    if p.q_fanout == 2:
        # Second FP32 vector per active pair and a registered Q fanout path.
        # Keep both feeder branches and all dot lanes at full cost below.
        slot_bits += div(p.scan, p.rank) * 64 * 32 + q_heads * 72 * 8
    if p.lookahead:
        # Per slot, two phase-tagged pointers and one partial 128-bit word.
        # One 256-bit bypass register per pair. Steering is a register proxy.
        slot_bits += p.scan * (2 * ((p.score_depth + p.lookahead - 1).bit_length() + 1) + 128)
        slot_bits += 256 * div(p.scan, p.rank)
    dma_bits = max(0, p.credits - 32) * 32 + p.banks * (2 * div(p.tile * 144, 32) + 64)
    # SM doorbell/ACK path, release tags, 64 B link pipeline and multicast branches.
    sm_bits = sms * 128 + nr * 128 * p.id_depth
    fabric_bits = (512 * ns if p.scan > 1 or p.rank > 1 else 0)
    fabric_bits += 512 * (ns - div(ns, 4)) if p.fanout > 1 else 0
    bit_cost = base["queue_ctrl"] / 4096
    logic = dict(dot=ns * width * base["dot"], q_feed=ns * width * base["q_feeds"],
                 key_feed=ns * base["key_feeds"], reduction=ns * width * base["scale_weight_reduction"],
                 rank_logic=nr * (p.run / 2 + 512 / p.run) / 64 * base["rank_logic"],
                 dma_control=ns * (4096 + dma_bits) * bit_cost, ring_score=ns * slot_bits * bit_cost,
                 sm_mod=sm_bits * bit_cost, network=fabric_bits * bit_cost)
    memory = dict(q_sram=ns * qb / 144 * base["q_banks"], key_sram=ns * kb / 36 * base["key_banks"],
                  rank_sram=nr * rb / 12 * base["rank_banks"])
    white = sum(logic.values()) * (1 / util - 1)
    core = sum(logic.values()) + white + sum(memory.values())
    gross = core * (1 + halo)
    return dict(**logic, **memory, whitespace=white, integration=halo * core,
                gross_mm2=gross, net_mm2=gross, net_pct=gross / DIE * 100,
                scanners=ns, slices=nr, q_banks=qb, key_banks_1rw=kb, rank_banks_1r1w=rb,
                physical_kib=ns * (qb / 2 + kb / 4) + nr * rb * 16,
                live_kib=(p.engines * (p.group * (4608 + 16384 * (1 + bool(p.lookahead))) + p.key_bytes)
                          + p.active_rank * p.id_depth * 4096) / 1024)


def workloads(matrix):
    rows = []
    for r in read(matrix):
        batch, length = int(r["batch"]), int(r["final_tokens"])
        if (batch not in (1, 32) or length not in (131072, 262144)
                or int(r["new_tokens"]) != CHUNK):
            continue
        if r["e1_status"] != "ok":
            raise ValueError(r["shape"])
        full = float(r["full_ms"]) * 1000 / (batch * CHUNK)
        i, a = float(r["index_us_per_query"]), float(r["attention_us_per_query"])
        rows.append(dict(shape=r["shape"], length=length, batch=batch, full=full, index=i,
                         attention=a, residual=full-i-a, ideal=full-min(i, a)))
    if len({r["shape"] for r in rows}) != 4 or len(rows) != 4:
        raise ValueError("Expected exactly four successful E1 matrix rows")
    return sorted(rows, key=lambda r: (r["batch"], r["length"]))


@lru_cache(None)
def traffic(length, reuse, shards):
    # Average sector demand across one request, with no sharing across requests.
    visible = [(length - CHUNK + i + 1) // 4 for i in range(CHUNK)]
    extent = 0
    for i in range(0, CHUNK, reuse):
        n = max(visible[i:i+reuse])
        # Sector-aligned packed shard starts, including the last causal tail.
        extent += 32 * sum(div((n // shards + (j < n % shards)) * 68, 32) for j in range(shards))
    return sum(visible) / CHUNK, extent / CHUNK


def service(p, w, a, prim, *, rtt=547, miss=.25, clock=1., reuse=True, stripe=True, dma_scale=1., rank_scale=1.):
    """Optimistic steady service with finite windows. No validation or speedup claim."""
    if p.lookahead or p.q_fanout != 1:
        raise ValueError("Staged or paired timing requires an endpoint trace")
    length = w["length"]
    cols = p.group * p.fanout if reuse else 1
    n, key = traffic(length, cols, p.shards)
    dots = 64 * n
    ns, nr = a["scanners"], p.active_rank
    # Whole groups only for tree/multicast. Tail capacity otherwise uses available slots.
    streams, engines = p.streams, p.engines
    live = streams * p.group * p.fanout
    # Run sorting, retained winner merging, ascending ID reorder and ID copy.
    stages = int(math.log2(p.run))
    stages = stages * (stages + 1) // 2
    run_cycles = stages + 2 * div(p.run * 8, 32)
    runs = 512 // p.run
    merge = 512 + div(runs + 1, 4)
    reorder = runs * run_cycles + 512 + div(runs, 4) + 2 * div(2056, 32)
    rank_cycles = n / 512 * (runs * run_cycles + merge) + reorder
    rank_bytes = n * (40 + (runs + 1) * 8 / 512) + 2 * 8192 + 4112
    # 4-KiB shard runs go through memory in each direction.
    spill = 2 * p.shards * 4096 if p.shards > 1 else 0
    if spill:
        rank_cycles += 512 + spill / 32 + 15 + p.shards * 2 * div(4104, 32)
        rank_bytes += spill + 4096
    # Descriptor store/read, doorbell, completion publication/acquire, final ID
    # write + four reads, four release sectors. One unsplit consumer, four head CTAs.
    commands = p.shards + int(p.shards > 1)
    control = commands * (2 * 96 + 32 + 32 + 32) + 2048 * 5 + 4 * 32
    producer = key + 4608 * p.shards + spill + control
    consumer = 4 * 640 * 1024 + 2 * 65536 + 4 * 640 * 4
    l2 = producer + consumer
    # No inter-request Key hits. First touch per request always misses.
    unique = length / 4 * 68 / CHUNK
    dram = unique + (key - unique) * miss + 640 * 1024 + 2 * 65536 + 4608 * p.shards
    link = ((1 - 1 / p.scan) * 4608 + (1 - 1 / p.rank) * 2056
            + (1 - min(p.scan, p.rank) / max(p.scan, p.rank)) * 8 * n
            + (p.fanout - 1) * key)
    credits = p.credits - (8 if p.credits >= 64 else 0)
    tile_bytes = p.tile * 68
    # A bank being consumed cannot refill. The lookahead must cover a full RTT
    # and injection/response serialization. Multicast uses one DMA per four SMs.
    replies = min(5, p.scan if stripe else 1)
    issue = min(32 * replies, credits * 32 / rtt, 144)
    bank_rate = (p.banks - 1) * tile_bytes / (rtt + tile_bytes / (32 * replies))
    dma = streams * p.shards * min(issue, bank_rate) * dma_scale
    # 32-tuple FIFO has to wait through the six-cycle score pipe before popping.
    fifo = 6 * n / p.run if p.score_depth == p.run else 0
    scan_busy = dots / p.lanes
    stages_cyc = dict(dot=scan_busy / engines / clock,
                      rank=rank_cycles / nr / clock / rank_scale,
                      row_dependency=(scan_busy + (n / 512 * merge + reorder) / rank_scale + fifo) / (live * p.shards) / clock,
                      dma=key / dma, link=link / (64 * streams * p.shards) / clock,
                      l2=l2 / (96 * 32 * 2317 / MHZ), dram=dram / (1766528 / MHZ),
                      icnt=l2 / (SMS * 32), l1=consumer / (SMS * 32),
                      attention=w["attention"] * MHZ)
    bottleneck = max(stages_cyc, key=stages_cyc.get)
    cadence = stages_cyc[bottleneck]
    # Assume the independent attention stage stays unchanged in this budget scenario.
    period = (cadence + (3 * rtt + 6) / live) / MHZ
    # An independent finite-batch arithmetic bound. At least one engine receives
    # ceil(rows * shards / engines) commands, each at least as long as the first row.
    batch_rows = w["batch"] * CHUNK
    min_command = (length - CHUNK + 1) // 4 // p.shards
    finite_dot_us = (div(batch_rows * p.shards, engines) * min_command * 64
                     / (p.lanes * MHZ * clock))
    side = energy(prim, dots, scan_busy, key, rank_bytes, rank_cycles, link, p.shards)
    standby = .010 * a["gross_mm2"] / .43290800950064146
    return dict(shape=w["shape"], dots=dots, candidates=n, inflight=live,
                finite_dot_bound_us=finite_dot_us, finite_dot_bound_us_per_row=finite_dot_us / batch_rows,
                index_dots_per_bf16_mac=dots / (2 * 64 * 640 * 512),
                scanner_to_consumer_rate=w["attention"] * MHZ * engines * clock / scan_busy,
                min_ready_rows_for_full_ctas=div(SMS, 4), resident_consumer_ctas_per_sm=102400 // 89040,
                key_bytes=key, q_read_bytes=dots * 72, key_read_bytes=scan_busy * 68,
                rank_bytes=rank_bytes, link_bytes=link, l2_bytes=l2, dram_bytes=dram,
                producer_bytes=producer, bottleneck=bottleneck, **{k+"_cycles": v for k, v in stages_cyc.items()},
                service_us=period, steady_qps=1e6 / period, qps_mm2=1e6 / period / (DIE+a["gross_mm2"]),
                target_headroom_us=max(w["index"], w["attention"]) - period,
                budget_fraction=(w["index"] + w["attention"] - period) / min(w["index"], w["attention"]),
                dot_util=scan_busy / (ns * period * MHZ * clock), rank_util=rank_cycles / (nr * period * MHZ * clock * rank_scale),
                attention_util=w["attention"] / period, dynamic_uj=side, dynamic_w=side / period,
                standby_w=standby, incremental_uj=side + standby * period,
                incremental_1mw_uj=side + .1 * standby * period, incremental_50mw_uj=side + 5 * standby * period)


def energy(prim, dots, key_reads, key_fill, rank_bytes, rank_cycles, link, shards, *, q_reads=None):
    """E13 checkpoint activity per D128 and CACTI event energy in microjoules."""
    q, k, rank = (prim["bank"][x] for x in ("q", "key", "rank"))
    cell = prim["cells"]["asap7"]
    feed, cmp = (cell[x]["activity"]["0.25"]["dynamic_nj"] for x in ("feed", "rank"))
    dot = dots * prim["sampled_dot_nj"]["asap7-v4-16"]
    logic = (dot + 2 * (dots + key_reads) * feed + 16 * rank_cycles * cmp) * 1.15**2
    if q_reads is None:
        q_reads = dots
    mem = (q_reads * 9 * q["read_nj"] + 576 * shards * q["write_nj"]
           + 9 * key_reads * k["read_nj"] + key_fill / 68 * 9 * k["write_nj"]
           + rank_bytes / 32 * (rank["read_nj"] + rank["write_nj"])
           + key_fill / 32 * (q["read_nj"] + q["write_nj"]))
    route = ((dots * 144 + (key_reads + key_fill / 68) * 72) * 60 + link * 1000)
    wire = .5 * .25 * route * 8 * .173323 * .7**2 * 1e-6
    return (logic + mem * math.sqrt(.027 / (146 * .045**2)) * .7**2 + wire) / 1000


def sweep():
    # Different physical designs may reach the same logical working set.
    for name, (scan, rank) in PLACEMENTS.items():
        for g in (1, 2, 4):
            if g > scan:
                continue
            live = div(g * rank, scan)
            for lanes, (banks, credits, tile), (cmd, fifo, run), compact in product(
                    (4, 6, 8, 12, 16, 18, 20, 24, 28, 32, 36, 40),
                    ((2, 32, 32), (2, 128, 32), (4, 128, 32), (4, 224, 32),
                     (6, 256, 32), (8, 256, 32), (8, 512, 32), (4, 256, 64)),
                    ((16, 32, 32), (4, 64, 32), (8, 64, 64)), (False, True)):
                tags = max(2, live)
                p = Point(name, lanes, g, banks, credits, tile, 64, 96, cmd, fifo, tags, run)
                if compact:
                    p = replace(p, index_kib=div(p.key_bytes + g * 4608, 1024),
                                rank_kib=16 * div(p.live_rank_bytes, 16384))
                if p.fits():
                    yield p


def budgets(work, rtt):
    rows = []
    for w in work:
        n, key = traffic(w["length"], 4, 1)
        for recovery in (1, .9):
            interval = (w["index"] + w["attention"] - recovery * min(w["index"], w["attention"])) * MHZ
            scores = n / interval
            # Four lockstep queries per B domain. This is a minimum for this mapping.
            lanes = 2 * math.ceil(scores * 64 / 42 / 2)
            bank_count = math.ceil((rtt + 2176 / 128) * key / interval / 42 / 2176) + 1
            slowest_row = n * 64 / lanes + 3 * rtt + 6
            rows.append(dict(**w, recovery=recovery, budget_cycles=interval,
                             dots_per_cycle=scores * 64, scores_per_cycle=scores, topk_per_cycle=scores,
                             q_sram_Bpc=scores * 64 * 72, key_sram_Bpc=scores * 64 * 68 / lanes,
                             key_refill_Bpc=key / interval, link_Bpc=(3456 + 1028 + n * 4) / interval,
                             min_lanes_per_full_domain=lanes, min_key_banks=bank_count,
                             min_key_credits_per_domain=math.ceil(key / interval / 42 * rtt / 32),
                             min_live_rows=math.ceil(slowest_row / interval),
                             min_index_bytes_per_domain=bank_count * 4608 + 4 * 4608,
                             min_rank_bytes_per_domain=2 * (2 * 16384 + 2 * 4096)))
    return rows


def collect_inputs(root):
    base = {r["scenario"]: {k: float(v) for k, v in r.items() if k not in ("scenario", "design") and v}
            for r in read(root/E13/"area.csv") if r["design"] == "B"}
    prim = json.loads((root/E13/"primitives.json").read_text())
    return workloads(root/E1), base, prim


def skyline(rows, x, y):
    best = -math.inf
    for row in sorted(rows, key=lambda r: (r[x], -r[y])):
        if row[y] > best:
            best = row[y]
            yield row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiments", type=Path, help="Main checkout's local experiments directory")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    work, base, prim = collect_inputs(args.experiments)
    save(out/"budgets.csv", budgets(work, 547))
    points, rows = list(sweep()), []
    for i, p in enumerate(points):
        a = area(p, base["center"])
        service_rows = [service(p, w, a, prim) for w in work]
        rates = [r["budget_fraction"] for r in service_rows[:2]]
        implemented = (p.placement == "B" and p.tile == 32 and p.rank_kib == 96
                       and p.run == 32 and p.score_depth == 32)
        rows.append(dict(id=i, **asdict(p), fp8_lanes=p.lanes // 2, prefetch=p.banks-1,
                         endpoint_config=implemented, net_pct=a["net_pct"],
                         full_die_pct=area(p, base["center"], sms=192)["net_pct"],
                         physical_kib=a["physical_kib"], live_kib=a["live_kib"],
                         worst_budget_fraction=min(rates),
                         geomean_qps=math.sqrt(service_rows[0]["steady_qps"] * service_rows[1]["steady_qps"]),
                         worst_dynamic_w=max(r["dynamic_w"] for r in service_rows),
                         worst_sidecar_w=max(r["dynamic_w"] for r in service_rows)
                         + .01 * area(p, base["center"], sms=192)["gross_mm2"] / base["center"]["domain_mm2"],
                         worst_incremental_uj=max(r["incremental_uj"] for r in service_rows),
                         **{f"{r['shape']}_{k}": r[k] for r in service_rows
                            for k in ("service_us", "bottleneck", "producer_bytes")}))
    save(out/"grid.csv", rows)
    save(out/"pareto.csv", list(skyline(rows, "net_pct", "worst_budget_fraction")))
    # Three-objective envelope. Include points that trade incremental energy for speed.
    power_front = []
    for row in sorted(rows, key=lambda r: (r["net_pct"], -r["worst_budget_fraction"], r["worst_incremental_uj"])):
        if not any(pr["worst_budget_fraction"] >= row["worst_budget_fraction"]
                   and pr["worst_incremental_uj"] <= row["worst_incremental_uj"] for pr in power_front):
            power_front.append(row)
    save(out/"energy-pareto.csv", power_front)
    traffic_rows = []
    for name in PLACEMENTS:
        for w in work:
            k = w["shape"] + "_producer_bytes"
            for r in skyline([dict(x, saved=-x[k]) for x in rows if x["placement"] == name],
                             "physical_kib", "saved"):
                traffic_rows.append(dict(placement=name, shape=w["shape"], id=r["id"],
                                         physical_kib=r["physical_kib"], live_kib=r["live_kib"],
                                         producer_bytes=-r["saved"]))
    save(out/"capacity-traffic.csv", traffic_rows)
    best, chosen = [], set()
    for replicas, cap, name in product(("net_pct", "full_die_pct"), (3, 5), (*PLACEMENTS, "endpoint")):
        eligible = [r for r in rows if r[replicas] <= cap and
                    (r["endpoint_config"] if name == "endpoint" else r["placement"] == name)]
        choice = dict(sms=SMS if replicas == "net_pct" else 192, cap=cap, family=name, eligible=len(eligible))
        if eligible:
            r = max(eligible, key=lambda x: (x["worst_budget_fraction"], x["geomean_qps"], -x[replicas]))
            chosen.add(r["id"])
            choice.update(id=r["id"], area_pct=r[replicas], worst_budget_fraction=r["worst_budget_fraction"],
                          geomean_qps=r["geomean_qps"])
        else:
            choice.update(id="", area_pct="", worst_budget_fraction="", geomean_qps="")
        best.append(choice)
    save(out/"caps.csv", best)
    power = []
    for cap, watts, endpoint in product((3, 5), (25, 50), (False, True)):
        ok = [r for r in rows if r["full_die_pct"] <= cap and
              r["worst_sidecar_w"] <= watts and (not endpoint or r["endpoint_config"])]
        if ok:
            r = max(ok, key=lambda x: (x["worst_budget_fraction"], x["geomean_qps"], -x["full_die_pct"]))
            chosen.add(r["id"])
            power.append(dict(cap=cap, max_w=watts, endpoint_only=endpoint, eligible=len(ok),
                              id=r["id"], full_die_pct=r["full_die_pct"],
                              worst_sidecar_w=r["worst_sidecar_w"], worst_budget_fraction=r["worst_budget_fraction"]))
    save(out/"power-caps.csv", power)
    for i, p in enumerate(points):
        if (p.placement == "B" and p.index_kib == 64 and p.group == 4 and p.cmd_depth == 16
                and p.tile == 32 and p.lanes in (16, 18, 20, 32, 36)):
            chosen.add(i)
    detail, costs = [], []
    for i in sorted(chosen):
        p = points[i]
        a = area(p, base["center"])
        for w in work:
            for label, overrides in (("base", {}), ("warm", dict(miss=0)), ("cold", dict(miss=1)),
                                     ("slow_clock", dict(clock=.5)), ("high_rtt", dict(rtt=800)),
                                     ("no_reuse", dict(reuse=False)), ("one_return", dict(stripe=False)),
                                     ("half_dma", dict(dma_scale=.5)), ("half_rank", dict(rank_scale=.5)),
                                     ("double_rank", dict(rank_scale=2.))):
                detail.append(dict(id=i, condition=label, **service(p, w, a, prim, **overrides)))
        for sc, sms in product(SCENARIOS, (SMS, 192)):
            cost = area(p, base[sc], sc, sms)
            # Counterfactual credit for two independently removable K64 units per SM.
            scale = base[sc]["q_feeds"] / base["center"]["q_feeds"]
            util, halo = SCENARIOS[sc]
            credit = 2 * sms * prim["cells"]["asap7"]["fp4"]["area_mm2"] * scale * (1 + halo) / util
            costs.append(dict(id=i, scenario=sc, sms=sms, **cost,
                              hypothetical_net_pct=(cost["gross_mm2"] - credit) / DIE * 100))
    save(out/"sensitivity.csv", detail)
    save(out/"cost.csv", costs)
    paths = [args.experiments/E1, args.experiments/E13/"area.csv", args.experiments/E13/"primitives.json",
             Path(__file__)]
    (out/"inputs.sha256").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n"
                                             for p in paths))
    print(f"Screened {len(points)} configurations and {len(chosen)} finalists or controls")


if __name__ == "__main__":
    main()

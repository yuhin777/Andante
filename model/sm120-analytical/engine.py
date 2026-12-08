"""Resident-wave events with finite SM, sector, link and memory budgets."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from math import ceil, inf, isfinite

from schema import Unsupported
from gather import PhysicalGather, SectorCache as Cache

TENSOR = ("fp4", "fp8", "bf16")
ALU = ("ffma", "imad", "shuffle", "reduce", "sfu")
STAGES = ("prepare", "index", "count_and_map", "attention")


def blocks(node, h):
    """Integer CTA packing. Register allocation rounds independently per warp."""
    if node.engine != "sm":
        return 1
    warps = ceil(node.threads / h["warp_size"])
    regs = warps * 256 * ceil(node.regs * h["warp_size"] / 256)
    smem = 256 * ceil(node.smem / 256)
    if (not 0 < node.threads <= h["thread_limit"] or node.regs > 255 or
            node.regs < 0 or not 0 <= node.smem <= h["smem_block"]):
        raise Unsupported(f"{node.name}: CTA exceeds hardware limits")
    capacity = min(h["max_blocks"], h["registers"] // max(1, regs),
                   h["smem"] // max(1, smem), h["warps"] // warps)
    if not capacity:
        raise Unsupported(f"{node.name}: no resident CTA")
    return int(capacity)


def memory(node, cache, first, last, active, h):
    """Partition each traffic stream into resident-wave intervals in issue order."""
    totals = Counter()
    for t in node.traffic:
        if isinstance(t, PhysicalGather):
            totals.update(t.access(cache, first, last, node.ctas))
            continue
        if not t.size:
            continue
        if not 0 < t.unique <= t.size or t.offset < 0:
            raise Unsupported(f"{node.name}: invalid traffic range")
        # Place repeated passes back at the start of the same address interval.
        # A single-wave read of the same sector by many CTAs can merge before fill.
        passes, tail = divmod(t.size, t.unique)
        width = ceil((t.offset % 32 + t.unique) / 32)
        sectors = passes*width + (ceil((t.offset % 32 + tail)/32) if tail else 0)
        base = t.offset // 32
        a, b = (sectors * x // node.ctas for x in (first, last))
        n = b - a
        if not n:
            continue
        if t.write:
            totals["stores"] += n
        else:
            totals["reads"] += n
        # Touch the distinct footprint at most once. The remaining passes hit
        # only if the working set fits, or readers are co-resident and aligned.
        p = a % width
        distinct = min(width, n)
        top = min(width, p + distinct)
        hits = cache.touch(t.tag, base + p, base + top)
        if p + distinct > width:
            hits += cache.touch(t.tag, base, base + p + distinct - width)
        if t.write:
            # Charge dirty traffic at store time, without a read for ownership.
            continue
        if width > cache.capacity and distinct == width and not t.mergeable:
            # In a complete cyclic walk the prior tail is evicted before reuse.
            hits = 0
        miss = distinct - hits
        repeat = n - distinct
        merge = min(repeat, miss * max(0, active - 1)) if t.mergeable else 0
        if width > cache.capacity:
            # Beyond capacity only concurrent readers can share a cold fetch.
            miss += repeat - merge
        if t.scattered:
            totals["scattered"] += n
            totals["scattered_misses"] += miss
        totals["misses"] += miss
        totals["merges"] += merge
        totals["hits"] += n - miss - merge
    return totals


def demands(node, h, cache, first, last):
    """Service cycles on each resource at full allocation for this wave."""
    count = last - first
    sms = min(count, h["sms"])
    frac = count / node.ctas
    w = Counter(node.work)
    ops = TENSOR + ALU + ("other",)
    if set(w) - set(ops) - {"shared", "barriers"}:
        raise Unsupported(f"{node.name}: unknown instruction family {set(w) - set(ops)}")
    cost = {k: w[k] * frac / (sms * h[k + "_rate"]) for k in TENSOR + ALU}
    # A single warp issue path and four tensor partitions. Different native
    # MMA shapes share slots. Autonomous K64 never contributes native capacity.
    local = dict(tensor=sum(cost[k] for k in TENSOR),
                 issue=sum(w[k] for k in ops) * frac / (sms * h["issue_rate"]),
                 shared=w["shared"] * frac / (sms * h["shared_bw"]),
                 critical=node.floor, sync=w["barriers"] * h["barrier"] / node.ctas)
    local.update({k: cost[k] for k in ALU})
    if node.cta_cycles:
        local["critical"] = max(node.floor, max(node.cta_cycles[first:last]))
    # Test a shared front end. Tensor dispatch reserves its grant slots,
    # while non-MMA instructions need one partition issue slot each.
    scalar = sum(w[k] for k in ALU + ("other",)) * frac / (sms * h["issue_rate"])
    local["dispatch"] = local["tensor"] + scalar
    if node.launch and node.engine == "sm":
        local["allocation"] = max(count/h["cta_rate"], count*ceil(node.threads/32)/h["warp_rate"])
    traffic = memory(node, cache, first, last, count, h)
    reads, writes = traffic["reads"], traffic["stores"]
    l2 = 32 * (reads + writes)
    dram = 32 * (traffic["misses"] + writes)
    limit = h["mlp"]
    if node.engine == "dma":
        limit = min(limit, h["dma_credits"])
    else:
        # One coalesced 128 B transaction per resident warp per pipeline step.
        warps = ceil(node.threads / 32) * count / sms
        limit = min(limit, warps * node.sectors_per_warp * min(node.depth, h["async_groups"]))
    miss = traffic["misses"] / max(1, reads)
    latency = h["l2_latency"] + miss * (h["dram_latency"] - h["l2_latency"])
    local["outstanding"] = max(latency, (reads + writes) * latency / (limit * sms)) if l2 else 0
    links = dict(l2=l2 / h["l2_bw"], fabric=l2 / h["fabric_bw"], dram=dram / h["dram_bw"])
    # Isolated sectors also use the same links. Charge extra serialization
    # only for sectors that cannot share a burst with a neighbor.
    for key, sectors in (("l2", traffic["scattered"]), ("dram", traffic["scattered_misses"])):
        links[key] += 32 * sectors * max(0., 1/h[key+"_scatter_bw"] - 1/h[key+"_bw"])
    # Both engines start at SM zero and pack a uniform active prefix.
    # Concurrent waves share the first SM's injection budget. No reader
    # can borrow the unused credits of an inactive SM on a short wave.
    links["credits"] = (reads + writes) * latency / (h["mlp"] * sms)
    return local, links, traffic


def response(population, delay, service):
    """Single exponential server with a nonqueued delay, one customer per warp."""
    if type(population) is not int or population <= 0 or min(delay,service) <= 0:
        raise ValueError("positive population and service required")
    queue = 0
    for n in range(1,population+1):
        residence = service * (1+queue)
        queue = n * residence / (delay+residence)
    return delay+residence


def fair_rates(jobs):
    """Max-min fair normalized progress per cycle under linear service constraints."""
    rates = [0.] * len(jobs)
    free = set(range(len(jobs)))
    resources = {key for _, demand in jobs for key in demand}
    while free:
        limits = [(1 / jobs[i][0] - rates[i], {i}) for i in free]
        for key in resources:
            users = {i for i in free if jobs[i][1].get(key, 0)}
            if users:
                remaining = 1 - sum(rates[i] * d.get(key, 0) for i, (_, d) in enumerate(jobs))
                limits.append((remaining / sum(jobs[i][1][key] for i in users), users))
        delta, fixed = min(limits, key=lambda x: x[0])
        for i in free:
            rates[i] += max(0, delta)
        free -= fixed
    return rates


@dataclass
class Job:
    node: object
    start: float
    capacity: int
    first: int = 0
    ready: float = 0
    remaining: float = 0
    bound: float = 0
    links: dict = None
    unconstrained: float = 0


def run(nodes, h, *, warm=0):
    """One serialized grid per engine. DMA and compute share transaction budgets."""
    cache = Cache(h["l2_bytes"])
    by_name = {n.name: n for n in nodes}
    if not nodes or len(by_name) != len(nodes):
        raise Unsupported("empty DAG or duplicate node names")
    children = defaultdict(list)
    indegree = {}
    for n in nodes:
        if (n.engine not in ("sm", "dma", "control") or n.stage not in STAGES or n.ctas < 1
                or (n.cta_cycles and len(n.cta_cycles) != n.ctas)
                or n.depth < 1 or n.sectors_per_warp < 1 or any(not isfinite(x) or x < 0 for x in
                                      (*n.work.values(), n.serial, n.floor, n.prologue, *n.cta_cycles))):
            raise Unsupported(f"invalid work in {n.name}")
        if n.engine != "sm" and n.work:
            raise Unsupported("non-SIMT engine cannot consume warp issue")
        for dep in n.deps:
            if dep not in by_name:
                raise Unsupported(f"unknown predecessor {dep}")
            children[dep].append(n)
        indegree[n.name] = len(n.deps)
    if any(n.engine == "dma" for n in nodes) and any(n.work.get("fp4") for n in nodes):
        raise Unsupported("native K64 cannot also be assigned to private scoring")

    def replay():
        pending = indegree.copy()
        queues = {engine: deque() for engine in ("sm", "dma", "control")}
        for n in nodes:
            if not pending[n.name]:
                queues[n.engine].append(n)
        now = 0.
        first_qk = inf
        stats, service, stages = Counter(), Counter(), Counter()
        active, timeline = {}, {}
        while active or len(timeline) < len(nodes):
            for engine, queue in queues.items():
                if engine not in active and queue:
                    n = queue.popleft()
                    cap = blocks(n, h)
                    launch = h["launch"] if n.launch else 0
                    j = Job(n, now, int(cap * h["sms"]), ready=now + launch + n.serial)
                    active[engine] = j
                    timeline[n.name] = dict(stage=n.stage, engine=engine, start=now, resident=cap,
                                            waves=0, demand=Counter(), traffic=Counter())
                    stats["launches"] += int(n.launch)
                    for k, v in n.stats.items():
                        stats[k] = max(stats[k], v) if k.startswith("max_") else stats[k] + v
            if not active:
                raise Unsupported("dependency cycle or missing completion")
            live, end = [], inf
            for j in active.values():
                if j.ready > now:
                    end = min(end, j.ready)
                    continue
                if not j.remaining:
                    n = j.node
                    if n.qk:
                        first_qk = min(first_qk, now + n.prologue)
                    last = min(n.ctas, j.first + j.capacity)
                    local, links, traffic = demands(n, h, cache, j.first, last)
                    j.bound = max(1., *local.values())
                    j.links, j.remaining = links, 1.
                    own = max(j.bound, *links.values())
                    j.unconstrained += own
                    rec = timeline[n.name]
                    rec["waves"] += 1
                    rec["traffic"].update(traffic)
                    rec["demand"].update(local)
                    rec["demand"].update(links)
                    stats.update(traffic)
                    for k, v in local.items():
                        service[k] += v * min(h["sms"], last - j.first)
                live.append(j)
            rates = fair_rates([(j.bound, j.links) for j in live])
            dt = min([end - now] + [j.remaining / r for j, r in zip(live, rates)])
            if not isfinite(dt) or dt <= 0:
                raise Unsupported("no forward progress")
            now += dt
            if len(live) > 1:
                stats["overlap_cycles"] += dt
            for j, rate in zip(live, rates):
                j.remaining -= dt * rate
                if j.remaining > 1e-10:
                    continue
                j.remaining = 0
                n = j.node
                j.first += j.capacity
                if j.first < n.ctas:
                    j.ready = now + n.serial
                    continue
                del active[n.engine]
                rec = timeline[n.name]
                duration = now - j.start
                stages[n.stage] += duration
                delay = duration - j.unconstrained - n.serial * rec["waves"] - n.launch * h["launch"]
                stats["arbitration_stall_cycles"] += max(0., delay)
                rec.update(end=now, cycles=duration, arbitration_stall=max(0., delay))
                for nxt in children[n.name]:
                    pending[nxt.name] -= 1
                    if pending[nxt.name] == 0:
                        queues[nxt.engine].append(nxt)
        if stats["reads"] != stats["misses"] + stats["hits"] + stats["merges"]:
            raise AssertionError("request conservation")
        stats["dram_bytes"] = 32 * (stats["misses"] + stats["stores"])
        stats["fabric_bytes"] = 32 * (stats["reads"] + stats["stores"])
        stats["tensor_utilization"] = service["tensor"] / (now * h["sms"])
        stats["issue_utilization"] = service["issue"] / (now * h["sms"])
        stats["dedicated_utilization"] = stats["private_compute_cycles"] / (now * h["sms"])
        index = min((r["start"] for r in timeline.values() if r["stage"] == "index"), default=inf)
        output = max((r["end"] for r in timeline.values() if r["stage"] == "attention"), default=None)
        return dict(cycles=now, stats=stats, timeline=timeline,
                    stages_us={k: val / h["mhz"] for k, val in stages.items()},
                    graph_us=now / h["mhz"], complete_us=(output or now) / h["mhz"], final_output_cycles=output,
                    index_to_output_us=((output or now) - index) / h["mhz"] if isfinite(index) else None,
                    first_qk_to_output_us=(output - first_qk) / h["mhz"]
                    if output is not None and isfinite(first_qk) else None)

    for _ in range(warm):
        replay()
    return replay()

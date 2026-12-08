"""Per-SM Andante service calendar and finite-wave DAG for the unified scheduler."""
from collections import deque
from functools import lru_cache
from heapq import heappop, heappush
from math import ceil
from struct import pack, unpack

from schema import Node, Traffic, Unsupported

# First sealed rank block per row, from the architecture's selector schedule.
FIRST = {
    4: (16, 144, 272, 400),
    5: (16, 320, 112, 416, 208),
    6: (16, 272, 96, 352, 176, 432),
    7: (16, 160, 304, 448, 80, 224, 368),
    8: (64, 512, 128, 448, 192, 384, 256, 320),
}


def _check(rows, slots, visible, credits, selector):
    if rows not in FIRST or slots not in (4, 5, 6) or (slots - 2) * rows < 16:
        raise Unsupported("illegal (rows, slots) for the installed SRAM and refill window")
    if (len(visible) > rows or any(not 0 <= v <= 131072 for v in visible)
            or any(b - a not in (0, 1) for a, b in zip(visible, visible[1:]))):
        raise Unsupported("expected consecutive causal prefixes within the 8192-group limit")
    if not 1 <= credits <= 204 or not 1591 <= selector <= 1856:
        raise Unsupported("invalid credit budget or unproven selector service")


@lru_cache(maxsize=None)
def _refills(rows, valid, staging, last, penultimate):
    """Map each frame offset to the next unreserved refill edge, or the frame end."""
    frame = 64 * rows
    reserved = set(range(22, 151, 16)) if staging else set()
    for active, origin in ((last, 0), (penultimate, -frame)):
        if active:
            reserved.update(origin + 144 + 64 * r for r in range(valid))
    edges = [frame] * (frame + 1)
    for i in reversed(range(frame)):
        edges[i] = i if i % 16 in (0, 6, 8) and i not in reserved else edges[i + 1]
    return tuple(edges)


@lru_cache(maxsize=256)
def _admit(rows, valid, slots, longest, credits, latency, cold, streaming):
    """Step between requests, handoffs, pops and frame boundaries. Origin is first issue."""
    frame = 64 * rows
    groups = (longest + 15) // 16
    prime = min(groups, slots)
    tail = 1 + (longest - 1) % 16
    tail_sectors = 2 * tail + (tail + 7) // 8
    remaining = [34] * (groups - 1) + [tail_sectors]
    pending, fifo, admissions = [], deque(), []
    issued = sent = peak_pending = peak_fifo = t = 0
    last = penultimate = False
    seen = {}
    repeat = None
    while len(admissions) < groups:
        staged = len(admissions)  # The preceding frame released its slot at B+150.
        # For fixed latencies, translate an identical live state in time and group
        # number. Leave the last (possibly masked) group outside the skipped span.
        if (isinstance(latency, int) and staged and issued < groups - 1
                and repeat is None):
            key = (last, penultimate, issued - staged, sent - 34 * staged,
                   tuple(remaining[staged:issued]), tuple(g - staged for g in fifo),
                   tuple(sorted((due - t, token - 34 * staged) for due, token in pending)))
            if key in seen:
                prior, previous_edge = seen[key]
                count = staged - prior
                copies = (groups - 1 - issued) // count if count else 0
                if copies:
                    repeat = (prior, staged, copies, t - previous_edge)
                    groups -= count * copies
                    remaining[groups - 1] = tail_sectors
            else:
                seen[key] = staged, t

        # Admission samples receipts before this edge's SRAM write. Group issue
        # below still sees the pre-admission slot count until the last staging read.
        stage = (issued >= prime and (staged or not any(remaining[:prime]))
                 and staged < issued and remaining[staged] == 0)
        if stage:
            admissions.append(t)
        if issued < groups and issued - staged < slots:
            issued += 1
        limit = 34 * issued - (34 - tail_sectors if issued == groups else 0)
        refill = _refills(rows, valid, bool(stage), last, penultimate)
        # P1 reuses selector grants to read out ranks. Reserve the next two
        # address-generator cycles for the resulting pair of score stores.
        stores = set() if streaming else {
            origin + 148 + 64 * r + k
            for active, origin in ((last, 0), (penultimate, -frame)) if active
            for r in range(valid) for k in (0, 1)}
        penultimate, last = last, bool(stage)
        edge, end = t, t + frame
        while edge < end:
            can_send = sent < limit and len(pending) < credits
            pop = t + refill[edge - t] if fifo else end
            reply = max(edge, pending[0][0]) if pending and len(fifo) < 8 else end
            if not can_send:
                edge = min(pop, reply)
                if edge >= end:
                    break
            elif edge - t in stores:
                can_send = False
            if edge == pop:
                remaining[fifo.popleft()] -= 1
            elif edge == reply:
                fifo.append(heappop(pending)[1] // 34)
                peak_fifo = max(peak_fifo, len(fifo))
            if can_send:  # A returned credit first becomes available next edge.
                if isinstance(latency, int):
                    delay = cold if sent < 34 * prime else latency
                else:
                    delay = latency[sent]
                heappush(pending, (edge + delay, sent))
                peak_pending = max(peak_pending, len(pending))
                sent += 1
            edge += 1
        t = end
    if fifo or pending or any(remaining[:groups]) or sent != limit:
        raise RuntimeError("Key scan did not conserve transactions")
    if repeat:
        a, b, copies, period = repeat
        skipped = [x + period * j for j in range(1, copies + 1) for x in admissions[a:b]]
        admissions = admissions[:b] + skipped + [x + period * copies for x in admissions[b:]]
    return tuple(admissions), peak_fifo, peak_pending


def scan(rows, slots, visible, credits, latency, selector=1664, *, cold=None, streaming=True):
    """One aligned, successful tile from first eligible Key boundary to export readiness.

    latency is an integer request-to-offer delay or a synthetic tuple per sector.
    cold applies to the primer only for a constant-latency stream.
    """
    _check(rows, slots, visible, credits, selector)
    longest = max(visible, default=0)
    sectors = 2 * longest + (longest + 7) // 8
    if isinstance(latency, int):
        cold = latency if cold is None else cold
        if min(cold, latency) < 1:
            raise ValueError("reply latency must be positive")
    elif len(latency) != sectors or any(d < 1 for d in latency):
        raise ValueError("provide one positive latency per requested sector")
    admissions, fifo, pending = ((), 0, 0)
    if longest:
        admissions, fifo, pending = _admit(rows, len(visible), slots, longest, credits,
                                          latency, cold, streaming)
    frame, groups = 64 * rows, len(admissions)
    first = admissions[0] + frame if groups else 0
    end = admissions[-1] + 2 * frame if groups else 0
    # All regular jobs fit by construction. Only the latest can extend drain.
    regular = finals = last_close = 0
    if streaming:
        for r, v in enumerate(visible):
            finals += int(v > 0)
            n = max(0, (v - FIRST[rows][r] + 511) // 512)
            regular += n
            if n:
                g = FIRST[rows][r] // 16 - 1 + 32 * (n - 1)
                last_close = max(last_close, admissions[g] + frame + 64 * r + 144)
    drain = end + 80 if groups else 0
    if regular:
        drain = max(drain, last_close + selector)
    return dict(admissions=admissions, peak_fifo=fifo, peak_pending=pending,
                requests=sectors, writes=sectors, groups=groups,
                misses=(admissions[-1] - admissions[0]) // frame + 1 - groups if groups else 0,
                first_misses=sum(y > x + frame for x, y in zip(admissions, admissions[1:])),
                grants=16 * groups * rows, results=16 * groups * rows,
                ranks=sum((v + 15) // 16 for v in visible), first_grant=first,
                last_result=end + 33 if groups else 0, regular=regular, finals=finals,
                cycles=drain + finals * selector)


@lru_cache(maxsize=128)
def _setup(n, credits, latency):
    """Aligned Q, scale and weight blocks. A scale reply occupies two write edges."""
    handoff, pop = [], []
    issue = 0
    for i in range(144 * n):
        issue = max(issue + 1, handoff[i - credits] + 1 if i >= credits else 1)
        handoff.append(max(issue + latency, handoff[-1] + 1 if i else 0,
                           pop[i - 8] + 1 if i >= 8 else 0))
        start = max(handoff[-1] + 1, pop[-1] + 1 if i else 0)
        pop.append(start + int(128 * n <= i < 136 * n))
    return pop[-1] if n else 0


@lru_cache(maxsize=256)
def _export(winners, credits, latency):
    """Two 128 B assembly lines. Each remains busy through its fourth sector issue."""
    sent = []
    port = 0
    for count in winners:
        for line in range(16):
            reads = int(32 * line < count) + int(32 * line + 16 < count)
            # The first line can be allocated on edge 1 after selector drain.
            free = sent[-5] + 1 if len(sent) >= 8 else 1
            port = max(port, free) + reads
            for _ in range(4):
                sent.append(max(port, sent[-1] + 1 if sent else 1,
                                sent[-credits] + latency + 1 if len(sent) >= credits else 1))
    return sent[-1] + latency if sent else 0


def waves(w, sms):
    """Yield (ordinal, first flattened row, valid rows) per active reader."""
    if sms < 1:
        raise Unsupported("a scan needs at least one SM")
    tile = w.tile
    if w.mode == "native" or sms == 1:
        # A native kernel can take a contiguous slice without an indirection.
        tiles = [(req * w.rows + r, min(tile, w.rows - r))
                 for req in range(w.batch) for r in range(0, w.rows, tile)]
        for i in range(0, len(tiles), sms):
            yield [(j, first, n) for j, (first, n) in enumerate(tiles[i:i + sms])]
    else:
        # Keep an absent partner's ordinal idle instead of renumbering followers.
        wave = []
        pairs = 0
        for start in range(0, w.rows, 2 * tile):
            for req in range(w.batch):
                for role in (0, 1):
                    row = start + tile * role
                    if row < w.rows:
                        wave.append((2 * pairs + role, req * w.rows + row, min(tile, w.rows - row)))
                pairs += 1
                if pairs == sms // 2:
                    yield wave
                    wave, pairs = [], 0
        if wave:
            yield wave


def _slice(wave, tag, stride, write=False):
    """Coalesce neighboring row ranges without conflating nonadjacent requests."""
    ranges = []
    for _, first, count in sorted(wave, key=lambda x: x[1]):
        if ranges and ranges[-1][1] == first:
            ranges[-1] = ranges[-1][0], first + count
        else:
            ranges.append((first, first + count))
    return [Traffic(tag, (b - a) * stride, (b - a) * stride, write, a * stride)
            for a, b in ranges]


def _reader_nodes(w, hw, wave, prefix, deps, submit):
    r, d = w.tile, w.slots
    frame = 64 * r
    credits = int(min(hw["dma_credits"], hw["mlp"]))
    warm, cold = ceil(hw["l2_latency"]), ceil(hw["dram_latency"])
    streaming = w.design != "P1"
    # P1 reserves the complete store window at 2 sectors every 64 cycles.
    # One extra pair covers a response coinciding with the next packet.
    held = 0 if streaming else 2 * (1 + ceil(cold / 64))
    if held >= credits or (not streaming and w.length % 32):
        raise Unsupported("P1 requires sector-aligned score rows and a live Key credit")
    _check(r, d, (), credits, hw["selector_cycles"])
    n = len(wave)
    valid = sum(count for _, _, count in wave)
    setup = max(_setup(count, credits, warm) for _, _, count in wave)
    traffic = tuple(x for tag, stride in (("q_index", 4096), ("qs", 256), ("weights", 256))
                    for x in _slice(wave, tag, stride))
    out = [Node(prefix + "setup", "index", deps, n, engine="dma", launch=False,
                floor=setup, traffic=traffic,
                stats={"setup_writes": 152 * valid, "scan_tiles": n})]
    counters = dict(groups=0, grants=0, results=0, ranks=0, regular=0, finals=0,
                    first_misses=0, misses=0, requests=0, writes=0)
    keys, scores = {}, []
    first_qk = None
    service = export = peak_fifo = peak_pending = winner_reads = visible_scores = peak_slots = 0
    for j, first, count in wave:
        req, offset = divmod(first, w.rows)
        visible = tuple((w.length - w.rows + offset + row + 1) // 4 for row in range(count))
        visible_scores += sum(visible)
        s = scan(r, d, visible, credits - held, warm, int(hw["selector_cycles"]),
                 cold=cold, streaming=streaming)
        for k in counters:
            counters[k] += s[k]
        peak_slots = max(peak_slots, min(d, s["groups"]))
        peak_fifo = max(peak_fifo, s["peak_fifo"])
        peak_pending = max(peak_pending, s["peak_pending"])
        if s["groups"]:
            align = 1 + (3 * j - setup - submit - 1) % frame
            start = align + s["first_grant"]
            first_qk = start if first_qk is None else min(start, first_qk)
            service = max(service, align + s["cycles"])
            size = s["requests"] * 32
            total, unique = keys.get(req, (0, 0))
            keys[req] = total + size, max(unique, size)
        if streaming:
            winners = tuple(min(512, v) for v in visible)
            winner_reads += sum((v + 15) // 16 for v in winners)
            export = max(export, _export(winners, credits, warm))
        else:
            for row, v in enumerate(visible, first):
                sent = 32 * ((v + 7) // 8)
                scores.append(Traffic("spill", sent, sent, True, row * w.length))
    # Every reader independently fetches its prefix, even when sectors merge.
    stride = ((w.length // 4 + 15) // 16 * 1088 + 127) // 128 * 128
    reads = [Traffic("packed_key", size, unique, False, req * stride, mergeable=True)
             for req, (size, unique) in sorted(keys.items())]
    stats = {"dma_" + k: v for k, v in counters.items()}
    stats.update(max_fifo=peak_fifo, max_pending=peak_pending, max_slots=peak_slots,
        visible_scores=visible_scores, dedicated_macs=counters["grants"] * 8192,
        private_compute_cycles=counters["groups"] * frame,
        private_stall_cycles=counters["misses"] * frame,
        private_stage_reads=9 * counters["groups"], winner_reads=winner_reads)
    out.append(Node(prefix + "scan", "index", (out[-1].name,), n, engine="dma", launch=False,
                    floor=service, depth=d, qk=first_qk is not None, prologue=first_qk or 0,
                    traffic=tuple(reads + scores), stats=stats))
    if streaming:
        out.append(Node(prefix + "export", "index", (out[-1].name,), n,
                        engine="dma", launch=False, floor=export,
                        traffic=tuple(_slice(wave, "ids", 2048, True))))
    # Under P1 the final rank is read on the next selector grant and exported
    # as two sectors. Include the last acknowledgement before releasing scores.
    out.append(Node(prefix + "publish", "index", (out[-1].name,), engine="control",
                    launch=False, floor=hw["publish_cycles"] + (0 if streaming else 5 + cold)))
    return out


def build(w, hw):
    """Prepare once and schedule P1 scoring, P2 serial selection, or P3 overlap."""
    import software

    if w.design not in ("P1", "P2", "P3") or w.mode not in ("persistent", "native", "remap"):
        raise Unsupported("expected a P1/P2/P3 design and persistent, native or remap mode")
    if w.design != "P1" and (w.candidates or w.fallback):
        raise Unsupported("streaming selection has no software candidate or fallback queue")
    if w.length > 524288 or w.tile not in FIRST:
        raise Unsupported("Indexer tile size or compressed prefix exceeds the profile")
    _check(w.tile, w.slots, (), int(hw["dma_credits"]), hw["selector_cycles"])
    graph = software.prepare(w, hw)
    schedule = list(waves(w, int(hw["sms"])))
    persistent = w.mode == "persistent"

    def consume(wave, i, deps):
        indices = tuple(row for _, first, n in wave for row in range(first, first + n))
        return software.consume(w, hw, indices[0], len(indices), deps, f"c{i}.", w.mode,
                                indices=indices if w.mode != "native" else None,
                                ctas=len(wave) if persistent else None)

    def sync(name, deps):
        graph.append(Node(name, "index", deps, launch=False, engine="control",
                          floor=hw["wave_cycles"] + 1, stats={"wave_releases": 1}))

    for i, wave in enumerate(schedule):
        prefix = f"w{i}."
        # Snapshot both peers in parallel. The status and descriptor become
        # reusable after acceptance. Only a persistent launch spans all waves.
        submit = ceil(hw["submit_cycles"] + hw["barrier"]) + 1
        graph.append(Node(prefix + "submit", "index", (graph[-1].name,),
                          engine="control", launch=not persistent or i == 0, floor=submit,
                          stats={"descriptors": len(wave)}))
        accepted = (graph[-1].name,)
        graph.extend(_reader_nodes(w, hw, wave, prefix, accepted, submit))
        done = (graph[-1].name,)
        if w.design == "P3" and i:
            graph.extend(consume(schedule[i - 1], i - 1, accepted))
            done += (graph[-1].name,)
        sync(prefix + "release", done)
    if w.design == "P3":
        graph.extend(consume(schedule[-1], len(schedule) - 1, (graph[-1].name,)))
        sync("drain", (graph[-1].name,))
    else:
        if w.design == "P1":
            graph.extend(software.select_spill(w, hw, (graph[-1].name,)))
            if persistent:
                graph.append(Node("consumer_launch", "count_and_map", (graph[-1].name,),
                                  engine="control", launch=True))
        if persistent:
            for i, wave in enumerate(schedule):
                graph.extend(consume(wave, i, (graph[-1].name,)))
                sync(f"c{i}.release", (graph[-1].name,))
        else:
            graph.extend(software.consume(w, hw, 0, w.total, (graph[-1].name,), "c.", w.mode))
    return graph


def _rank(score):
    try:
        bits, = unpack("<I", pack("<f", score))
    except OverflowError as exc:
        raise ValueError("nonfinite binary32 score") from exc
    if bits & 0x7f800000 == 0x7f800000:
        raise ValueError("nonfinite binary32 score")
    if bits == 0x80000000:
        bits = 0
    return bits ^ (0xffffffff if bits >> 31 else 0x80000000)


def _merge(pool):
    if len(pool) <= 512:
        return pool
    branch = pool
    k = 512
    for shift in (24, 16, 8, 0):
        bins = [0] * 256
        for rank, _ in branch:
            bins[(rank >> shift) & 255] += 1
        for digit in reversed(range(256)):
            if k <= bins[digit]:
                break
            k -= bins[digit]
        branch = [p for p in branch if (p[0] >> shift) & 255 == digit]
    cutoff = branch[0][0]
    excess = len(branch) - k
    out = []
    for rank, index in pool:
        if rank == cutoff and excess:
            excess -= 1
        elif rank >= cutoff:
            out.append((rank, index))
    return out


def select(scores, rows=8, row=0):
    """Consume one visible prefix, returning 512 ascending, -1 padded logical IDs."""
    if rows not in FIRST or not 0 <= row < rows:
        raise Unsupported("unknown selector row schedule")
    limit = FIRST[rows][row]
    winners, block = [], []
    for index, score in enumerate(scores):
        if index >= 131072:
            raise Unsupported("more than 8192 groups")
        block.append((_rank(score), index))
        if len(block) == limit:
            winners, block, limit = _merge(winners + block), [], 512
    winners = _merge(winners + block)
    return [index for _, index in winners] + [-1] * (512 - len(winners))

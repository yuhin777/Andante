"""Control dependencies inside the pinned H64 software selector.

These are source-level ordinary-path service estimates. The outer engine
takes the maximum with total instruction, sector and shared-link demands.
"""
from collections import defaultdict
from functools import lru_cache
from heapq import heapify, heapreplace
from math import ceil


def exact_prefix(h):
    """One elected math group reads 2048 descending bins after the last ticket."""
    owners, per_thread = 256, 8
    # Each instruction touches one sector per lane. All eight instructions
    # read different words of the same sector in each lane.
    unique = owners * per_thread * 4 // 32
    references = owners * per_thread
    # Use only the elected SM's credits, even when the other splits are idle.
    # Keep the two merge scenarios distinct from actual transaction counts.
    optimistic = h["l2_latency"] * max(1, unique/h["mlp"])
    unmerged = h["l2_latency"] * max(1, references/h["mlp"])
    return unique, references, optimistic, unmerged


def rank(h):
    """256 bins, eight consecutive hist words per lane, then a warp prefix."""
    # Stride eight maps 32 lanes to four banks at a time, eight rounds.
    lanes = h["warp_size"]
    rounds = (256 // lanes) * 8
    reads = rounds * lanes*h["bank_word"] / h["shared_bw"]
    return (max(reads, 8*h["imad_latency"]) + h["prefix_latency"]
            + 7*h["imad_latency"])  # owner's seven unrolled comparisons


def radix(h, entries, threads, *, finalize=False, visible=0):
    """Critical path for one ordinary CTA row, including its input read."""
    if not entries:
        return 0
    stripes = ceil(entries/threads)
    # Initial 16-byte load, the four digit-dependent scans, then publication.
    sectors = ceil(entries/8)*(2 if finalize else 1)
    rounds = max(ceil(entries/(4*threads)), sectors/h["mlp"])
    setup = rounds*h["l2_latency"] + (2 if finalize else 3)*h["barrier"]
    if not finalize:
        # Each lane publishes one local valid count to the same shared word.
        setup += threads*8/h["shared_bw"]
    # Each pass rereads all keys. The first digit updates the histogram
    # for every key, while at least the selected key survives later masks.
    fixed = 3*h["barrier"] + rank(h)
    cycles = setup + sum(fixed + max(stripes*3*h["imad_latency"],
                    (4*entries + 8*updates)/h["shared_bw"])
                    for updates in (entries, 1, 1, 1))
    if finalize:
        # Candidate compaction, per-warp and warp-zero scans, bitmap write.
        words = ceil(visible/32)
        if words <= 8192:
            cycles += (5*h["barrier"] + 2*h["prefix_latency"]
                       + 2*ceil(words/threads)*h["imad_latency"])
        else:
            # 512 entries, triangular network of nine bitonic stages.
            cycles += 45*(h["barrier"] + h["imad_latency"])
    return cycles


def tau_paths(h, slots, grid, fused):
    """One prefix owner and one row task for every sampled descriptor."""
    threads = 384 if fused else 1024
    chunks = ceil(len(slots)/(2*threads))
    # Every chunk performs local and cross-warp scans with four CTA barriers.
    prefix = chunks*(4*h["barrier"] + 2*h["prefix_latency"])
    costs = [0.] * grid
    for row, entries in enumerate(slots):
        costs[row % grid] += radix(h, entries, threads)
    # The last fused block finishes its own rows before writing the prefix.
    # In the standalone grid the final CTA owns only the prefix.
    costs[-1] += prefix + fused*h["barrier"]
    return tuple(costs), chunks


@lru_cache(maxsize=65536)
def sectors(n):
    """Requests before merging, then distinct 32 B sectors per scratch pass."""
    if n <= 512:
        return 0, 0, 0, 0
    # Lanes own disjoint, 32-float-aligned ranges. For n >= 4096 the
    # sample step is at least eight words. Every sample hits its own sector.
    sample = 512 if n >= 4096 else 0
    chunks, tail = divmod(n, 32)
    # A full chunk issues eight 16 B loads. The single partial lane takes
    # a vector cleanup in sel_sweep and scalar loads in the bitmap pass.
    first = 8*chunks + tail//4 + tail%4
    second = 8*chunks + tail
    return sample, first, second, (n+7)//8


def row(h, n):
    """One selector warp. Count the two score sweeps and bitmap publication."""
    if n <= 512:
        return ceil(n/32)  # contiguous IDs, one warp store per iteration
    steps = ceil(n/1024)
    trip = h["l2_latency"]
    sampled, _, _, unique = sectors(n)
    # These are optimistic lower envelopes for a fully L2-resident pass.
    # Complementary half sectors may hit the same L1 line. Only unique
    # sectors require a new credit in this scenario.
    sample = (max(trip, sampled*trip/h["mlp"]) + 2*rank(h)) if sampled else 0
    # Each step fetches eight vectors per lane. Histogram and bitmap passes
    # classify 32 values using a bin or score order. The second pass also
    # accumulates the above-bin and cut-bin masks. One partition per warp.
    first = 8 + 32*(5+1)
    second = 8 + 32*(5+2+2)
    sweep = 2*max(steps*trip, unique*trip/h["mlp"]) + steps*(first + second)
    # The list is produced and then consumed by the same warp before reading
    # back the bitmap. Direct rank assumes an ordinary small cut list.
    direct = trip + 2*h["imad_latency"]
    if n >= 8192:
        # Local chunks are read twice. The first scan gets lane offsets.
        publish = trip + h["prefix_latency"] + steps*trip
    else:
        publish = steps*(trip + h["prefix_latency"])
    return sample + sweep + rank(h) + direct + publish


def ring(production, service, slots):
    """Replay in-order row claims. A slot is free after both rows retire."""
    if len(production) != len(service) or slots < 1:
        raise ValueError("inconsistent resident sequence")
    available = [0.] * 3
    free = [0.] * slots
    ready = blocked = 0.
    for i, (cost, rows) in enumerate(zip(production, service)):
        slot = i % slots
        blocked += max(0., free[slot]-ready)
        ready = max(free[slot], ready) + cost
        # The eight math warps join after the last score block. Claims
        # already issued by the original three warps cannot be reassigned.
        if i+1 == len(production):
            available += [ready]*8
            heapify(available)
        end = ready
        for latency in rows:
            done = max(ready, available[0]) + latency
            heapreplace(available, done)
            end = max(end, done)
        free[slot] = end
    return max(free), blocked


def resident(hw, pairs, total, grid, slots, spill=False):
    """Score and claim rows in reverse producer order for each physical CTA."""
    batches = defaultdict(list)
    for pair in reversed(pairs):
        batches[(total//2-1-pair.row//2) % grid].append(pair)
    longest = blocked = 0.
    # The score block emits 256 warp MMAs per 128-key tile. Two weight
    # loads per head pair per warp, then a four-lane butterfly and stores.
    epilogue = 8*2*(8*(2*5+2) + 4*2 + 2)
    tile = 256/hw["fp4_rate"] + epilogue/hw["issue_rate"]
    for group in batches.values():
        production, service = [], []
        for p in group:
            cost = (ceil((p.lo+p.hi)/32)/hw["issue_rate"] if spill else p.tiles*tile)
            # Per-warp ranges are reduced by lane zero across eight warps.
            cost += (2*hw["barrier"] + 8*hw["imad_latency"] + hw["mbarrier"])
            production.append(cost)
            service.append((row(hw,p.lo), row(hw,p.hi)))
        length, stalls = ring(production, service, slots)
        longest = max(longest, length)
        blocked += stalls
    return longest, blocked

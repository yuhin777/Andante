"""Generate pre-edge expectations without observing the DUT.

The OpenBPU4 schedule supplies all edge numbers. The unchanged V10 model
supplies arithmetic and ranks and independently checks the selected IDs.
"""

from collections import deque
from random import Random
from struct import pack, unpack

from sm120.model.frontend.heap import Config
from sm120.model.frontend.mxfp4 import score
from sm120.model.frontend.prefill import _rank
from sm120.model.heap import replay
from sm120.model.prefill import Board

Q, K, OUT = 0x100000080, 0x101000040, 0x108000080
ZERO = bytes(64) + bytes([127] * 4)


def block(records, weights=None):
    """Transpose two half planes and keep one metadata word per head."""
    data = b"".join(x[i:i+32] for i in (0, 32) for x in records)
    data += b"".join(x[64:] for x in records)
    if weights is not None:
        data += pack("<16f", *weights)
    return [data[i:i+64] for i in range(0, len(data), 64)]


class Dma:
    def __init__(self, rng, latency):
        self.rng = rng
        self.latency = latency
        self.next = 1
        self.commit = 0
        self.held = None
        self.free = [1] * 4
        self.responses = set()

    def line(self, addr, data, *, unpack_cycles=0, due=None):
        # Q reuses tag zero as soon as its reply is accepted. K reserves
        # the lowest free tag at offer and holds it through any stalls.
        if unpack_cycles:
            offer, tag = self.next, 0
        else:
            offer = max(self.next, min(self.free))
            tag = next(i for i, edge in enumerate(self.free) if edge <= offer)
        grant = offer + (self.rng.randrange(4) if self.latency is None else 0)
        raw = due or grant + (self.latency or self.rng.randint(1, 23))
        assert raw > grant
        if unpack_cycles:
            response = max(raw, self.commit)
            if raw < response and self.held is None:
                self.held = raw
            self.commit = response + unpack_cycles
            self.next = response + 1
        else:
            while raw in self.responses:
                raw += 1
            self.responses.add(raw)
            response = raw
            self.free[tag] = response + 1
            self.next = grant + 1
        print("read", offer, grant, raw, response, tag, unpack_cycles, addr, *unpack("<16I", data))
        return response


class Selector:
    """Predict the shared iterative heap in FIFO order, including its last write."""

    def __init__(self, k, bounds):
        self.k = k
        self.bounds = bounds
        self.clear_end = k // 2 if max(bounds) > k else 0
        self.next_pop = self.clear_end + 1
        self.pending = deque()
        self.accepted = 0
        # Keep the physical shape even while filling. Empty children tie left.
        self.heaps = [[(0, 0)] * k if n > k else None for n in bounds]

    def offer(self, edge, row, token, rank):
        winners = self.heaps[row]
        if winners is None:
            return 0, False
        # A pop still holds its FIFO slot on that edge. Loading a queued
        # successor during a pop makes it available on the next edge.
        while self.pending and self.pending[0] < edge:
            self.pending.popleft()
        assert edge > self.clear_end and len(self.pending) < 2
        pop = max(edge + 2, self.next_pop)
        self.pending.append(pop)
        item = rank, token
        if item <= winners[0]:
            self.next_pop = pop + 1
            return pop, False
        self.accepted += 1
        hole = 0
        while hole < self.k // 2:
            child = 2 * hole
            if hole == 0 or winners[child + 1] < winners[child]:
                child += 1
            if item <= winners[child]:
                break
            winners[hole] = winners[child]
            hole = child
        winners[hole] = item
        # Each promotion takes two edges. Internal holes need a final
        # read/compare pair, whereas a leaf needs just its write.
        self.next_pop = pop + 2 * hole.bit_length() + (3 if hole < self.k // 2 else 2)
        return pop, True

    def close(self, finish):
        # next_pop - 1 is the clear end, last write or last rejected pop.
        order = max(finish, self.next_pop - 1) + 2
        ids = tuple(tuple(range(n)) + (-1,) * (self.k - n) if heap is None else
                    tuple(sorted(i for rank, i in heap if rank))
                    for n, heap in zip(self.bounds, self.heaps))
        assert all(len(row) == self.k for row in ids)
        return order, ids


def tile(heads, k, bounds, mode="random", gap=None, *, latency=None):
    """Use fixed positive read latency and immediate grants for a clean link."""
    groups = (max(bounds) + 15) // 16
    rng = Random(17 * heads + k + sum(bounds))
    if mode == "clean" and latency is None:
        latency = 1

    def vector():
        return rng.randbytes(64) + bytes(rng.randrange(118, 137) for _ in range(4))

    q = [[vector() for _ in range(heads)] for _ in bounds]
    weights = [[rng.uniform(-1, 1) for _ in row] for row in q]
    keys = [vector() if i < max(bounds) else bytes([255]) * 68 for i in range(groups * 16)]
    if mode == "ties":
        weights = [[-0.0] * heads for _ in bounds]
    if mode in ("reject", "root"):
        unit = b"\x02" + ZERO[1:]
        q = [[unit] + [ZERO] * (heads - 1) for _ in bounds]
        weights = [[1.0] + [0.0] * (heads - 1) for _ in bounds]
        if mode == "reject":
            # Each even ID after fill loses, then the odd ID wins its tie.
            keys = [unit if i < k or i % 2 else ZERO for i in range(len(keys))]
        else:
            # Keep one zero score below all positive children. Every new
            # zero wins on ID and must settle at the root, even at finish.
            keys = [unit if 0 < i < k else ZERO for i in range(len(keys))]
    if mode in ("carry", "high", "fault"):
        # Negative finite overflow on K64 low, then +2**128 in K64 high.
        # A separate positive high overflow must saturate before weighting.
        carry = mode == "carry"
        scales = bytes([254, 127, 191 if carry else 254, 127])
        q[0] = [ZERO] * heads
        q[0][0] = bytes([10 if carry else 0]) + bytes(31) + b"\x02" + bytes(31) + scales
        weights[0][0] = 2.0 if mode == "fault" else 1.0
        keys[0] = b"\x02" + bytes(31) + b"\x02" + bytes(31) + scales
    if mode in ("tail", "masked"):
        # The penultimate head's even key occupies the last issue slot.
        # Swapping the bad key to the masked odd slot must hide the fault.
        q = [[ZERO] * heads for _ in bounds]
        keys[:17] = [ZERO] * 17
        bad = 14 if mode == "tail" else 15
        q[1][-2] = keys[bad] = bytes(32) + b"\x02" + bytes(31) + bytes([127, 127, 254, 127])
        weights[1][-2] = 2.0
        if mode == "masked":
            assert bounds[1] == 15
            try:
                score(q[1], weights[1], keys[bad])
            except ValueError:
                pass
            else:
                raise AssertionError("The masked witness must overflow when live")
    if mode == "bad":
        keys[16] = bytes([255]) * 68

    schedule(Config(heads, k), bounds, q, weights, keys, rng, mode, gap, latency=latency)


def phases(group, bounds):
    """A phase always owns two parity slots, including a masked odd tail."""
    return [(r, i) for i in range(16*group, 16*group+16, 2)
            for r, bound in enumerate(bounds) if i < bound]


def restart(slot, ready):
    if ready <= slot:
        return slot
    if ready >= slot + 56:
        return ready
    # After missing the scale slot, wait for pair setup and preserve the
    # weight shift parity until the previous reduction has finished.
    delta = max(10, ready - slot)
    return slot + delta + delta % 2


def first_word(order, k, bound):
    if bound <= k:
        return order + 1
    digits = 2 if bound <= 1024 else 3 if bound <= 32768 else 4
    return order + (2 * digits + 1) * k + 32 * digits + 3


def schedule(config, bounds, q, weights, keys, rng, mode="random", gap=None, reference=None,
             *, latency=None):
    """Emit one legal tile, optionally comparing the scorer with saved ranks."""
    heads, k = config.heads, config.k
    physical = max(32, heads)
    groups = (max(bounds) + 15) // 16
    print("tile", physical, k, len(bounds), bounds[0], bounds[-1] if len(bounds) == 2 else 0,
          Q, K, OUT)
    assert latency is None or latency > 0
    dma = Dma(rng, latency)
    heap = Selector(k, bounds)
    for r, n in enumerate(bounds):
        if not n:
            continue
        padded = q[r] + [ZERO] * (physical - heads)
        factors = weights[r] + [0.0] * (physical - heads)
        addr = Q + 72 * physical * r
        for i in range(0, physical, 16):
            for j, data in enumerate(block(padded[i:i+16], factors[i:i+16])):
                dma.line(addr, data, unpack_cycles=4 if j < 16 else 16)
                addr += 64
    if mode == "cancel_q":
        assert dma.held is not None
        # Allow L2 to hold the early line for a clock before flushing it.
        print("abort", dma.held + 1)
        return
    # K can load while the iterative heap still clears.
    dma.next = dma.commit + 1
    starts = []
    slots = []
    releases = []
    for g in range(groups):
        if g >= 2:
            dma.next = max(dma.next, releases[g-2] + 1)
        ready = 0
        for j, data in enumerate(block(keys[16*g:16*g+16])):
            due = None
            if gap is not None and g == 1 and j == 0:
                due = slots[0] - 1 + gap
            reply = dma.line(K + (17*g+j)*64, data, due=due)
            ready = max(ready, reply + 1)
        start = restart(slots[-1], ready) if g else max(ready, heap.clear_end + 1)
        active = phases(g, bounds)
        last = next(i for i, (_, token) in enumerate(active) if token == active[-1][1])
        starts.append(start)
        slots.append(start + len(active) * 2 * physical)
        releases.append(start + last * 2 * physical + 7)
        print("group", start)
    ranks = {}
    cancel = starts[1] + 12 if mode == "cancel" else None
    for g, start in enumerate(starts):
        for phase, (row, even) in enumerate(phases(g, bounds)):
            for odd in range(2):
                token = even + odd
                if token >= bounds[row]:
                    continue
                edge = start + (phase + 1) * 2 * physical + 54 + odd
                if cancel is not None and edge > cancel:
                    print("abort", cancel)
                    return
                try:
                    rank = _rank(score(q[row], weights[row], keys[token]))
                except ValueError:
                    if mode == "bad" and (row, token) == (0, 16):
                        print("fault", starts[1] + 3, row, token, 1)
                    elif mode == "tail" and (row, token) == (1, 14):
                        assert heads == physical
                        print("fault", slots[0] + 1 + 28, row, token, heads-2)
                    elif mode == "fault" and (row, token) == (0, 0):
                        print("fault", starts[0] + 2 + 8 + 28, row, token, 0)
                    else:
                        raise
                    return
                if token == 0 and mode in ("carry", "high"):
                    assert rank == (0xf3800000 if mode == "carry" else 0xff7fffff)
                if reference is not None and rank != reference[row, token]:
                    raise ValueError(f"Rank mismatch at row {row}, token {token}")
                ranks[row, token] = rank
                pop, accepted = heap.offer(edge, row, token, rank)
                if mode == "ties" and bounds[row] > k:
                    # Every new ID beats all existing entries, even
                    # during fill. No early exit can shorten this case.
                    service = 24 if k == 2048 else 20
                    assert accepted and heap.next_pop == pop + service
                if mode == "cancel_pop" and pop and cancel is None:
                    cancel = pop
                if mode == "reject" and token >= k:
                    assert accepted == bool(odd) and pop == edge + 2
                if mode == "root" and token >= k:
                    assert accepted and pop == edge + 2 + 2 * odd and heap.next_pop == pop + 3
                print("rank", edge, row, token, rank, pop, int(accepted))
    assert mode not in ("bad", "tail", "fault", "cancel", "cancel_pop")
    finish = slots[-1] + 55 if groups else 0
    order, ids = heap.close(finish)
    if mode == "root":
        assert order == finish + 8
    # Replaying the same scores at the eight-row cadence must preserve
    # the selected IDs even though absolute times differ.
    board = Board(1, 1, 1, 1, 136, 1, 8, 1, 1)
    reference_run = replay(config, bounds, board, lambda r, i: ranks[r, i], ranks=True)
    direct = sum(n for n in bounds if n <= k)
    assert reference_run.candidates == len(ranks) == sum(bounds)
    assert reference_run.ids == ids and reference_run.accepted == heap.accepted + direct

    grant = 0
    for row, words in enumerate(ids):
        print("order", order)
        send = first_word(order, k, bounds[row])
        for j, token in enumerate(words):
            # A full line may accept another word on its own grant edge.
            taken = max(send, grant)
            print("word", send, taken, token & 0xffffffff, int(row+1 == len(bounds) and j+1 == k))
            if mode == "cancel_write" and j == 32:
                assert send < taken
                print("abort", send)
                return
            if j % 16 == 15:
                line = (row*k+j)//16
                grant = taken + 1 + ((line * 7 + 5) % 11 if latency is None else 0)
                print("write", taken+1, grant, OUT + 64*line, *[v & 0xffffffff for v in words[j-15:j+1]])
                if line >= 2:
                    print("retire", grant)
            send = taken + 1
        order = taken + 2
    # Retain B0 past the final line and retire younger B on store grants.
    print("retire", grant + 7)
    print("abort" if mode == "cancel_b" else "end", grant + 19)


if __name__ == "__main__":
    tile(32, 512, (0,))
    tile(64, 2048, (0, 0))
    tile(32, 512, (1,), "cancel_q", latency=1)
    tile(32, 2048, (2049,), "cancel_pop", latency=1)
    tile(32, 512, (33, 17), "cancel")
    tile(32, 512, (1,), "cancel_write")
    tile(32, 512, (0, 1), "cancel_b")
    tile(8, 2048, (17,), "bad")
    # The new scale fault and the older final rank both appear at S+55.
    tile(8, 2048, (17,), "bad", gap=52)
    tile(8, 512, (513,), "bad")
    tile(32, 512, (17, 15), "tail")
    tile(64, 512, (13, 17), "tail", gap=11)
    tile(64, 512, (17, 15), "masked")
    tile(32, 512, (1,), "fault")
    tile(16, 512, (1,), "carry")
    tile(64, 512, (1,), "high")
    for gap in (-1, 0, 1, 9, 10, 11, 53, 54, 55, 56, 57):
        tile(32, 512, (0, 41), gap=gap)
    tile(64, 512, (5, 37), "clean", gap=11)
    tile(8, 512, (512, 0), "clean")
    tile(8, 512, (1024, 1025), "ties")
    tile(8, 512, (3, 1025), "ties", latency=1)
    tile(64, 512, (589, 521))
    tile(8, 512, (528, 528), "reject")
    tile(8, 512, (528, 528), "root")
    tile(8, 2048, (2064, 2064), "ties")
    # Same row every 64 clocks, then another K full-depth winners.
    tile(8, 2048, (4096,), "ties", latency=1)
    tile(16, 512, (517, 496), "ties")
    tile(8, 2048, (2051, 35))
    tile(8, 2048, (2048,), "clean")
    tile(32, 512, (19,))
    print("coverage")
    print("done")

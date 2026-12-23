"""Generate pre-edge expectations without observing the DUT.

Run from the repository root. Only DMA, issue and line assembly depend on
the OpenBPU4 service contract. V10 owns arithmetic, rank, dispatch and sort.
"""

from random import Random
from struct import pack, unpack

from sm120.model.frontend.heap import Config, SharedHeap, publish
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
    def __init__(self, rng):
        self.rng = rng
        self.next = 1
        self.free = [1] * 4
        self.responses = set()

    def line(self, addr, data, *, unpack_cycles=0, due=None):
        # Choose the lowest free tag at offer. Keep it through any stalls.
        offer = max(self.next, min(self.free))
        tag = next(i for i, edge in enumerate(self.free) if edge <= offer)
        grant = offer + self.rng.randrange(4)
        response = due or grant + self.rng.randint(1, 23)
        while response in self.responses:
            response += 1
        assert response > grant
        self.responses.add(response)
        self.free[tag] = response + 1
        self.next = response + unpack_cycles + 1 if unpack_cycles else grant + 1
        print("read", offer, grant, response, tag, addr, *unpack("<16I", data))
        return response


def tile(heads, k, bounds, mode="random", gap=None):
    groups = (max(bounds) + 15) // 16
    rng = Random(17 * heads + k + sum(bounds))

    def vector():
        return rng.randbytes(64) + bytes(rng.randrange(118, 137) for _ in range(4))

    q = [[vector() for _ in range(heads)] for _ in bounds]
    weights = [[rng.uniform(-1, 1) for _ in row] for row in q]
    keys = [vector() if i < max(bounds) else bytes([255]) * 68 for i in range(groups * 16)]
    if mode == "ties":
        weights = [[-0.0] * heads for _ in bounds]
    if mode in ("carry", "high", "fault"):
        # Negative finite overflow on K64 low, then +2**128 in K64 high.
        # A separate positive high overflow must saturate before weighting.
        carry = mode == "carry"
        scales = bytes([254, 127, 191 if carry else 254, 127])
        q[0] = [ZERO] * heads
        q[0][0] = bytes([10 if carry else 0]) + bytes(31) + b"\x02" + bytes(31) + scales
        weights[0][0] = 2.0 if mode == "fault" else 1.0
        keys[0] = b"\x02" + bytes(31) + b"\x02" + bytes(31) + scales
    if mode == "tail":
        # The final old-group issue reaches the FMA after the new start.
        q = [[ZERO] * heads for _ in bounds]
        keys[:17] = [ZERO] * 17
        q[1][30] = keys[14] = bytes(32) + b"\x02" + bytes(31) + bytes([127, 127, 254, 127])
        weights[1][30] = 2.0
    if mode == "bad":
        keys[16] = bytes([255]) * 68

    schedule(Config(heads, k), bounds, q, weights, keys, rng, mode, gap)


def schedule(config, bounds, q, weights, keys, rng, mode="random", gap=None, reference=None):
    """Emit one legal tile, optionally comparing the scorer with saved ranks."""
    heads, k = config.heads, config.k
    physical = max(32, heads)
    groups = (max(bounds) + 15) // 16
    print("tile", physical, k, len(bounds), bounds[0], bounds[-1] if len(bounds) == 2 else 0,
          Q, K, OUT)
    dma = Dma(rng)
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
    dma.next = max(dma.next, k // 2 + 1)
    starts = []
    period = 32 * physical
    for g in range(groups):
        if g >= 2:
            dma.next = max(dma.next, starts[g-2] + 28 * physical + 8)
        ready = 0
        for j, data in enumerate(block(keys[16*g:16*g+16])):
            due = None
            if gap is not None and g == 1 and j == 0:
                due = starts[0] + period - 1 + gap
            reply = dma.line(K + (17*g+j)*64, data, due=due)
            ready = max(ready, reply + 1)
        if g:
            slot = starts[-1] + period
            ready = slot if ready <= slot else max(ready, slot + 56)
        starts.append(ready)
        print("group", ready)
    # Translate to the V10 clock whose zero is the first clear edge.
    # The two-row clear takes K/2 clocks instead of 2K. Preserve phase.
    offset = config.clear - k // 2 - 1
    heap = SharedHeap(config)
    ranks = {}
    for g, start in enumerate(starts):
        for phase in range(16):
            row = phase % 2
            if row >= len(bounds):
                continue
            for odd in range(2):
                token = 16*g + 2*(phase//2) + odd
                if token >= bounds[row]:
                    continue
                edge = start + (phase + 1) * 2 * physical + 54 + odd
                if mode == "cancel" and edge >= starts[1] + 12:
                    print("abort", starts[1] + 12)
                    return
                try:
                    rank = _rank(score(q[row], weights[row], keys[token]))
                except ValueError:
                    if mode == "bad" and (row, token) == (0, 16):
                        print("fault", starts[1] + 3, row, token, 1)
                    elif mode == "tail" and (row, token) == (1, 14):
                        print("fault", starts[0] + period + 1 + 28, row, token, 30)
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
                dispatch = heap.push(edge + offset, row, token, rank)
                print("rank", edge, row, token, rank, dispatch.pop - offset, int(dispatch.accepted))
    assert mode not in ("bad", "tail", "fault", "cancel")
    finish = starts[-1] + period + 55 if groups else 0
    order, ids = heap.close(finish + offset, len(bounds))
    # Replaying the same scores at the eight-row cadence must preserve
    # the selected IDs even though absolute times differ.
    board = Board(1, 1, 1, 1, 136, 1, 8, 1, 1)
    assert replay(config, bounds, board, lambda r, i: ranks[r, i], ranks=True).ids == ids

    def hold(line):
        return (line * 7 + 5) % 11

    def wait(row, pos):
        if pos and pos % 16 == 0:
            return max(0, hold((row*k+pos)//16 - 1) - 1)
        return 0

    windows = publish(config, bounds, order, 1, wait).windows
    for row, (first, end) in enumerate(windows):
        print("order", order - offset)
        send = first - offset + 1
        for j, token in enumerate(ids[row]):
            taken = send + wait(row, j)
            print("word", send, taken, token & 0xffffffff, int(row+1 == len(bounds) and j+1 == k))
            if j % 16 == 15:
                line = (row*k+j)//16
                grant = taken + 1 + hold(line)
                print("write", taken+1, grant, OUT + 64*line, *[v & 0xffffffff for v in ids[row][j-15:j+1]])
                if line >= 2:
                    print("retire", grant)
            send = taken + 2
        assert send == end - offset + 1
        order = end + 1
    # Retain B0 past the final line and retire younger B on store grants.
    print("retire", grant + 7)
    print("end", grant + 19)


if __name__ == "__main__":
    tile(32, 512, (0,))
    tile(64, 2048, (0, 0))
    tile(32, 512, (33, 17), "cancel")
    tile(8, 2048, (17,), "bad")
    tile(32, 512, (17, 15), "tail")
    tile(32, 512, (1,), "fault")
    tile(16, 512, (1,), "carry")
    tile(64, 512, (1,), "high")
    for gap in (-1, 0, 1, 56, 57):
        tile(32, 512, (0, 41), gap=gap)
    tile(64, 512, (589, 521))
    tile(16, 512, (517, 496), "ties")
    tile(8, 2048, (2051, 35))
    tile(32, 512, (19,))
    print("done")

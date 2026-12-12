#!/usr/bin/env python3
"""Run python3 check_selector.py to check exact selection and the SM120 service bounds.

Inputs are finite binary32 score bits. Timing is conditional on the documented
port and pipeline schedule. This is a functional and arithmetic check only.
"""

import random
import struct


RUN = 768
LANES = 32
MASK_BASE = 376
POISON = 0xa5a5a5a5
PROFILES = (
    ("GLM", 32, 512),
    ("ERNIE", 64, 2048),
    ("Kimi", 32, 2048),
    ("Mistral", 32, 2048),
    ("DeepSeek", 64, 512),
)


def rank(bits):
    if bits == 0x80000000:
        bits = 0
    return bits ^ (0xffffffff if bits >> 31 else 0x80000000)


def new_masks():
    return {(p, line): (POISON,) * 4
            for p in range(8) for line in range(MASK_BASE, MASK_BASE + 8)}


def mask_address(p, j):
    return (p + 2 + 2 * (j // 32)) % 8, MASK_BASE + (j // 4) % 8


def check_mask_ports(lines):
    # Check every possible overlap, including a delayed write from a prior group.
    reads = set()
    for p in range(1, 8):
        addresses = [mask_address(p, j) for j in range(lines)] if p < 7 else []
        assert all(addr == addresses[j - j % 4] for j, addr in enumerate(addresses))
        groups = set(addresses)
        assert groups <= new_masks().keys() and len(groups) == (len(addresses) + 3) // 4
        writes = {plane for plane, _ in groups}
        assert reads.isdisjoint(writes)
        assert {p - 1, p}.isdisjoint(reads | writes)
        reads = writes


def merge(pairs, k, masks):
    """Old winners then incoming pairs, in ascending logical ID order."""
    ranks = [key for key, _ in pairs]
    # Poison unused lanes so counting one can displace an eligible rank.
    ranks.extend([0xffffffff] * (-len(ranks) % LANES))
    planes = [[(key >> shift) & 15 for key in ranks] for shift in range(28, -1, -4)]
    lines = len(ranks) // LANES
    reads = mask_bytes = 0

    def read_plane(p, line):
        nonlocal reads
        reads += 1
        return planes[p][line * LANES:(line + 1) * LANES]

    need, prefix = k, 0
    packed = [POISON] * 4
    for p in range(8):
        bins = [0] * 16
        for line in range(lines):
            digits = read_plane(p, line)
            valid = min(LANES, len(pairs) - line * LANES)
            slot = line % 4
            if slot == 0 and p >= 2:
                unpacked = masks[mask_address(p - 1, line)]
                mask_bytes += 16
            # Pass 1 initializes the mask. Later passes extend it by one digit.
            live = (1 << valid) - 1 if p < 2 else unpacked[slot]
            if p:
                previous = read_plane(p - 1, line)
                match = sum((digit == (prefix & 15)) << i
                            for i, digit in enumerate(previous))
                live &= match
            if 1 <= p <= 6:
                packed[slot] = live
                if slot == 3 or line + 1 == lines:
                    masks[mask_address(p, line)] = tuple(packed)
                    mask_bytes += 16
            for i, digit in enumerate(digits):
                bins[digit] += (live >> i) & 1
        assert max(bins) < 1 << 12 and sum(bins) >= need
        for digit in range(15, -1, -1):
            if bins[digit] >= need:
                prefix = (prefix << 4) | digit
                skip = bins[digit] - need
                break
            need -= bins[digit]
    assert reads == 15 * lines
    assert mask_bytes == 12 * ((lines + 3) // 4) * 16

    winners = []
    for key, index in pairs:
        if key == prefix and skip:
            skip -= 1
        elif key >= prefix:
            winners.append((key, index))
    assert not skip and len(winners) == k
    return winners


def first_run(row, rows):
    return RUN - row * (RUN // rows)


def active(lines):
    return 8 * (lines + 8 + 16) + 6 * lines + 20 + 8


def finish(lines, heads):
    edges = active(lines)
    return edges + (edges - 1) // (heads - 1)


def check_ids(winners, bits, k):
    # Sort the entire prefix by numerical FP32 value without the rank transform.
    values = [struct.unpack(">f", x.to_bytes(4, "big"))[0] for x in bits]
    best = sorted(range(len(bits)), key=lambda i: (values[i], i))[-k:]
    ids = [i for _, i in winners]
    expected = sorted(best) + [-1] * (k - len(best))
    assert ids + [-1] * (k - len(ids)) == expected, (k, len(bits))


def check_tile(scores, k, heads, masks, bubbles=False):
    rows = len(scores)
    regular, finals, winners = [], [], []
    for row, bits in enumerate(scores):
        winners.append([(rank(x), i) for i, x in enumerate(bits[:k])])
        check_ids(winners[row], bits[:k], k)
        start, size = k, first_run(row, rows)
        while start < len(bits):
            end = min(start + size, len(bits))
            # Only regular closes take the spare. Finals keep their run.
            if end < len(bits):
                assert end % LANES == 0
                frame = end // 16 - 1
                stalls = frame // 7 if bubbles else 0
                slot = (frame + stalls) * rows + row
                regular.append((slot * heads, row, start, end))
            else:
                finals.append((None, row, start, end))
            start, size = end, RUN

    reusable = 0
    for close, row, start, end in sorted(regular) + finals:
        if close is not None:
            assert close >= reusable
            reusable = close + finish((k + end - start) // LANES, heads) + 1
        incoming = [(rank(scores[row][i]), i) for i in range(start, end)]
        winners[row] = merge(winners[row] + incoming, k, masks)
        check_ids(winners[row], scores[row][:end], k)


def check_bounds(k, heads, rows):
    winner_lines = rows * k // LANES
    rank_lines = winner_lines + (rows + 1) * RUN // LANES
    assert rank_lines <= MASK_BASE and (MASK_BASE + 8) * 16 == 6 * 1024
    assert winner_lines * 128 <= 32 * 1024
    assert (rank_lines + winner_lines) * 128 <= 80 * 1024  # Flat baseline.

    slots = sorted(((first_run(r, rows) + turn * RUN) // 16 - 1) * rows + r
                   for turn in range(3) for r in range(rows))
    assert slots[0] - (-1) == 48  # Prior seed rank slot is -1.
    assert {b - a for a, b in zip(slots, slots[1:])} == {47, 47 + rows}
    for lines in range(k // LANES + 1, (k + RUN) // LANES + 1):
        check_mask_ports(lines)
        # In the densest schedule every Hth clock belongs to ingress.
        last = finish(lines, heads)
        assert last - last // heads == active(lines)
        assert (last - 1) - (last - 1) // heads == active(lines) - 1
        assert last + 1 <= 47 * heads
    lines = (k + RUN) // LANES
    assert active(lines) == (780 if k == 512 else 1452)
    assert (rows + 1) * active(lines) == (7020 if k == 512 else 7260)
    # Stable compaction reads all ranks and old IDs, then writes k pairs.
    common = 128 * lines + 12 * k
    mask_bytes = 12 * ((lines + 3) // 4) * 16
    traffic = (8 * 128 * lines + common, 15 * 16 * lines + common, mask_bytes)
    assert traffic == ((52224, 20864, 1920) if k == 512 else (125952, 56960, 4224))


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    masks = new_masks()  # Never cleared between merges or profiles.
    rng = random.Random(120)
    for name, heads, k in PROFILES:
        rows = 8 if k == 512 else 4
        check_bounds(k, heads, rows)
        short = (0, 1, k - 1, k, k + 1, k + 16, k + 31, k + 33)
        for i in range(0, len(short), rows):
            check_tile([[0] * n for n in short[i:i + rows]], k, heads, masks)
        # Row zero closes exactly full. Other rows exercise partial mask groups.
        lengths = [k + first_run(r, rows) + 2 * RUN + 31 * r for r in range(rows)]
        random_bits = [[rng.randrange(0x7f800000) | (rng.getrandbits(1) << 31)
                        for _ in range(n)] for n in lengths]
        check_tile(random_bits, k, heads, masks)
        check_tile(random_bits, k, heads, masks, bubbles=True)
        check_tile([[(i % 2) << 31 for i in range(n)] for n in lengths], k, heads, masks)
        palette = [0xff7fffff, 0x80000002, 0x80000001, 0x80000000, 0, 1, 2, 0x7f7fffff]
        check_tile([rng.choices(palette, k=n) for n in lengths], k, heads, masks)
        print(f"{name} H={heads} k={k} passed")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Check the banked A-WS selector against a full numeric sort, without timing."""

import random
import struct


def rank(score):
    """Map finite binary32 scores to increasing unsigned keys."""
    bits = struct.unpack(">I", struct.pack(">f", score))[0]
    magnitude = bits & 0x7FFFFFFF
    if magnitude >= 0x7F800000:
        raise ValueError("A-WS requires finite FP32 scores")
    if magnitude == 0:
        bits = 0
    return bits ^ (0xFFFFFFFF if bits >> 31 else 0x80000000)


def beats(old, block):
    """Read the previous winners first, then the newer IDs, four per beat."""
    for bank in (old, block):
        for start in range(0, len(bank), 4):
            yield bank[start:start + 4]


def cutoff(old, block, k):
    """Find the Kth rank and the number of early ties to discard."""
    prefix = 0
    remaining = k
    for shift in (24, 16, 8, 0):
        hist = [[0] * 256 for _ in range(4)]
        for beat in beats(old, block):
            for lane, (key, _) in enumerate(beat):
                if key >> (shift + 8) == prefix:
                    hist[lane][(key >> shift) & 255] += 1
        for digit in range(255, -1, -1):
            count = sum(lane[digit] for lane in hist)
            if remaining <= count:
                prefix = (prefix << 8) | digit
                break
            remaining -= count

    return prefix, count - remaining


def reduce_block(old, block, dest, k):
    """Select into the other winner bank without modifying either source."""
    prefix, drop = cutoff(old, block, k)
    for beat in beats(old, block):
        packed = []
        for item in beat:
            key, _ = item
            if key == prefix and drop:
                drop -= 1
            elif key >= prefix:
                packed.append(item)
        dest.extend(packed)
    assert drop == 0 and len(dest) == k


class Row:
    """One reusable row slot with four distinct K-entry banks of (u32 rank, u32 ID)."""

    def __init__(self, k):
        self.k = k
        self.collect = [[], []]
        self.winners = [[], []]
        self.n = 0
        self.blocks = 0

    def accept(self, score):
        block = self.collect[self.blocks % 2]
        block.append((rank(score), self.n))
        self.n += 1
        if len(block) == self.k:
            self._consume()

    def _consume(self):
        bank = self.blocks % 2
        block = self.collect[bank]
        dest = self.winners[bank]
        dest.clear()
        if self.blocks == 0:
            dest.extend(block)
        else:
            reduce_block(self.winners[1 - bank], block, dest, self.k)
        block.clear()
        self.blocks += 1

    def finish(self):
        full = max(0, self.blocks - 1)
        if self.collect[self.blocks % 2]:
            self._consume()
        ids = [index for _, index in self.winners[(self.blocks - 1) % 2]] if self.blocks else []
        self.n = self.blocks = 0
        return len(ids), ids + [-1] * (self.k - len(ids)), full


def select(scores, k):
    row = Row(k)
    for score in scores:
        row.accept(score)
    return row.finish()


def check(name, scores, k, actual=None):
    count, ids, full = select(scores, k) if actual is None else actual
    # Round the oracle inputs to FP32, then compare numeric values directly.
    values = [struct.unpack(">f", struct.pack(">f", s))[0] for s in scores]
    order = sorted(range(len(values)), key=lambda i: (values[i], i), reverse=True)
    expected = sorted(order[:k])
    if count != len(expected) or ids != expected + [-1] * (k - len(expected)):
        raise AssertionError(f"{name}, K={k}: count or padded IDs differ from full sort")
    expected_full = max(0, len(scores) // k - 1)
    if full != expected_full:
        raise AssertionError(f"{name}, K={k}: {full} full compactions, expected {expected_full}")


def check_csa_rows():
    # Interleave four causal prefixes. Reuse the same slots with shorter rows.
    rows = [Row(512) for _ in range(4)]
    for first in (524284, 4096, 2044, 0):
        lengths = [(q + 1) // 4 for q in range(first, first + 4)]
        scores = [[] for _ in rows]
        for index in range(max(lengths)):
            for lane, row in enumerate(rows):
                if index < lengths[lane]:
                    score = (index * (lane + 1)) % 17
                    scores[lane].append(score)
                    row.accept(score)
        for lane, row in enumerate(rows):
            check(f"CSA q={first + lane}", scores[lane], 512, row.finish())


def main():
    rng = random.Random(5090)
    for k in (512, 2048):
        for score in (float("inf"), -float("inf"), float("nan")):
            try:
                select([0] * (2 * k) + [score], k)
            except ValueError:
                continue
            raise AssertionError("accepted a nonfinite score")

        for n in (0, 1, k - 1, k, k + 1, 2 * k - 1, 2 * k, 2 * k + 1):
            check(f"boundary n={n}", list(range(n)), k)
        check("signed zero", [0.0, -0.0] * (2 * k + 1), k)
        check("mixed ties", [-2, 3, -1, 3, 0, 3, -1] * k, k)
        check("round to even", [1 + 2**-24] * k + [1.0] * k, k)
        check("adjacent negatives", [-1 - 2**-23, -1, -1 + 2**-24] * (k - 1), k)
        check("subnormals", [2**-149, -2**-149, -0.0, 0.0] * (k - 1), k)
        check("random tail", [rng.uniform(-10, 10) for _ in range(9 * k + 37)], k)
        check("late winners", [1.5] * (2 * k) + [-1] * k + [4] * k + [5] * 3, k)
        check("flat", [1.0] * 131072, k)
    check_csa_rows()
    print("A-WS checks passed for K=512 and K=2048")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the static checks")
    main()

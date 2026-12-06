#!/usr/bin/env python3
"""Check the finite-FP32 A-WS selector against a full numeric sort."""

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


def compact(pool, k):
    """Find the kth largest key, then retain winners in arrival order."""
    prefix = 0
    remaining = k
    for shift in (24, 16, 8, 0):
        counts = [0] * 256
        for key, _ in pool:
            if key >> (shift + 8) == prefix:
                counts[(key >> shift) & 255] += 1
        for digit in range(255, -1, -1):
            if remaining <= counts[digit]:
                prefix = (prefix << 8) | digit
                break
            remaining -= counts[digit]

    # The final bucket contains all ties. Keep its last 'remaining' IDs.
    drop = counts[digit] - remaining
    write = 0
    for key, index in pool:
        if key == prefix and drop:
            drop -= 1
        elif key >= prefix:
            pool[write] = (key, index)
            write += 1
    assert write == k
    del pool[write:]
    return prefix


def select(scores, k):
    pool = []
    gate = 0
    full = 0
    for index, score in enumerate(scores):
        key = rank(score)
        if key >> 24 < gate:
            continue
        pool.append((key, index))
        if len(pool) == 2 * k:
            cutoff = compact(pool, k)
            gate = cutoff >> 24
            full += 1

    if len(pool) > k:
        compact(pool, k)
    ids = [index for _, index in pool]
    return len(ids), ids + [-1] * (k - len(ids)), full


def check(name, scores, k, expected_full=None):
    count, ids, full = select(scores, k)
    # Round the oracle inputs to FP32, then compare numeric values directly.
    values = [struct.unpack(">f", struct.pack(">f", s))[0] for s in scores]
    order = sorted(range(len(values)), key=lambda i: (values[i], i), reverse=True)
    expected = sorted(order[:k])
    if count != len(expected) or ids != expected + [-1] * (k - len(expected)):
        raise AssertionError(f"{name}, K={k}: count or padded IDs differ from full sort")
    if expected_full is not None and full != expected_full:
        raise AssertionError(f"{name}, K={k}: {full} full compactions, expected {expected_full}")


def main():
    for score in (float("inf"), -float("inf"), float("nan")):
        try:
            select([score], 512)
        except ValueError:
            continue
        raise AssertionError("accepted a nonfinite score")

    rng = random.Random(5090)
    for k in (512, 2048):
        for n in (0, 1, k - 1, k, k + 1, 2 * k - 1, 2 * k, 2 * k + 1):
            check(f"boundary n={n}", list(range(n)), k, int(n >= 2 * k))
        check("signed zero", [0.0, -0.0] * (2 * k + 1), k)
        check("mixed ties", [-2, 3, -1, 3, 0, 3, -1] * k, k)
        check("adjacent negatives", [-1 - 2**-23, -1, -1 + 2**-24] * (k - 1), k)
        check("subnormals", [2**-149, -2**-149, -0.0, 0.0] * (k - 1), k)
        check("random tail", [rng.uniform(-10, 10) for _ in range(9 * k + 37)], k)
        # Admit lower scores in the cutoff byte, then raise the gate at 4.0.
        scores = [1.5] * (2 * k) + [-1] * k + [1.0] * k + [4.0] * k + [1.5] * k
        check("gate", scores, k, 3)
    check("flat", [1.0] * 131072, 2048, 63)
    print("A-WS checks passed for K=512 and K=2048")


if __name__ == "__main__":
    main()

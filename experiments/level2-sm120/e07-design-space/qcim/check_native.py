#!/usr/bin/env python3
"""Replay native.cu scores through the plane selector and compare with a full sort."""

import struct
import sys

from check_selector import PROFILES, RUN, check_ids, first_run, merge, new_masks, rank
from compare import visible


def check(scores, name, heads, k, n, prepared=131072):
    # Use the final suffix row, including its shortened first run.
    v = visible(name, n, prepared)
    rows = 4 if k == 2048 else 8
    masks = new_masks()
    pairs = [(rank(x), i) for i, x in enumerate(scores[:v])]
    winners = pairs[:k]
    start, size = k, first_run(rows - 1, rows)
    while start < v:
        winners = merge(winners + pairs[start:start + size], k, masks)
        start += size
        size = RUN

    check_ids(winners, scores[:v], k)
    ids = [i for _, i in winners]
    if name == "GLM":
        expanded = [4 * i + j for i in ids for j in range(4)] + list(range(4 * v, n))
        assert len(expanded) == 4 * len(ids) + n % 4 and expanded[-1] < n
    elif name == "ERNIE":
        assert v + min(n, 128) == n and (not ids or ids[-1] < v)
    elif name == "DeepSeek":
        assert all(i < prepared and 4 * i + 3 < n for i in ids)
    else:
        assert v == n
    print(f"{name} n={n} H={heads} k={k} V={v} exact IDs passed")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("Use python3 check_native.py scores.bin with assertions enabled")
    count = 512 * 1024
    with open(sys.argv[1], "rb") as file:
        for h in (32, 64):
            data = struct.unpack(f"<{count}I", file.read(4 * count))
            for profile in PROFILES:
                if profile[1] == h:
                    for length in (128, 256, 512):
                        check(data, *profile, length * 1024)
            if h == 32:
                for n in (2051, 2052):
                    check(data, "GLM", h, 512, n)
            else:
                for n in (128, 129):
                    check(data, "ERNIE", h, 2048, n)
                check(data, "DeepSeek", h, 512, 4096, prepared=513)
        assert not file.read(1)

#!/usr/bin/env python3
"""Compare SM120 Q-stationary SRAM-CIM with PR 56 under explicit service and cost assumptions."""

import argparse
from math import ceil, isfinite

from check_selector import PROFILES, RUN, first_run


def visible(name, n, prepared=131072):
    if name == "DeepSeek":
        return min(prepared, n // 4)
    if name == "GLM":
        return n // 4
    if name == "ERNIE":
        return max(0, n - 128)
    return n


def check_ports(frame):
    """Relative to B. Check the two first blocks and every later replay across frames."""
    ring = (128 - frame // 16) // 9
    assert ring == {128: 13, 256: 12, 512: 10}[frame]
    reads, meta, replay = set(), [-3, -3], [-1] * 8
    for group, start in enumerate((0, frame, 3 * frame, 4 * frame)):
        def reserve(edge):
            assert edge not in reads
            reads.add(edge)

        reserve(start - 5)  # Scale line
        for b in range(frame // 16):
            t = start + b * 16
            reserve(t - 3)
            assert meta[b % 2] < t - 2
            meta[b % 2] = t + 15 + 10 + 4  # Last even FMA issue
            for j in range(8):
                even = t + 2 * j
                if b == 0:
                    reserve(even - 2)
                    assert start - 4 < even - 1
                    replay[j] = group
                assert replay[j] == group
                # Pair register updates coincide with the preceding odd issue (old data).
                if b or j:
                    assert last_odd == even - 1
                last_odd = even + 1
        assert len(reads) == (group + 1) * (frame // 16 + 9)
    # Only an average port budget. Backpressure is required on reply bursts.
    assert frame // 16 + 9 + 34 <= frame
    assert 9 * frame // 16 + 9 + 34 <= frame
    return ring


def service(frame, depth, release, latency):
    # Optimistic upper bound, one sector per clock from first reply, no competing port traffic.
    window = depth * frame - 32 - release
    frames = ceil((latency + 34 + 32 + release) / frame)
    return window, min(1., depth / frames)


def merges(v, row, rows, k):
    """Return (merge count, rank lines, packed mask groups) including partial final runs."""
    tail = max(0, v - k)
    first = min(tail, first_run(row, rows))
    full, last = divmod(tail - first, RUN)
    count = lines = packs = 0
    for size, multiplicity in ((first, 1), (RUN, full), (last, 1)):
        if size:
            n = k // 32 + ceil(size / 32)
            count += multiplicity
            lines += multiplicity * n
            packs += multiplicity * ceil(n / 4)
    return count, lines, packs


def compare(name, heads, k, length, args):
    rows = 4 if k == 2048 else 8
    frame = heads * rows
    old_d = (384 - 9 * frame // 16) // 9
    new_d = check_ports(frame)
    old = service(frame, old_d, -11, args.latency)
    new = service(frame, new_d, 14, args.latency)
    cycles = groups = lines = packs = common_rank = 0
    for start in range(length - 1024 + 1, length + 1, rows):
        vs = [visible(name, start + r) for r in range(rows)]
        g = ceil(max(vs) / 16)
        groups += g
        cycles += g * frame
        for r, v in enumerate(vs):
            count, n, packed = merges(v, r, rows, k)
            lines += n
            packs += packed
            # Enabled bytes for ingress rank half-lines, compaction rank reads and writes.
            common_rank += 64 * ceil(v / 16) + 128 * n + 4 * k * count

    # Unit = energy of a baseline 128 B private SRAM access. See qcim-comparison.md.
    setup = 1024 * heads * 64
    rank_old = 1024 * lines + common_rank
    rank_new = 240 * lines + 192 * packs + common_rank
    q_saving = 64 * cycles + setup * (1 - args.program)
    net = (q_saving + rank_old - args.plane * rank_new) / 128
    net -= (cycles - groups * 16) / 2 * args.replay
    print(f"{name:9} {length//1024:3} {frame:3} {old[0]:4}/{new[0]:4} "
          f"{old[1]:.3f}/{new[1]:.3f} {cycles:11} {groups*1088:11} "
          f"{cycles*64:11} {rank_old:11} {rank_new:11} {net/cycles:7.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latency", type=int, default=1800, help="minimum sector latency in clocks")
    parser.add_argument("--plane", type=float, default=1., help="banked rank energy per byte / flat")
    parser.add_argument("--program", type=float, default=1., help="CIM write energy per byte / flat")
    parser.add_argument("--replay", type=float, default=0., help="incremental energy per replay pair in line units")
    parser.add_argument("--cim-area", type=float, default=2., help="compute macro area per KiB / flat SRAM")
    parser.add_argument("--rank-area", type=float, default=1.1, help="banked rank area per KiB / flat SRAM")
    args = parser.parse_args()
    if not __debug__ or any(not isfinite(x) or x < 0 for x in vars(args).values()):
        parser.error("Enable assertions and supply finite nonnegative costs")
    print(vars(args))
    area = 32 * (args.cim_area - 1) + 48 * (args.rank_area - 1)
    print(f"Break-even baseline dot area less other area changes: {area:.2f} ordinary KiB equivalents")
    print("profile    Ki   F   window    rate upper   scan_cycles   K_payload  Q_read_cut  rank56_B   rankCIM_B   limit")
    for profile in PROFILES:
        for length in (128, 256, 512):
            compare(*profile, length * 1024, args)


if __name__ == "__main__":
    main()

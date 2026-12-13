"""CPU contract for two-row Andante-OpenBPU4. No RTL, latency or power measurements."""

import csv
import struct
import sys
from typing import NamedTuple

import mxfp4_contract as ref


class Tile(NamedTuple):
    heads: int
    k: int
    bounds: tuple[int, ...]

    @property
    def groups(self):
        return (max(self.bounds) + 15) // 16

    def lines(self):
        """Requested Q, K and ID lines before any L2 hits."""
        live = sum(v > 0 for v in self.bounds)
        return 18 * (self.heads // 16) * live, 17 * self.groups, self.k * len(self.bounds) // 16


def request(profile, length, rows=16, prepared=None):
    """One prepared suffix in submission order. Core c owns tiles[c::core_count]."""
    if not 1 <= rows <= min(1024, length):
        raise ValueError("suffix rows")
    if prepared is None:
        prepared = length // 4
    h, k = ref.PROFILES[profile]
    bounds = [ref.row(profile, n, prepared).bound for n in range(length - rows + 1, length + 1)]
    return [Tile(h, k, tuple(bounds[i:i+2])) for i in range(0, rows, 2)]


def descriptor(tile, t, request_q, history, request_ids, pool_blocks):
    """Encode the fenced SMEM row. t is passed separately in rs2."""
    h, k, bounds = tile
    if not 0 <= t < 512 or len(bounds) not in (1, 2) or (h, k) not in ref.PROFILES.values():
        raise ValueError("tile")
    control = len(bounds) << 2 | (h == 64) << 1 | (k == 2048)
    q = request_q + 2 * t * 72 * h if tile.groups else 0
    output = request_ids + 2 * t * 4 * k
    return struct.pack("<QQQIIII88x", q, history, output, pool_blocks, control,
                       bounds[0], bounds[1] if len(bounds) == 2 else 0)


def validate(data, rows, t, ddr_bytes=ref.DDR):
    """Check one tile. Exclude hardware launch order and software allocation checks."""
    if not 1 <= rows <= 1024 or not 0 <= t < (rows + 1) // 2:
        raise ValueError("launch or tile number")
    if len(data) != 128 or any(data[40:]):
        raise ValueError("descriptor size or reserved bytes")
    q, history, output, blocks, control, v0, v1 = struct.unpack_from("<QQQIIII", data)
    a = min(2, rows - 2 * t)
    if control >> 2 != a or (a == 1 and v1):
        raise ValueError("control or unused bound")
    h, k = 64 if control & 2 else 32, 2048 if control & 1 else 512
    tile = Tile(h, k, (v0, v1)[:a])
    limit = 131072 if k == 512 else 524288
    if max(tile.bounds) > limit or blocks < tile.groups:
        raise ValueError("bound or short pool")
    if ddr_bytes % 64 or not 16 * 1024**2 <= ddr_bytes <= ref.DDR:
        raise ValueError("DDR aperture")
    for base, align, size in ((q, 128, 72 * h * a if tile.groups else 0),
                              (history, 64, 1088 * tile.groups), (output, 128, 4 * k * a)):
        if base % align or (size and (base < ref.DDR or base + size > ref.DDR + ddr_bytes)):
            raise ValueError("DDR span")
    return tile


def slices(heads):
    """Yield row, head and 32-term block at consecutive Q issues after the key load."""
    for p in range(heads // 2):
        for half in range(2):
            for j in range(4):
                for i in range(2):
                    yield j % 2, 2 * p + (j < 2), 2 * half + i


def fp_issues(heads, partial_latency=4, align_latency=8):
    """Return (edge, row, operation, pair) in order from the first key load."""
    if heads not in (32, 64) or not 1 <= align_latency <= 8 or partial_latency < 1:
        raise ValueError("unsupported score schedule")
    events = []
    first = 4 + 9 + partial_latency + align_latency
    for p in range(heads // 2):
        for op, offset in (("mul", 0), ("fma", 8), ("add", 17)):
            for r in range(2):
                events.append((first + 16 * p + offset + 2 * r, r, op, p))
    tree = first + 16 * (heads // 2 - 1) + 20
    for op, offset in (("sum01", 0), ("sum23", 8), ("final", 16), ("rank", 24)):
        for r in range(2):
            events.append((tree + offset + r, r, op, None))
    return sorted(events)


def key_clocks(heads):
    return fp_issues(heads)[-1][0] + 1


def merge_clocks(count):
    return 32 * ((count + 7) // 8 + 4) + 2 * count


def _merge(records, k):
    """Eight-bank bit splits, followed by stable scalar compaction in place."""
    need, skip, cutoff = k, len(records) - k, 0
    masks = [(1 << min(8, len(records) - start)) - 1 for start in range(0, len(records), 8)]
    for bit in reversed(range(32)):
        high = []
        for group, mask in enumerate(masks):
            ones = 0
            for lane in range(8):
                if mask >> lane & 1 and records[8 * group + lane][0] >> bit & 1:
                    ones |= 1 << lane
            high.append(ones)
        count = sum(branch.bit_count() for branch in high)
        if count >= need:
            cutoff |= 1 << bit
            skip = count - need
            masks = high
        else:
            need -= count
            masks = [mask ^ branch for mask, branch in zip(masks, high)]
    dst = 0
    for rank, key in records:
        if rank == cutoff and skip:
            skip -= 1
        elif rank >= cutoff:
            records[dst] = (rank, key)
            dst += 1
    assert dst == k and not skip
    del records[dst:]
    return cutoff


def select(tile, scores):
    """Consume live binary32 scores. Return padded ID rows and (group,row,N,final) merges."""
    if len(scores) != len(tile.bounds) or any(len(s) < v for s, v in zip(scores, tile.bounds)):
        raise ValueError("score rows")
    records = [[] for _ in tile.bounds]
    cutoffs = [0] * len(records)
    merges = []
    for g in range(tile.groups):
        for key in range(16 * g, 16 * (g + 1)):
            for r, bound in enumerate(tile.bounds):
                if key >= bound:
                    continue
                value = ref.rank(scores[r][key])
                if value >= cutoffs[r]:
                    records[r].append((value, key))
                    if len(records[r]) == tile.k:
                        cutoffs[r] = min(records[r])[0]
        final = g + 1 == tile.groups
        for r, row in enumerate(records):
            assert len(row) <= tile.k + 128
            if len(row) > tile.k + (0 if final else 112):
                merges.append((g, r, len(row), final))
                cutoffs[r] = _merge(row, tile.k)
    return [[key for _, key in row] + [-1] * (tile.k - len(row)) for row in records], merges


def matrix():
    """Per-request traffic and the larger of the two cores' unstalled score budgets."""
    for length in (8192, 16384, 32768):
        for profile in ref.PROFILES:
            tiles = request(profile, length)
            lines = [sum(values) for values in zip(*(tile.lines() for tile in tiles))]
            groups = max(sum(t.groups for t in tiles[c::2]) for c in range(2))
            yield profile, length, len(tiles), *lines, groups * 16 * key_clocks(tiles[0].heads)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow(("profile", "tokens", "tiles", "q_lines", "k_lines", "id_lines",
                     "max_core_score_clocks"))
    writer.writerows(matrix())

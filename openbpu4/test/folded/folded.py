"""CPU contract for two-row Andante-OpenBPU4. No RTL, latency or power measurements."""

import csv
import struct
import sys
from typing import NamedTuple

import mxfp4_contract as ref

# Arithmetic pipeline offsets for one full group.
Q_READ = 1
K64 = 5
HIGH_DELAY = 9
FP = 8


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
    limit = 262144 if k == 512 else 1048576
    if max(tile.bounds) > limit or blocks < tile.groups:
        raise ValueError("bound or short pool")
    if ddr_bytes % 64 or not 16 * 1024**2 <= ddr_bytes <= ref.DDR:
        raise ValueError("DDR aperture")
    for base, align, size in ((q, 128, 72 * h * a if tile.groups else 0),
                              (history, 64, 1088 * tile.groups), (output, 128, 4 * k * a)):
        if base % align or (size and (base < ref.DDR or base + size > ref.DDR + ddr_bytes)):
            raise ValueError("DDR span")
    return tile


def phase_interval(heads):
    """Duration of one row against two adjacent keys, excluding the two-edge group prologue."""
    if heads not in (32, 64):
        raise ValueError("index heads")
    return 2 * heads


def q_word(row, block, line, quarter):
    """Physical slice and address for one 128-bit write to the Q array."""
    z, j = divmod(line, 8)
    head = 16 * block + 2 * j + quarter // 2
    return 2 * z + quarter % 2, 64 * row + head


def q_issues(heads):
    """Yield (edge, key, row, head) for each dot slot. Adjacent slots share one Q read."""
    interval = phase_interval(heads)
    for phase in range(16):
        row = phase % 2
        for batch in range(heads // 8):
            first = phase * interval + 2 + 16 * batch
            for slot in range(16):
                lane, position = divmod(slot % 8, 2)
                key = (phase & ~1) + (position ^ (lane % 2))
                head = 8 * batch + 2 * lane + (slot < 8)
                yield first + slot, key, row, head


def fp_issues(heads):
    """Issue edges for the MUL/FMA port, ADD port and rank path of an entire group."""
    interval = phase_interval(heads)
    events = []
    for phase in range(16):
        row = phase % 2
        for batch in range(heads // 8):
            b = phase * interval + 2 + Q_READ + 2 * K64 + HIGH_DELAY + 16 * batch
            for x in range(8):
                lane, position = divmod(x, 2)
                key = (phase & ~1) + (position ^ (lane % 2))
                pair = 4 * batch + lane
                events.append((b + x, key, row, "mul", pair))
                events.append((b + x + FP, key, row, "fma", pair))
                events.append((b + x + 2 * FP, key, row, "add", pair))
        # Relative to the last batch. Retire the even key before the odd key.
        for op, offset in (("sum01", 26), ("sum23", 30), ("final", 40), ("rank", 48)):
            for parity in range(2):
                position = 1 - parity if op in ("sum01", "sum23") else parity
                events.append((b + offset + position, (phase & ~1) + parity, row, op, None))
    return sorted(events)


def group_clocks(heads):
    """First load through retirement of a complete isolated two-row group."""
    return 16 * phase_interval(heads) + 56


def matrix():
    """Per-request traffic and the larger per-core D128 issue count."""
    for length in (8192, 16384, 32768):
        for profile in ref.PROFILES:
            tiles = request(profile, length)
            lines = [sum(values) for values in zip(*(tile.lines() for tile in tiles))]
            phases = max(sum((v + 1) // 2 for t in tiles[c::2] for v in t.bounds) for c in range(2))
            yield profile, length, len(tiles), *lines, phases * phase_interval(tiles[0].heads)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow(("profile", "tokens", "tiles", "q_lines", "k_lines", "id_lines",
                     "max_core_score_issues"))
    writer.writerows(matrix())

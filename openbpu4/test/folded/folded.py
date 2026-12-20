"""CPU contract for two-row Andante-OpenBPU4. No RTL, latency or power measurements."""

import csv
import struct
import sys
from typing import NamedTuple

import mxfp4_contract as ref

# Fixed timing of the proposed common ASIC and FPGA build.
Q_READ = 1
K64 = 5
HIGH_DELAY = 9
FP = 8
RESERVE = 512
BANK_STRIDE = (2048 + RESERVE) // 8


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
    """First load to first legal group decision, with one drain for all 16 keys."""
    return 16 * phase_interval(heads) + 56


def record_location(row, index):
    return index % 8, BANK_STRIDE * row + index // 8


def merge_clocks(count):
    return 32 * ((count + 7) // 8 + 4) + 2 * count


class Group(NamedTuple):
    offer: int
    start: int
    release: int
    decision: int
    end: int


def group_service(tile, merges, line_clocks):
    """From the first K offer through the end check and merges. Excludes Q and export."""
    if line_clocks < 1:
        raise ValueError("line service")
    pauses = [0] * tile.groups
    for g, _, count, _ in merges:
        pauses[g] += merge_clocks(count)
    reader_free = engine_free = 0
    slot_free = [0, 0]
    for g, merge in enumerate(pauses):
        slot = g % 2
        offer = max(reader_free, slot_free[slot])
        reader_free = offer + 17 * line_clocks
        start = max(engine_free, reader_free)
        slot_free[slot] = start + 14 * phase_interval(tile.heads) + 8
        decision = start + group_clocks(tile.heads)
        check = int(bool(merge) or g + 1 == tile.groups)
        engine_free = decision + check + merge
        yield Group(offer, start, slot_free[slot] - 1, decision, engine_free)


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
        # A group reserves the append port and room for 16 records on both rows.
        assert all(len(row) <= tile.k + RESERVE - 16 for row in records)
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
            assert len(row) <= tile.k + RESERVE
            if len(row) > tile.k + (0 if final else RESERVE - 16):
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
            yield profile, length, len(tiles), *lines, groups * group_clocks(tiles[0].heads)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout)
    writer.writerow(("profile", "tokens", "tiles", "q_lines", "k_lines", "id_lines",
                     "max_core_score_clocks"))
    writer.writerows(matrix())

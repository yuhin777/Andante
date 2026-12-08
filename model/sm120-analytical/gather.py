"""Untimed physical compressed-KV traffic for the H64 attention consumer."""
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from itertools import groupby, zip_longest

from schema import Unsupported


class SectorCache:
    """One capacity and recency order for dense intervals and physical KV.

    touch(tag, start, stop) uses half-open sector offsets in a dense stream.
    Sparse keys identify disjoint, fixed-size runs of sectors. Only the oldest
    run can be partially resident. The next access always reads the whole run.
    """
    def __init__(self, size):
        self.capacity = int(size // 32)
        self.used = self._epoch = 0
        self.lines = deque()
        self._runs = OrderedDict()

    def _trim(self):
        while self.used > self.capacity:
            excess = self.used - self.capacity
            if self._runs:
                key = next(iter(self._runs))
                stamp, width = self._runs[key]
                if not self.lines or stamp < self.lines[0][0]:
                    if width <= excess:
                        del self._runs[key]
                    else:
                        self._runs[key] = stamp, width - excess
                    self.used -= min(excess, width)
                    continue
            stamp, tag, a, b = self.lines.popleft()
            if excess < b - a:
                self.lines.appendleft((stamp, tag, a + excess, b))
            self.used -= min(excess, b - a)

    def touch(self, tag, start, stop):
        kept = deque()
        hits = 0
        for stamp, name, a, b in self.lines:
            if name != tag or a >= stop or b <= start:
                kept.append((stamp, name, a, b))
                continue
            hits += min(stop, b) - max(start, a)
            if a < start:
                kept.append((stamp, tag, a, start))
            if stop < b:
                kept.append((stamp, tag, stop, b))
        self.used += stop - start - hits
        if kept and kept[-1][:2] == (self._epoch, tag) and kept[-1][3] == start:
            start = kept.pop()[2]
        self._epoch += 1
        kept.append((self._epoch, tag, start, stop))
        self.lines = kept
        self._trim()
        return hits

    def panel(self, slots, scales, isolated, xv=False):
        """Probe one concurrent group before eviction. XV reloads only RoPE."""
        self._epoch += 1
        misses = merges = scatter_misses = 0
        # Even and odd keys address the 448 B and 128 B runs of one token.
        # Negative keys address 32 B footer sectors, one per four tokens.
        for group, width, component in ((scales, 1, -1), (slots, 14, 0), (slots, 4, 1)):
            if xv and component != 1:
                continue
            for ident, readers in group.items():
                key = ~ident if component == -1 else 2*ident + component
                old = self._runs.pop(key, None)
                missing = width - (old[1] if old else 0)
                self._runs[key] = self._epoch, width
                misses += missing
                merges += missing * (readers - 1)
                if missing and component == -1 and ident in isolated:
                    scatter_misses += 1
        self.used += misses
        self._trim()
        return misses, merges, scatter_misses


@dataclass(frozen=True)
class PhysicalGather:
    """Valid slots by global row. indices preserves the consumer's enumeration."""
    addresses: tuple[tuple[int, ...], ...]
    indices: tuple[int, ...]
    persistent: bool
    entries: int
    distinct: int
    tile: int
    rows: int
    tag = "compressed_cache"
    write = False
    offset = 0

    @property
    def size(self):
        return 2 * self.entries * (584 if self.persistent else 712)

    @property
    def unique(self):
        return self.distinct * 584

    def _rounds(self, first, last, ctas):
        if not 0 <= first < last <= ctas:
            raise Unsupported("invalid compressed gather wave")
        if not self.persistent:
            if ctas != 2 * len(self.indices):
                raise Unsupported("H64 needs two native CTAs per row")
            yield [(self.indices[i], min(last, 2*i+2) - max(first, 2*i))
                   for i in range(first//2, (last+1)//2)]
            return
        # One reader owns one request-local tile, including a possible tail.
        def tile_id(r):
            return r // self.rows, (r % self.rows) // self.tile

        tiles = [tuple(group) for _, group in groupby(self.indices, tile_id)]
        if len(tiles) != ctas:
            raise Unsupported("persistent gather needs one CTA per published tile")
        for current in zip_longest(*tiles[first:last]):
            active = [(r, 1) for r in current if r is not None]
            yield active
            yield active  # The same CTA executes the second pass after the first.

    def access(self, cache, first, last, ctas):
        """Return the shared engine's sector counters for [first, last) CTAs."""
        result = Counter()
        for group in self._rounds(first, last, ctas):
            rows = [(self.addresses[r], readers) for r, readers in group]
            for start in range(0, max(len(row) for row, _ in rows), 64):
                self._panel(cache, rows, start, result)
        return result

    def _panel(self, cache, rows, start, result):
        slots, scales, adjacent = Counter(), Counter(), set()
        scattered = jumps = distance = runs = 0
        for row, readers in rows:
            for warp in (start, start + 32):
                words = {}
                for i in range(warp, min(warp + 32, len(row))):
                    slot = row[i]
                    slots[slot] += readers
                    words[slot >> 2] = None
                    if not i or slot != row[i-1] + 1 or slot % 64 == 0:
                        runs += readers
                    if i:
                        gap = abs((slot >> 6) - (row[i-1] >> 6))
                        jumps += readers * (gap > 1)
                        distance += readers * gap
                # One 8-byte scale load per valid lane. Deduplicate each
                # warp's sectors before testing adjacency within a 128 B line.
                for word in words:
                    scales[word] += readers
                    if ((word % 4 and word-1 in words) or
                            (word % 4 != 3 and word+1 in words)):
                        adjacent.add(word)
                    else:
                        scattered += readers
        entries = sum(slots.values())
        scale_reads = sum(scales.values())
        misses, merges, isolated = cache.panel(slots, scales, scales.keys() - adjacent)
        rereads = 0
        if not self.persistent:
            rereads = 4 * entries
            cold, merged, _ = cache.panel(slots, {}, (), xv=True)
            misses += cold
            merges += merged
        reads = 18 * entries + scale_reads + rereads
        hits = reads - misses - merges
        result.update(reads=reads, misses=misses, merges=merges, hits=hits,
                      scattered=scattered, scattered_misses=isolated,
                      gather_reads=reads, gather_hits=hits, gather_misses=misses,
                      gather_merges=merges, gather_scale_reads=scale_reads,
                      gather_rope_rereads=rereads, gather_payload_runs=runs,
                      gather_page_jumps=jumps, gather_page_distance=distance)

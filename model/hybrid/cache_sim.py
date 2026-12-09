"""Physical sector amplification, L2 working-set retention, and discrete cache trackers."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from math import ceil, exp, gcd, isfinite
from typing import Iterable


def _pos_int(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected positive integer {name}, got {value!r}")
    return value


def _nonneg_int(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected non-negative integer {name}, got {value!r}")
    return value


def _pos_float(value: int | float, name: str) -> float:
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError(f"Expected positive finite {name}, got {value!r}")
    return float(value)


def _expected_granules(size_bytes: int, alignment_bytes: int, granule_bytes: int) -> float:
    """Return expected cache granules (sectors or lines) touched by one aligned block."""
    if size_bytes <= 0:
        return 0.0
    stride_gcd = gcd(alignment_bytes, granule_bytes)
    return 1.0 + (stride_gcd * ((size_bytes - 1) // stride_gcd)) / granule_bytes


@dataclass(frozen=True)
class AccessPattern:
    """Pure geometry descriptor for sparse or contiguous KV/tensor memory gathers."""

    entry_bytes: int
    tokens_per_block: int
    alignment_bytes: int
    sector_bytes: int = 32
    line_bytes: int = 128
    num_selected_blocks: int = 1
    tail_tokens: int = 0
    total_pool_entries: int | None = None
    sharing_queries: int = 1
    l2_capacity_bytes: int | None = None

    def __post_init__(self) -> None:
        _pos_int(self.entry_bytes, "entry_bytes")
        _pos_int(self.tokens_per_block, "tokens_per_block")
        _pos_int(self.alignment_bytes, "alignment_bytes")
        _pos_int(self.sector_bytes, "sector_bytes")
        _pos_int(self.line_bytes, "line_bytes")
        _nonneg_int(self.num_selected_blocks, "num_selected_blocks")
        _nonneg_int(self.tail_tokens, "tail_tokens")
        _pos_int(self.sharing_queries, "sharing_queries")
        if self.total_pool_entries is not None:
            _pos_int(self.total_pool_entries, "total_pool_entries")
            if self.num_selected_blocks > self.total_pool_entries:
                raise ValueError(
                    f"num_selected_blocks ({self.num_selected_blocks}) exceeds "
                    f"total_pool_entries ({self.total_pool_entries})"
                )
        if self.l2_capacity_bytes is not None:
            _nonneg_int(self.l2_capacity_bytes, "l2_capacity_bytes")


@dataclass(frozen=True)
class AccessPatternSummary:
    """Physical bus transaction counts, amplification, and L2/DRAM split."""

    useful_bytes: int
    useful_bytes_per_query: int
    issued_sectors: int
    issued_sectors_per_query: int
    issued_sector_bytes: int
    sector_amplification: float
    issued_lines: int
    issued_line_bytes: int
    line_amplification: float
    unique_blocks: float
    reuse_factor: float
    l2_hit_bytes: float
    dram_read_bytes: float


def analyze_access_pattern(
    pattern_or_entry_bytes: AccessPattern | int | None = None,
    tokens_per_block: int | None = None,
    alignment_bytes: int | None = None,
    sector_bytes: int = 32,
    line_bytes: int = 128,
    num_selected_blocks: int = 1,
    tail_tokens: int = 0,
    total_pool_entries: int | None = None,
    sharing_queries: int = 1,
    l2_capacity_bytes: int | None = None,
    *,
    entry_bytes: int | None = None,
) -> AccessPatternSummary:
    """Compute exact physical sector amplification and multi-query pool reuse."""
    if pattern_or_entry_bytes is None:
        pattern_or_entry_bytes = entry_bytes
    elif entry_bytes is not None:
        raise TypeError("pass entry bytes either positionally or as entry_bytes, not both")
    if pattern_or_entry_bytes is None:
        raise TypeError("analyze_access_pattern() missing pattern or entry_bytes")
    if isinstance(pattern_or_entry_bytes, AccessPattern):
        pat = pattern_or_entry_bytes
    else:
        if tokens_per_block is None or alignment_bytes is None:
            raise TypeError(
                "tokens_per_block and alignment_bytes are required when passing entry_bytes"
            )
        pat = AccessPattern(
            entry_bytes=pattern_or_entry_bytes,
            tokens_per_block=tokens_per_block,
            alignment_bytes=alignment_bytes,
            sector_bytes=sector_bytes,
            line_bytes=line_bytes,
            num_selected_blocks=num_selected_blocks,
            tail_tokens=tail_tokens,
            total_pool_entries=total_pool_entries,
            sharing_queries=sharing_queries,
            l2_capacity_bytes=l2_capacity_bytes,
        )

    full_block_bytes = pat.entry_bytes * pat.tokens_per_block
    extra_full_blocks, rem_tail_tokens = divmod(pat.tail_tokens, pat.tokens_per_block)
    effective_full_blocks = pat.num_selected_blocks + extra_full_blocks
    tail_bytes = rem_tail_tokens * pat.entry_bytes

    useful_per_query = effective_full_blocks * full_block_bytes + tail_bytes
    useful_total = useful_per_query * pat.sharing_queries

    avg_sectors_per_block = _expected_granules(
        full_block_bytes, pat.alignment_bytes, pat.sector_bytes
    )
    avg_lines_per_block = _expected_granules(
        full_block_bytes, pat.alignment_bytes, pat.line_bytes
    )
    tail_sectors_per_query = (
        ceil(_expected_granules(tail_bytes, pat.alignment_bytes, pat.sector_bytes))
        if tail_bytes > 0
        else 0
    )
    tail_lines_per_query = (
        ceil(_expected_granules(tail_bytes, pat.alignment_bytes, pat.line_bytes))
        if tail_bytes > 0
        else 0
    )

    sectors_per_query = ceil(effective_full_blocks * avg_sectors_per_block) + tail_sectors_per_query
    lines_per_query = ceil(effective_full_blocks * avg_lines_per_block) + tail_lines_per_query

    issued_sectors = sectors_per_query * pat.sharing_queries
    issued_sector_bytes = issued_sectors * pat.sector_bytes
    issued_lines = lines_per_query * pat.sharing_queries
    issued_line_bytes = issued_lines * pat.line_bytes

    sector_amp = (issued_sector_bytes / useful_total) if useful_total > 0 else 1.0
    line_amp = (issued_line_bytes / useful_total) if useful_total > 0 else 1.0

    requested_blocks_total = pat.num_selected_blocks * pat.sharing_queries
    if pat.total_pool_entries is not None and pat.num_selected_blocks > 0:
        k = pat.num_selected_blocks
        n_pool = pat.total_pool_entries
        unique_blocks = n_pool * (1.0 - (1.0 - k / n_pool) ** pat.sharing_queries)
    else:
        unique_blocks = float(requested_blocks_total)

    reuse_factor = (
        (requested_blocks_total / unique_blocks) if unique_blocks > 0 else 1.0
    )

    unique_extra_sectors = extra_full_blocks * avg_sectors_per_block + tail_sectors_per_query
    unique_sector_bytes = (
        unique_blocks * avg_sectors_per_block + unique_extra_sectors
    ) * pat.sector_bytes
    unique_sector_bytes = min(float(issued_sector_bytes), unique_sector_bytes)

    if pat.l2_capacity_bytes is None:
        dram_read_bytes = unique_sector_bytes
        l2_hit_bytes = float(issued_sector_bytes) - dram_read_bytes
    elif pat.l2_capacity_bytes == 0:
        dram_read_bytes = float(issued_sector_bytes)
        l2_hit_bytes = 0.0
    elif unique_sector_bytes <= pat.l2_capacity_bytes:
        dram_read_bytes = unique_sector_bytes
        l2_hit_bytes = float(issued_sector_bytes) - dram_read_bytes
    else:
        hit_prob = pat.l2_capacity_bytes / unique_sector_bytes
        repeat_bytes = max(0.0, float(issued_sector_bytes) - unique_sector_bytes)
        l2_hit_bytes = repeat_bytes * hit_prob
        dram_read_bytes = float(issued_sector_bytes) - l2_hit_bytes

    return AccessPatternSummary(
        useful_bytes=useful_total,
        useful_bytes_per_query=useful_per_query,
        issued_sectors=issued_sectors,
        issued_sectors_per_query=sectors_per_query,
        issued_sector_bytes=issued_sector_bytes,
        sector_amplification=sector_amp,
        issued_lines=issued_lines,
        issued_line_bytes=issued_line_bytes,
        line_amplification=line_amp,
        unique_blocks=unique_blocks,
        reuse_factor=reuse_factor,
        l2_hit_bytes=l2_hit_bytes,
        dram_read_bytes=dram_read_bytes,
    )


@dataclass
class _BufferRecord:
    size_bytes: int
    end_traffic_bytes: float
    pin_onchip_sram: bool


class L2WorkingSetState:
    """Smooth set-associative L2 retention and optional on-chip SRAM buffer model."""

    def __init__(self, l2_capacity_bytes: int, associativity_efficiency: float = 1.0) -> None:
        _nonneg_int(l2_capacity_bytes, "l2_capacity_bytes")
        _pos_float(associativity_efficiency, "associativity_efficiency")
        self.l2_capacity_bytes: int = l2_capacity_bytes
        self.associativity_efficiency: float = associativity_efficiency
        self.l2_effective_bytes: float = l2_capacity_bytes * associativity_efficiency
        self.total_traffic_bytes: float = 0.0
        self._buffers: dict[str, _BufferRecord] = {}

    def write_buffer(self, name: str, size_bytes: int, pin_onchip_sram: bool = False) -> None:
        """Record a live producer buffer written at the current traffic cursor."""
        if not isinstance(name, str) or not name:
            raise ValueError(f"Buffer name must be a non-empty string, got {name!r}")
        _nonneg_int(size_bytes, f"size_bytes[{name!r}]")
        if type(pin_onchip_sram) is not bool:
            raise ValueError("pin_onchip_sram must be bool")
        if not pin_onchip_sram:
            self.total_traffic_bytes += size_bytes
        self._buffers[name] = _BufferRecord(
            size_bytes=size_bytes,
            end_traffic_bytes=self.total_traffic_bytes,
            pin_onchip_sram=pin_onchip_sram,
        )

    def advance_traffic(self, bytes_moved: int | float) -> None:
        """Advance intervening L2/DRAM traffic counter."""
        if type(bytes_moved) not in (int, float) or not isfinite(bytes_moved) or bytes_moved < 0:
            raise ValueError(f"Expected non-negative finite bytes_moved, got {bytes_moved!r}")
        self.total_traffic_bytes += float(bytes_moved)

    def retention_for(self, name: str) -> float:
        """Return smooth L2 retention fraction in [0, 1] for a previously written buffer."""
        rec = self._buffers.get(name)
        if rec is None or self.l2_effective_bytes <= 0:
            return 0.0
        intervening = max(0.0, self.total_traffic_bytes - rec.end_traffic_bytes)
        excess = max(0.0, rec.size_bytes - self.l2_effective_bytes)
        return exp(-(intervening + excess) / self.l2_effective_bytes)

    def read_buffer(
        self,
        name: str,
        requested_bytes: int,
        reuse_factor: float = 1.0,
        onchip_sram_bytes: int = 0,
    ) -> tuple[float, float, float]:
        """Return (l2_hit_bytes, dram_read_bytes, onchip_hit_bytes) for a buffer read."""
        if not isinstance(name, str) or not name:
            raise ValueError(f"Buffer name must be a non-empty string, got {name!r}")
        _nonneg_int(requested_bytes, f"requested_bytes[{name!r}]")
        reuse = _pos_float(reuse_factor, "reuse_factor")
        _nonneg_int(onchip_sram_bytes, "onchip_sram_bytes")

        if requested_bytes == 0:
            return (0.0, 0.0, 0.0)

        rec = self._buffers.get(name)
        onchip_hit_bytes = 0.0
        if rec is not None and rec.pin_onchip_sram:
            if onchip_sram_bytes > 0 and rec.size_bytes > onchip_sram_bytes:
                onchip_frac = onchip_sram_bytes / rec.size_bytes
            else:
                onchip_frac = 1.0
            onchip_hit_bytes = requested_bytes * onchip_frac

        l2_candidate_bytes = float(requested_bytes) - onchip_hit_bytes
        if l2_candidate_bytes <= 0.0:
            return (0.0, 0.0, onchip_hit_bytes)

        if rec is None:
            # Cold external buffer not produced in an earlier stage.
            if reuse <= 1.0 or self.l2_effective_bytes <= 0:
                l2_hit_bytes = 0.0
                dram_read_bytes = l2_candidate_bytes
            else:
                working_set = l2_candidate_bytes / reuse
                repeat_bytes = l2_candidate_bytes - working_set
                retention = exp(-max(0.0, working_set - self.l2_effective_bytes) / self.l2_effective_bytes)
                l2_hit_bytes = repeat_bytes * retention
                dram_read_bytes = l2_candidate_bytes - l2_hit_bytes
            self.total_traffic_bytes += dram_read_bytes
            self._buffers[name] = _BufferRecord(
                size_bytes=round(l2_candidate_bytes / reuse),
                end_traffic_bytes=self.total_traffic_bytes,
                pin_onchip_sram=False,
            )
            return (l2_hit_bytes, dram_read_bytes, onchip_hit_bytes)

        retention = self.retention_for(name)
        if reuse <= 1.0:
            l2_hit_bytes = l2_candidate_bytes * retention
            dram_read_bytes = l2_candidate_bytes - l2_hit_bytes
        else:
            first_pass = l2_candidate_bytes / reuse
            repeat_pass = l2_candidate_bytes - first_pass
            first_hit = first_pass * retention
            warm_retention = (
                exp(-max(0.0, rec.size_bytes - self.l2_effective_bytes) / self.l2_effective_bytes)
                if self.l2_effective_bytes > 0
                else 0.0
            )
            repeat_hit = repeat_pass * warm_retention
            l2_hit_bytes = first_hit + repeat_hit
            dram_read_bytes = l2_candidate_bytes - l2_hit_bytes

        self.total_traffic_bytes += dram_read_bytes
        return (l2_hit_bytes, dram_read_bytes, onchip_hit_bytes)


class SectorFootprintTracker:
    """Discrete sector deduplication and amplification tracker for address traces."""

    def __init__(self, sector_bytes: int = 32) -> None:
        _pos_int(sector_bytes, "sector_bytes")
        self.sector_bytes = sector_bytes
        self.total_requests: int = 0
        self.total_requested_sectors: int = 0
        self.useful_bytes: int = 0
        self._seen_sectors: set[int] = set()

    def access_range(self, byte_address: int, size_bytes: int) -> int:
        """Record a contiguous byte-range access and return touched sector count."""
        _nonneg_int(byte_address, "byte_address")
        _nonneg_int(size_bytes, "size_bytes")
        self.total_requests += 1
        if size_bytes == 0:
            return 0
        first_sector = byte_address // self.sector_bytes
        last_sector = (byte_address + size_bytes - 1) // self.sector_bytes
        count = last_sector - first_sector + 1
        self.total_requested_sectors += count
        self.useful_bytes += size_bytes
        for sector_id in range(first_sector, last_sector + 1):
            self._seen_sectors.add(sector_id)
        return count

    def access_blocks(
        self,
        block_indices: Iterable[int],
        block_bytes: int,
        stride_bytes: int | None = None,
        base_address: int = 0,
    ) -> int:
        """Record block-indexed accesses (byte_address = base + idx * stride)."""
        _pos_int(block_bytes, "block_bytes")
        stride = block_bytes if stride_bytes is None else _pos_int(stride_bytes, "stride_bytes")
        _nonneg_int(base_address, "base_address")
        total = 0
        for idx in block_indices:
            _nonneg_int(idx, "block_index")
            total += self.access_range(base_address + idx * stride, block_bytes)
        return total

    @property
    def unique_sectors(self) -> int:
        return len(self._seen_sectors)

    @property
    def deduplicated_sectors(self) -> int:
        return self.total_requested_sectors - self.unique_sectors

    @property
    def issued_sector_bytes(self) -> int:
        return self.total_requested_sectors * self.sector_bytes

    @property
    def unique_sector_bytes(self) -> int:
        return self.unique_sectors * self.sector_bytes

    @property
    def sector_amplification(self) -> float:
        return (self.issued_sector_bytes / self.useful_bytes) if self.useful_bytes > 0 else 1.0


class AddressSetCache:
    """Exact discrete set-associative LRU line cache with per-sector valid masks."""

    def __init__(
        self,
        num_sets: int,
        ways: int,
        line_bytes: int = 128,
        sector_bytes: int = 32,
    ) -> None:
        _pos_int(num_sets, "num_sets")
        _pos_int(ways, "ways")
        _pos_int(line_bytes, "line_bytes")
        _pos_int(sector_bytes, "sector_bytes")
        if line_bytes % sector_bytes != 0:
            raise ValueError("line_bytes must be an integer multiple of sector_bytes")
        self.num_sets = num_sets
        self.ways = ways
        self.line_bytes = line_bytes
        self.sector_bytes = sector_bytes
        self.sectors_per_line = line_bytes // sector_bytes
        self._sets: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(num_sets)]
        self.sector_hits: int = 0
        self.sector_misses: int = 0
        self.line_allocations: int = 0
        self.evictions: int = 0

    def access_sector(self, sector_addr: int) -> bool:
        """Access one sector index; return True on L2 hit, False on sector miss."""
        _nonneg_int(sector_addr, "sector_addr")
        line_addr, sector_offset = divmod(sector_addr, self.sectors_per_line)
        set_idx = line_addr % self.num_sets
        tag = line_addr // self.num_sets
        cache_set = self._sets[set_idx]
        bit = 1 << sector_offset

        mask = cache_set.get(tag)
        if mask is not None:
            cache_set.move_to_end(tag)
            if mask & bit:
                self.sector_hits += 1
                return True
            cache_set[tag] = mask | bit
            self.sector_misses += 1
            return False

        if len(cache_set) >= self.ways:
            cache_set.popitem(last=False)
            self.evictions += 1
        cache_set[tag] = bit
        self.line_allocations += 1
        self.sector_misses += 1
        return False

    def access(self, byte_address: int, size_bytes: int = 32) -> tuple[int, int]:
        """Access a byte range and return (sector_hits, sector_misses)."""
        _nonneg_int(byte_address, "byte_address")
        _nonneg_int(size_bytes, "size_bytes")
        if size_bytes == 0:
            return (0, 0)
        first_sector = byte_address // self.sector_bytes
        last_sector = (byte_address + size_bytes - 1) // self.sector_bytes
        hits = 0
        misses = 0
        for sector_addr in range(first_sector, last_sector + 1):
            if self.access_sector(sector_addr):
                hits += 1
            else:
                misses += 1
        return (hits, misses)

    @property
    def hit_rate(self) -> float:
        total = self.sector_hits + self.sector_misses
        return (self.sector_hits / total) if total > 0 else 0.0

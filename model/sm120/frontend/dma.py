"""Input DMA, request completion and the archived tile publication reference."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from heapq import heappop, heappush

from ._common import require_nonneg_int, require_pos_int
from .prefill import Profile, _check_profile

_STAGING = frozenset((1, 3, 5, 7, 9, 11, 15, 17, 19))
_QUERY = frozenset((-3 % 16, *(i % 16 for i in range(-2, 13, 2))))
_SECTORS = 34


@dataclass
class _Receipt:
    tag: int = -1
    mask: int = 0
    reuse: int | None = 0

    def write(self, tag: int, sector: int) -> None:
        if self.tag != tag or self.mask & (1 << sector):
            raise ValueError("Stale or duplicate sector")
        self.mask |= 1 << sector

    def complete(self, tag: int, sectors: int) -> bool:
        return self.tag == tag and self.mask == (1 << sectors) - 1


@dataclass(frozen=True)
class DmaResult:
    cycles: int
    bubbles: int
    accepted: int
    max_fifo: int
    backpressure: int
    map_sectors: int
    retries: int
    peak_outstanding: int
    first_start: int


def cim_frame_ends(profile: Profile, groups: int, latency: int, credits: int) -> tuple[int, ...]:
    """Four direct-fill slots at fixed latency, before adding selector stops.

    Each of the 34 sectors has a reserved destination. The first can issue on
    the edge after its old group finishes. No port is shared with the reader.
    """
    _check_profile(profile)
    if (not profile.cim or require_pos_int(credits, "credits") != _SECTORS * profile.slots
            or require_nonneg_int(groups, "groups") > profile.max_entries // 16):
        raise ValueError("Invalid direct-fill geometry")
    require_pos_int(latency, "latency")
    ends = [0]
    next_issue = 0
    for g in range(groups):
        released = ends[max(0, g + 1 - profile.slots)]
        next_issue = max(next_issue, released) + _SECTORS
        # Last reply commits at next_issue - 1 + latency.
        ends.append(max(ends[-1], next_issue + latency) + profile.frame_cycles)
    return tuple(ends)


def dma_reference(
    profile: Profile, groups: int, *, latency: int, credits: int, mapped: bool = False,
    issue_interval: int = 1, skew: Mapping[tuple[int, int], int] | None = None,
    retry_edges: Iterable[int] = (), trace: list[tuple[int, str, int, int]] | None = None,
    starts: list[int] | None = None,
) -> DmaResult:
    """Run a single scan from after query preload to the last frame's end.

    The backend accepts one 32 B sector every issue_interval clocks and returns
    at most one per edge, ordered by due time then acceptance. Each sector's
    latency is fixed plus optional skew[(key_group, sector)]. A refused offer
    on a retry edge is retried next clock. Credits and FIFO entries released
    on e become available on e+1. Backpressure counts blocked reply clocks.

    Map lines use two sector credits each and bypass the key FIFO on return.
    Prefetch both halves, reusing a map register after the last corresponding
    key request. This charges map dependencies only, assuming valid addresses
    and no placement effects. Accepted counts key sectors only. First admission
    samples as soon as group zero is ready. Bubbles count later missed frame
    deadlines. Optional trace records (edge, operation, group or line, sector)
    with sector -1 for sampling edges. Optional starts collects admitted frame
    starts B in order. With fixed latency, contiguous keys and no skew, the
    first g groups end at starts[g - 1] + F even when simulated in isolation.
    """
    _check_profile(profile)
    if profile.cim:
        raise ValueError("Use cim_frame_ends for the direct-fill ring")
    if require_nonneg_int(groups, "groups") > 32768 or type(mapped) is not bool:
        raise ValueError("Invalid group count or mapping mode")
    require_pos_int(latency, "latency")
    require_pos_int(credits, "credits")
    require_pos_int(issue_interval, "issue_interval")
    skew = {} if skew is None else skew
    for (group, sector), delay in skew.items():
        if (require_nonneg_int(group, "group") >= groups
                or require_nonneg_int(sector, "sector") >= _SECTORS):
            raise ValueError("Skew refers to a missing sector")
        require_nonneg_int(delay, "delay")
    retries_at = {require_nonneg_int(t, "retry edge") for t in retry_edges}

    frame = profile.rows * profile.heads
    ring = [_Receipt() for _ in range(profile.slots)]
    maps = [_Receipt(), _Receipt()]
    lines = (groups + 15) // 16 if mapped else 0
    # Outstanding entries retain their credits through backend backpressure.
    pending: list[tuple[int, int, bool, int, int]] = []
    fifo: deque[tuple[int, int]] = deque()
    accepted = map_sectors = retries = peak = max_fifo = blocked = 0
    admitted = bubbles = first_start = end = issue_at = 0
    previous = active = False
    check: int | None = None
    now = -1
    while admitted < groups:
        # All eligibility tests use state committed through the preceding edge.
        g, sector = divmod(accepted, _SECTORS)
        line, half = divmod(map_sectors, 2)
        slot = ring[g % profile.slots]
        offer = None
        when = issue_at
        if len(pending) < credits:
            if line < min(lines, g // 16 + 2):
                offer = (True, line, half)
            elif g < groups and (not mapped or maps[g // 16 % 2].complete(g // 16, 2)):
                if sector or slot.reuse is not None:
                    offer = (False, g, sector)
                    when = max(when, slot.reuse or 0)

        # Skip only clocks without a possible sample, issue, return or write.
        events = []
        if check is not None:
            events.append(check)
        if offer:
            events.append(when)
        if pending:
            events.append(pending[0][0])
        if fifo:
            events.append(now + 1)
        if not events:
            raise RuntimeError("DMA has outstanding work but no future event")
        now = max(now + 1, min(events))

        if now == check:
            target = ring[admitted % profile.slots]
            previous, active = active, target.complete(admitted, _SECTORS)
            if trace is not None:
                trace.append((now, "admit" if active else "bubble", admitted, -1))
            if active:
                start = now + 32
                if starts is not None:
                    starts.append(start)
                target.reuse = start - 11
                if admitted == 0:
                    first_start = start
                admitted += 1
                end = start + frame
            else:
                bubbles += 1
            check = now + frame

        if offer and now >= when:
            is_map, tag, part = offer
            if now in retries_at:
                retries += 1
            else:
                if part == 0:
                    dest = maps if is_map else ring
                    dest[tag % len(dest)] = _Receipt(tag, 0, None)
                delay = 0 if is_map else skew.get((tag, part), 0)
                heappush(pending, (now + latency + delay, accepted + map_sectors, *offer))
                peak = max(peak, len(pending))
                map_sectors += int(is_map)
                accepted += int(not is_map)
                issue_at = now + issue_interval
            if trace is not None:
                kind = "retry" if now in retries_at else "issue"
                trace.append((now, "map_" + kind if is_map else kind, tag, part))

        # The decision at B-32 reserves staging. Previous query reads extend
        # through B-4, even across a bubble. New metadata starts at B-3.
        full = len(fifo) == 4
        if fifo:
            phase = 0 if check is None else now - (check - frame)
            query = (previous if phase < 29 else active) and phase % 16 in _QUERY
            if not query and not (active and phase in _STAGING):
                group, part = fifo.popleft()
                dest_slot = ring[group % profile.slots]
                dest_slot.write(group, part)
                if trace is not None:
                    trace.append((now, "write", group, part))
                if group == 0 and dest_slot.complete(0, _SECTORS):
                    check = now + 1

        if pending and pending[0][0] <= now:
            _, _, is_map, tag, part = pending[0]
            if not is_map and full:
                blocked += 1
            else:
                heappop(pending)
                if is_map:
                    maps[tag % 2].write(tag, part)
                else:
                    fifo.append((tag, part))
                    max_fifo = max(max_fifo, len(fifo))
                if trace is not None:
                    trace.append((now, "map_return" if is_map else "return", tag, part))

    if pending or fifo or accepted != _SECTORS * groups or map_sectors != 2 * lines:
        raise RuntimeError("Incomplete DMA drain")
    return DmaResult(end, bubbles, accepted, max_fifo, blocked, map_sectors,
                     retries, peak, first_start)


class RequestJoin:
    """Functional launch reference for one CIM request, including aborts.

    Admit tiles once in ascending order. The set checks for duplicate or
    stale callbacks in the simulator. Hardware reuses launch ownership.
    """

    def __init__(self, tiles: int = 128) -> None:
        self.tiles = require_pos_int(tiles, "tiles")
        self.issued = 0
        self.pending: set[int] = set()
        self.failure: str | None = None
        self.completed = False

    def admit(self, tile: int) -> None:
        if (self.completed or self.failure or self.issued >= self.tiles
                or require_nonneg_int(tile, "tile") != self.issued):
            raise ValueError("Invalid tile admission")
        self.pending.add(tile)
        self.issued += 1

    def retire(self, tile: int, *, drained: bool, visible: bool,
               fault: bool = False, cancel: bool = False) -> None:
        """Include same-edge acceptances in the drain before relinquishing ownership."""
        if require_nonneg_int(tile, "tile") not in self.pending or not drained:
            raise ValueError("Writer missing or still active")
        if not (visible or self.failure or fault or cancel):
            raise ValueError("Output stores still pending")
        self.pending.remove(tile)
        self._abort(fault, cancel)

    def _abort(self, fault: bool, cancel: bool) -> None:
        if fault:
            self.failure = "error"
        elif cancel and not self.failure:
            self.failure = "cancelled"

    def join(self, *, fault: bool = False, cancel: bool = False) -> str | None:
        """Observe fault/cancel before the event commits. Only success permits reads."""
        if self.completed:
            raise ValueError("Request already completed")
        self._abort(fault, cancel)
        if self.pending or (not self.failure and self.issued != self.tiles):
            return None
        self.completed = True
        return self.failure or "success"


class CompletionSlot:
    """Archived tile protocol with monotone 62-bit generations.

    Collapse a successful terminal store's handoff and atomic release into a
    single event. The caller supplies drain, visibility, queue availability,
    terminal acknowledgement and last reader/waiter release. Failures of the
    terminal atomic itself need an independent launch failure outside this model.
    """

    def __init__(self) -> None:
        self.word = 0
        self._generation = 0
        self._earliest = 0
        self._owned = False
        self._status = 0

    def reserve(self, generation: int, edge: int) -> None:
        if not self._generation < require_pos_int(generation, "generation") < 1 << 62:
            raise ValueError("Generation must advance without wrapping")
        if self._owned or require_nonneg_int(edge, "edge") < self._earliest:
            raise ValueError("Slot still owned")
        self._generation, self._earliest = generation, edge
        self._owned, self._status = True, 1

    def try_publish(
        self, generation: int, edge: int, *, drained: bool, visible: bool,
        ready: bool = True, fault: bool = False, cancel: bool = False,
    ) -> int | None:
        """Latch faults while stalled. Return the word only on terminal handoff."""
        if (not self._owned or require_pos_int(generation, "generation") != self._generation
                or self.word >> 2 == generation
                or require_nonneg_int(edge, "edge") < self._earliest):
            raise ValueError("No matching uncommitted generation")
        self._earliest = edge
        if fault:
            self._status = 2
        elif cancel and self._status != 2:
            self._status = 3
        if not ready or not drained or (self._status == 1 and not visible):
            return None
        self.word = generation << 2 | self._status
        return self.word

    def can_read(self, generation: int) -> bool:
        return (self._owned and self._generation == require_pos_int(generation, "generation")
                and self.word == (generation << 2 | 1))

    def retire(self, generation: int, *, writer_ack: int, last_reader: int) -> int:
        """Close the slot and return its first legal reuse edge."""
        if (not self._owned or require_pos_int(generation, "generation") != self._generation
                or self.word >> 2 != generation
                or require_nonneg_int(writer_ack, "writer_ack") < self._earliest
                or require_nonneg_int(last_reader, "last_reader") < self._earliest):
            raise ValueError("Missing publication, retirement or reader release")
        self._owned = False
        self._earliest = max(writer_ack, last_reader) + 1
        return self._earliest

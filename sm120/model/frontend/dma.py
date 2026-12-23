"""Direct-fill key delivery and launch completion for the SRAM-CIM indexer."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Mapping
from typing import NamedTuple

from ._common import require_nonneg_int, require_pos_int
from .prefill import Profile, _check_profile

_SECTORS = 34


def _check_dma(profile: Profile, groups: int, latency: int, credits: int) -> None:
    _check_profile(profile)
    if (require_pos_int(credits, "credits") != _SECTORS * profile.slots
            or require_nonneg_int(groups, "groups") > profile.max_entries // 16):
        raise ValueError("Invalid direct-fill geometry")
    require_pos_int(latency, "latency")


class HalfBurst(NamedTuple):
    """First sector issue, first scale read, first low dot and last high capture."""
    issue: int
    prefetch: int
    low: int
    release: int


def continuous_halves(profile: Profile, groups: int, latency: int, credits: int, *,
                      pauses: Mapping[int, int] | None = None) -> Iterator[HalfBurst]:
    """Paced 17-sector bursts in four banks with two owners each.

    pauses maps completed 16-key groups to stop duration, including drain
    and selection. The first staged key survives a stop. Freeze the burst
    start timer on that very edge. An accepted burst and replies still run.
    """
    _check_dma(profile, groups, latency, credits)
    if not profile.continuous:
        raise ValueError("Half bursts require continuous issue")
    step = profile.heads // 2
    period = 8 * step
    owners = 2 * profile.slots
    pauses = {} if pauses is None else pauses
    if any(type(g) is not int or not 0 < g < groups
           or type(n) is not int or n < owners * period for g, n in pauses.items()):
        raise ValueError("Expected complete selector stops between committed groups")

    # A burst starts ahead of its own reads. Queue stop edges until the
    # burst timer reaches them. A reply on a paused edge still commits.
    stops = deque()
    free = [0] * owners
    issue = next_low = 0
    for h in range(2 * groups):
        while stops and stops[0][0] <= issue:
            issue += stops.popleft()[1]
        issue = max(issue, free[h % owners])
        # Last write at issue+L+16. Read scale, low and high on the
        # three edges before the first low dot, with a one-edge response.
        prefetch = max(issue + latency + _SECTORS // 2, next_low - 3)
        low = prefetch + 3
        if pauses and low != next_low and h:
            raise ValueError("A DMA gap requires live selector replay")
        if h % 2 == 0 and h // 2 in pauses:
            hold = pauses[h // 2]
            stops.append((low, hold))
            low += hold
        release = low + 7 * step
        free[h % owners] = release + 1
        yield HalfBurst(issue, prefetch, low, release)
        issue += period
        next_low = low + period


def cim_frame_ends(profile: Profile, groups: int, latency: int, credits: int) -> tuple[int, ...]:
    """First free edge after each 16-key group, before selector stops."""
    if isinstance(profile, Profile) and profile.continuous:
        # Two half bursts still constitute one indivisible selector group.
        halves = continuous_halves(profile, groups, latency, credits)
        return (0, *(b.low + profile.frame_cycles // 2
                     for h, b in enumerate(halves) if h % 2))

    _check_dma(profile, groups, latency, credits)
    ends = [0]
    next_issue = 0
    for g in range(groups):
        released = ends[max(0, g + 1 - profile.slots)]
        next_issue = max(next_issue, released) + _SECTORS
        # Last reply commits at next_issue - 1 + latency.
        ends.append(max(ends[-1], next_issue + latency) + profile.frame_cycles)
    return tuple(ends)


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

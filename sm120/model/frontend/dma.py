"""Direct-fill key delivery and launch completion for the SRAM-CIM indexer."""

from __future__ import annotations

from collections.abc import Iterator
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


def continuous_halves(profile: Profile, groups: int, latency: int, credits: int) -> Iterator[HalfBurst]:
    """Reference issue schedule for 17-sector bursts in four banks with two owners each."""
    _check_dma(profile, groups, latency, credits)
    step = profile.heads // 2
    period = 8 * step
    owners = 2 * profile.slots
    free = [0] * owners
    issue = next_low = 0
    for h in range(2 * groups):
        issue = max(issue, free[h % owners])
        # Last write at issue+L+16. Read scale, low and high on the
        # three edges before the first low dot, with a one-edge response.
        prefetch = max(issue + latency + _SECTORS // 2, next_low - 3)
        low = prefetch + 3
        release = low + 7 * step
        free[h % owners] = release + 1
        yield HalfBurst(issue, prefetch, low, release)
        issue += period
        next_low = low + period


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

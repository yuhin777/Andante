"""Direct-fill key delivery and launch completion for the SRAM-CIM indexer."""

from __future__ import annotations

from ._common import require_nonneg_int, require_pos_int
from .prefill import Profile, _check_profile

_SECTORS = 34


def cim_frame_ends(profile: Profile, groups: int, latency: int, credits: int) -> tuple[int, ...]:
    """Four direct-fill slots at fixed latency, before adding selector stops.

    Each of the 34 sectors has a reserved destination. The first can issue on
    the edge after its old group finishes. No port is shared with the reader.
    """
    _check_profile(profile)
    if (require_pos_int(credits, "credits") != _SECTORS * profile.slots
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

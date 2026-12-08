"""Integer core-cycle services for exposed work, waves and data transfers."""

from dataclasses import dataclass
from math import ceil, isfinite


def positive(value, name):
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError(f"Expected positive finite {name}")
    return value


def count(n):
    if type(n) is not int or n <= 0:
        raise ValueError("Work units must be positive integers")
    return n


def linear(units, cycles_per_unit):
    """Round each exposed grid once, after multiplying by its activity."""
    return max(1, round(count(units) * positive(cycles_per_unit, "cycles per unit")))


def waves(n, first, subsequent):
    """Clock the first wave separately from the steady-state increment."""
    return count(first) + (count(n) - 1) * count(subsequent)


def transfer(traffic_bytes, mhz, gbs):
    """Charge a whole number of cycles to complete the transfer at decimal GB/s."""
    return ceil(count(traffic_bytes) * positive(mhz, "MHz") / (1000 * positive(gbs, "GB/s")))


@dataclass(frozen=True)
class Interval:
    start: int
    end: int

    @property
    def cycles(self):
        return self.end - self.start


class Schedule:
    """Place already costed stages in issue order, with explicit dependencies.

    Each lane is serial. A stage starts after its lane and all supplied
    predecessors complete. Concurrent lanes must already account for any
    contention, for example through a separate finite-resource replay.
    """

    def __init__(self):
        self._tails = {}

    def place(self, cycles, *, lane="default", after=()):
        start = max(self._tails.get(lane, 0), max((p.end for p in after), default=0))
        end = start + count(cycles)
        self._tails[lane] = end
        return Interval(start, end)

    @property
    def complete(self):
        return max(self._tails.values(), default=0)

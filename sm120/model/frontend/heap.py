"""Ordered streaming selector for the experimental SM120 model.

All times label rising edges. A FIFO entry still occupies its credit on its
pop edge. A reset immediately before edge zero starts the parallel clear.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ._common import require_nonneg_int, require_pos_int

ROWS = 8
DEPTH = 16
ID_MASK = (1 << 20) - 1


@dataclass(frozen=True)
class Config:
    heads: int
    k: int

    def __post_init__(self):
        if type(self.heads) is not int or self.heads not in (8, 16, 32, 64):
            raise ValueError("Expected 8, 16, 32 or 64 logical heads")
        if type(self.k) is not int or self.k not in (512, 2048):
            raise ValueError("Expected K512 or K2048")

    @property
    def period(self) -> int:
        return max(32, self.heads) // 2

    @property
    def levels(self) -> int:
        return self.k.bit_length() - 1

    @property
    def clear(self) -> int:
        # Eight rows, last level contains K/2 entries in sibling pairs.
        return 2 * self.k

    @property
    def storage_bits(self) -> dict[str, int]:
        # Logical array payloads, including register roots and digit counters.
        return dict(query=8 * 64 * 512, metadata=8 * 64 * 64, keys=4 * 34 * 256,
                    heap=ROWS * self.k * 52, fifo=DEPTH * 55, scratch=self.k * 20,
                    histograms=4 * 32 * 12)


def order_cycles(k: int, live: int) -> int:
    """Command through first output read, excluding the output itself."""
    return k + 2 if not live else 3 * k + 6 * live + 130


def _order(row: list[int], scratch: list[int]) -> tuple[int, ...]:
    """Destructively reuse a drained row. Zero is empty only on pass zero."""
    hist = [[0] * 32 for _ in range(4)]
    for word in row:
        if word:
            for digit, counts in enumerate(hist):
                counts[(word >> (5 * digit)) & 31] += 1
    live = sum(hist[0])
    src, dst = row, scratch
    for digit, offsets in enumerate(hist):
        total = 0
        for pos, count in enumerate(offsets):
            offsets[pos], total = total, total + count
        for j in range(live if digit else len(row)):
            if not digit and not src[j]:
                continue
            token = src[j] & ID_MASK
            index = (token >> (5 * digit)) & 31
            dst[offsets[index]] = token
            offsets[index] += 1
        src, dst = dst, src
    return tuple(row[:live]) + (-1,) * (len(row) - live)


@dataclass(frozen=True)
class Dispatch:
    # The root is a register. The first SRAM level has only one child.
    push: int
    pop: int
    accepted: bool


class IssueQueue:
    """One 1RW port per level. Each issue reserves an alternating read phase.

    Functional updates retire in stream order. For issue t, level i reads
    at t+2i-1 and writes at t+2i+2 (leaf t+2i). A same-row successor at
    t+4 therefore reads after commit. Different rows cannot alias. Rejections
    occupy an issue slot but reserve no RAM access.
    """
    def __init__(self, config: Config):
        self.config = config
        self._reuse = [0] * ROWS
        self._pops: deque[int] = deque()
        self._last = -1
        self._next = config.clear
        self._busy_through = config.clear - 1
        self._closed = False
        self.accepted = self.peak = self.reserved = 0

    def schedule(self, edge: int, row: int, update: Callable[[], bool]) -> Dispatch:
        if (type(row) is not int or not 0 <= row < ROWS or type(edge) is not int
                or self._closed or edge < self.config.clear or edge <= self._last):
            raise ValueError("Score arrived outside the single-lane scan")
        while self._pops and self._pops[0] < edge:
            self._pops.popleft()
        if len(self._pops) == DEPTH:
            raise BufferError("Score source exceeded the 16-entry FIFO contract")
        # The first possible pop follows write, synchronous read, then issue.
        pop = (max(edge + 2, self._next, self._reuse[row]) + 1) & ~1
        self._pops.append(pop)
        self.reserved = max(self.reserved, len(self._pops))
        self.peak = max(self.peak, len(self._pops) - (self._pops[0] == edge))
        self._last, self._next = edge, pop + 2
        accepted = update()
        if accepted:
            self._reuse[row] = pop + 4
            self._busy_through = pop + 2 * self.config.levels
            self.accepted += 1
        return Dispatch(edge, pop, accepted)

    def order_start(self, finish: int) -> int:
        if type(finish) is not int or self._closed or finish < self._last:
            raise ValueError("Invalid selector close")
        self._closed = True
        return max(finish, self._busy_through, self._next - 2) + 2


class SharedHeap(IssueQueue):
    def __init__(self, config: Config):
        super().__init__(config)
        self._rows = [[0] * config.k for _ in range(ROWS)]
        self.count = [0] * ROWS
        self.reads = [0] * config.levels
        self.writes = [0] * config.levels

    def _insert(self, heap: list[int], value: int) -> bool:
        if value <= heap[0]:
            return False
        parent = 0
        for level in range(self.config.levels):
            child = 2 * parent if parent else 1
            self.reads[level] += 1
            if parent and heap[child + 1] < heap[child]:
                child += 1
            if value <= heap[child]:
                break
            self.writes[level] += 1
            heap[parent] = heap[child]
            parent = child
        heap[parent] = value
        return True

    def push(self, edge: int, row: int, token: int, rank: int) -> Dispatch:
        if (type(row) is not int or type(token) is not int or type(rank) is not int
                or not 0 <= row < ROWS or token != self.count[row] or token > ID_MASK
                or not 0x00800000 <= rank <= 0xff7fffff or rank == 0x7fffffff):
            raise ValueError("Expected chronological eligible IDs and canonical finite ranks")
        result = self.schedule(edge, row, lambda: self._insert(self._rows[row], (rank << 20) | token))
        self.count[row] += 1
        return result

    def close(self, finish: int, rows: int) -> tuple[int, tuple[tuple[int, ...], ...]]:
        """Return first sorter command and the sequential output stream."""
        if type(rows) is not int or not 1 <= rows <= ROWS or any(self.count[rows:]):
            raise ValueError("Invalid row count")
        start = self.order_start(finish)
        scratch = [0] * self.config.k
        return start, tuple(_order(self._rows[r], scratch) for r in range(rows))


@dataclass(frozen=True)
class Publication:
    order: int
    send: int
    blocked: int
    handoff: int
    visible: int
    reusable: int
    windows: tuple[tuple[int, int], ...]


def publish(config: Config, bounds: Sequence[int], start: int, ack: int,
            wait: Callable[[int, int], int] | None = None) -> Publication:
    """Schedule each row's sort, K read/send pairs and output stalls.

    wait(r, j) supplies the number of edges for which send j is held.
    Missing physical rows consume internal slots but issue no stores.
    Windows include the read edge and exclude the first free edge.
    """
    if (not 1 <= len(bounds) <= ROWS
            or any(require_nonneg_int(n, "bound") > ID_MASK + 1 for n in bounds)):
        raise ValueError("Expected one to eight legal row bounds")
    require_pos_int(ack, "ack")
    k = config.k
    edge = require_nonneg_int(start, "order start")
    windows = []
    order = blocked = 0
    for row in range(ROWS):
        n = min(k, bounds[row]) if row < len(bounds) else 0
        sort = order_cycles(k, n)
        order += sort
        first = edge + sort
        stall = 0
        if row < len(bounds):
            if wait is not None:
                stall = sum(require_nonneg_int(wait(row, j), "writer wait") for j in range(k))
            windows.append((first, first + 2 * k + stall))
        blocked += stall
        edge = first + 2 * k + stall + 1
    visible = windows[-1][1] + ack
    # Site completion is registered one edge beyond the final output window.
    return Publication(order, ROWS * 2 * k, blocked, ROWS, visible,
                       max(edge, visible), tuple(windows))

"""Opt-in shared-heap service for prepared SM120 prefill.

Use replay_packed for numerical checks, replay to feed score/rank streams,
and tiles to price an entire request without materializing the score matrix.
All per-tile timestamps include launch. A duration ends at the first free edge.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from math import isfinite

from .frontend._common import require_nonneg_int
from .frontend.heap import ROWS, Config, IssueQueue, Publication, SharedHeap, publish
from .frontend.heap_dma import Service, Supply, fixed, irregular
from .frontend.mxfp4 import score
from .frontend.prefill import MAX_PREFIX, Profile, _rank, visible
from .prefill import LENGTHS, ROWS as REQUEST_ROWS, Board, Grid, preload


@dataclass(frozen=True)
class Scan:
    groups: int
    query_bytes: int
    launch: int
    clear: int
    preload: int
    startup: int
    supply_wait: int
    scoring: int
    tail: int
    read_retries: int

    @property
    def key_bytes(self) -> int:
        return 1088 * self.groups

    @property
    def body(self) -> int:
        return (self.launch + max(self.clear, self.preload) + self.startup
                + self.scoring + self.supply_wait)

    @property
    def finish(self) -> int:
        return self.body + self.tail - 1


@dataclass(frozen=True)
class Timing:
    scan: Scan
    drain: int
    output_bytes: int
    publication: Publication

    @property
    def retirement(self) -> int:
        return self.publication.reusable - self.scan.body


@dataclass(frozen=True)
class Replay:
    ids: tuple[tuple[int, ...], ...]
    timing: Timing
    candidates: int
    accepted: int
    fifo_peak: int
    fifo_credits: int
    reads: tuple[int, ...]
    writes: tuple[int, ...]


def _scan(config: Config, bounds: Sequence[int], board: Board,
          dma: Service | None) -> tuple[Scan, Supply]:
    if not 1 <= len(bounds) <= ROWS or board.credits != 136:
        raise ValueError("Expected one to eight rows and 136 direct-fill credits")
    if any(require_nonneg_int(n, "bound") > MAX_PREFIX for n in bounds):
        raise ValueError("A logical ID must fit in 20 bits")
    step = config.period
    groups = (max(bounds) + 15) // 16
    size = sum(n > 0 for n in bounds) * step * 2 * 72
    latency = board.dram_cycles
    q = preload(size // 32, latency, board.credits) if size else 0
    supply = fixed(step, latency) if dma is None else irregular(groups, step, dma)
    slots = 16 * groups
    startup = wait = tail = 0
    if slots:
        startup = 1 + supply.first  # One command edge before K issue.
        wait = supply.low(slots - 1) - supply.first - (slots - 1) * step
        tail = Profile("heap", 2 * step, config.k, continuous=True).tail_cycles
    return Scan(groups, size, board.launch, config.clear, q, startup, wait,
                slots * step, tail, supply.retries), supply


def _offers(config: Config, bounds: Sequence[int], scan: Scan, supply: Supply,
            first: int = 0) -> Iterator[tuple[int, int, int]]:
    """Times relative to the start of clear, with the original row bubbles."""
    p = Profile("heap", 2 * config.period, config.k, continuous=True)
    start = max(scan.preload, scan.clear) + 1
    slots = scan.groups * 16
    for key in range(first, slots):
        low = supply.low(key)
        gap = supply.low(key + 1) - low - config.period if key + 1 < slots else None
        last = start + low + config.period - 1 + p.score_tail(gap)
        for r, end in enumerate(bounds):
            if key < end:
                yield last - 7 + r, r, key


def _timing(config: Config, bounds: Sequence[int], board: Board, scan: Scan,
            order_start: int, wait: Callable[[int, int], int] | None = None) -> Timing:
    start = board.launch + order_start
    pub = publish(config, bounds, start, board.dram_cycles, wait)
    return Timing(scan, start - scan.body - scan.tail, 4 * config.k * len(bounds), pub)


def replay(config: Config, bounds: Sequence[int], board: Board,
           value: Callable[[int, int], float | int], *, ranks: bool = False,
           dma: Service | None = None, wait: Callable[[int, int], int] | None = None) -> Replay:
    """Evaluate one tile. value(row, id) is called only for eligible candidates.

    ranks=True accepts canonical unsigned binary32 ranks. Otherwise the
    values are rounded to FP32 before selection. A FIFO credit violation
    raises BufferError at the offending offer. No stop is silently inserted.
    """
    if type(ranks) is not bool:
        raise ValueError("Expected a boolean rank input control")
    scan, supply = _scan(config, bounds, board, dma)
    heap = SharedHeap(config)
    for edge, row, key in _offers(config, bounds, scan, supply):
        x = value(row, key)
        heap.push(edge, row, key, x if ranks else _rank(x))
    order, ids = heap.close(scan.finish - board.launch, len(bounds))
    timing = _timing(config, bounds, board, scan, order, wait)
    return Replay(ids, timing, sum(heap.count), heap.accepted, heap.peak, heap.reserved,
                  tuple(heap.reads), tuple(heap.writes))


def replay_packed(config: Config, bounds: Sequence[int], board: Board,
                  q: Sequence[Sequence[bytes]], weights: Sequence[Sequence[float]],
                  keys: Sequence[bytes], *, banked: bool = False,
                  dma: Service | None = None,
                  wait: Callable[[int, int], int] | None = None) -> Replay:
    """Broadcast each valid K to resident queries with one signed weight per head."""
    if (type(banked) is not bool or not bounds or len(keys) < max(bounds)
            or len(q) != len(bounds) or len(weights) != len(q)
            or any(len(x) != config.heads for rows in (q, weights) for x in rows)):
        raise ValueError("Invalid packed tile dimensions or scorer mode")

    def read(row: int, key: int) -> float:
        return score(q[row], weights[row], keys[key], banked=banked)

    return replay(config, bounds, board, read, dma=dma, wait=wait)


def estimate(config: Config, bounds: Sequence[int], board: Board) -> Timing:
    """Fixed supply, no output stalls and worst-case final drain.

    The last 16 keys have uniform low spacing P. Before the last key, a
    complete burst takes 16 issue clocks, at most P. The preceding group's
    final score is no later than with a zero gap ending at this group's first
    low. Its final pop therefore cannot delay the first burst here. Each
    nonempty row is a prefix. Modeling every eligible update in this group
    as accepted gives a tight bound, attained by increasing or tied scores.
    """
    scan, supply = _scan(config, bounds, board, None)
    queue = IssueQueue(config)
    first = max(0, 16 * (scan.groups - 1))
    for edge, row, _ in _offers(config, bounds, scan, supply, first):
        queue.schedule(edge, row, lambda: True)
    order = queue.order_start(scan.finish - board.launch)
    return _timing(config, bounds, board, scan, order)


def tiles(profile: Profile, length: int, board: Board, main_l2_bytes: float,
          *, logical_heads: int | None = None) -> tuple[list[tuple], Grid]:
    """Build V10 full-row records with physical Main bytes for the whole request."""
    if (type(length) is not int or length not in LENGTHS or not profile.continuous
            or type(main_l2_bytes) not in (int, float)
            or not isfinite(main_l2_bytes) or main_l2_bytes <= 0):
        raise ValueError("Expected a continuous prepared request and positive Main bytes")
    return _records(profile, length, board, main_l2_bytes, logical_heads)


def trace_tiles(profile: Profile, length: int, board: Board) -> tuple[list[tuple], Grid]:
    """Build heap inputs for V11. The trace supplies Main bytes at setup."""
    if type(length) is not int or length not in LENGTHS or not profile.continuous:
        raise ValueError("Expected a continuous prepared request")
    return _records(profile, length, board, 0, None)


def _records(profile: Profile, length: int, board: Board, main_l2_bytes: float,
             logical_heads: int | None) -> tuple[list[tuple], Grid]:
    config = Config(profile.heads if logical_heads is None else logical_heads, profile.k)
    if 2 * config.period != profile.heads:
        raise ValueError("The profile must charge the padded physical head count")
    count = REQUEST_ROWS // ROWS
    records = []
    for n in range(length - REQUEST_ROWS + 1, length + 1, ROWS):
        bounds = [visible(profile, x, x // 4 if profile.name == "csa" else None)
                  for x in range(n, n + ROWS)]
        if min(bounds) < config.k:
            raise ValueError("V10 requires eight full shortlists")
        t = estimate(config, bounds, board)
        records.append((t.scan.body, t.retirement, t.scan.query_bytes + t.scan.key_bytes,
                        main_l2_bytes / count))
    grid = Grid(4 * ROWS * profile.k, board.dram_cycles, query_bytes=ROWS * profile.heads * 72,
                per_source=True, heap=True)
    return records, grid

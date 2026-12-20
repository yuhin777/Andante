"""Prepared MXFP4 prefill for the digital SRAM-CIM indexer.

Selection starts at the ordered scorer's FP32 outputs. Native K64 arithmetic,
page placement and attention remain independent checks.
"""

from __future__ import annotations

from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from heapq import heappush, heapreplace
from math import isfinite
import struct

from ._common import require_nonneg_int

# Original tokens. The last legal token ID fits in 20 bits, the bound needs 21.
MAX_PREFIX = 1 << 20
WATERMARK = 480
TAIL = 48


@dataclass(frozen=True)
class Profile:
    name: str
    heads: int
    k: int
    rows: int = 8
    slots: int = 4
    continuous: bool = False

    @property
    def max_entries(self) -> int:
        return MAX_PREFIX // 4 if self.k == 512 else MAX_PREFIX

    @property
    def frame_cycles(self) -> int:
        # The staggered planes hide the three K reads under the preceding key.
        return 16 * (self.heads // 2 + (0 if self.continuous else 4))

    def score_tail(self, gap: int | None = None) -> int:
        """Clocks from last low issue to row 7. No follower means a drain.

        The last lane ADD issues at +29. Relative to the following edge s,
        the next key occupies ADD slots [gap + 4, gap + P). The final sum
        takes the first free slot from s+8. Its rows transfer 4..11 later.
        """
        if gap is not None:
            require_nonneg_int(gap, "gap")
        if not self.continuous:
            return TAIL
        total = 8 if gap is None or gap >= 5 else self.heads // 2 + gap
        return 30 + total + 11

    @property
    def tail_cycles(self) -> int:
        return self.score_tail()

    @property
    def pending(self) -> int:
        # The registered stop samples only earlier appends. All eight rows
        # have the same count at a consecutive 16-key launch boundary.
        spacing = self.frame_cycles // 16
        return (self.score_tail(0) + spacing - 1) // spacing


CIM_PROFILES = {
    p.name: p for p in (
        Profile("csa", 64, 512),
        Profile("glm", 32, 512),
        Profile("ernie", 64, 2048),
        Profile("kimi", 32, 2048),
        Profile("mistral", 32, 2048),
        Profile("ax", 64, 2048),
        Profile("dots_bf", 64, 2048),
    )
}
CONTINUOUS_PROFILES = {name: replace(p, continuous=True) for name, p in CIM_PROFILES.items()}


def _check_profile(profile: Profile) -> None:
    if isinstance(profile, Profile) and type(profile.continuous) is bool:
        profiles = CONTINUOUS_PROFILES if profile.continuous else CIM_PROFILES
        if profiles.get(profile.name) == profile:
            return
    raise ValueError(f"Unsupported prefill profile {profile!r}")


def _check_prefix(n: int) -> None:
    if require_nonneg_int(n, "prefix") > MAX_PREFIX:
        raise ValueError(f"Prefix exceeds {MAX_PREFIX} entries")


def visible(profile: Profile, n: int, prepared_entries: int | None = None) -> int:
    """Exclusive index bound for n visible original tokens, including the query."""
    _check_profile(profile)
    _check_prefix(n)
    if profile.name == "csa":
        return min(require_nonneg_int(prepared_entries, "prepared_entries"), n // 4)
    if prepared_entries is not None:
        raise ValueError("Only CSA accepts prepared_entries")
    if profile.name == "glm":
        return n // 4
    if profile.name == "ernie":
        return max(n - 128, 0)
    return n


def mapped_ids(
    profile: Profile, n: int, ids: Sequence[int], prepared_entries: int | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate k output words and return logical (selected, separate local) lists.

    CSA selected IDs address compressed vectors. All other lists address original
    tokens. GLM includes its visible tail in the expanded list.
    """
    bound = visible(profile, n, prepared_entries)
    if len(ids) != profile.k:
        raise ValueError(f"Expected {profile.k} ID words, got {len(ids)}")
    count = min(profile.k, bound)
    previous = -1
    for i, item in enumerate(ids):
        if type(item) is not int:
            raise ValueError(f"Non-integer ID at {i}")
        if i < count:
            if not previous < item < bound:
                raise ValueError(f"Unordered or out-of-range ID {item} at {i}")
            previous = item
        elif item != -1:
            raise ValueError(f"Expected -1 padding at {i}")

    selected = tuple(ids[:count])
    if profile.name == "glm":
        expanded = tuple(4 * group + i for group in selected for i in range(4))
        return expanded + tuple(range(4 * bound, n)), ()
    if profile.name in ("csa", "ernie"):
        return selected, tuple(range(max(n - 128, 0), n))
    return selected, ()


def _rank(score: float) -> int:
    """Order finite binary32 values as unsigned integers, folding both zeros."""
    if type(score) not in (int, float):
        raise ValueError("Expected a numeric score")
    try:
        bits, = struct.unpack("<I", struct.pack("<f", score))
    except (OverflowError, struct.error) as exc:
        raise ValueError("Score outside FP32 range") from exc
    if (bits & 0x7F800000) == 0x7F800000:
        raise ValueError("Nonfinite score on an eligible candidate")
    if bits == 0x80000000:
        bits = 0
    return bits ^ (0xFFFFFFFF if bits >> 31 else 0x80000000)


def _merge(pairs: list[tuple[int, int]], k: int) -> list[tuple[int, int]]:
    """Resolve one rank bit per pass, then compact in ascending ID order."""
    tied = pairs
    need = k
    for shift in range(31, -1, -1):
        zeros, ones = [], []
        for pair in tied:
            (ones if (pair[0] >> shift) & 1 else zeros).append(pair)
        if len(ones) >= need:
            tied = ones
        else:
            need -= len(ones)
            tied = zeros
    # Larger IDs win cutoff ties. The candidate stream is already ID ordered.
    cutoff = tied[-need]
    return [pair for pair in pairs if pair >= cutoff]


def shortlist(profile: Profile, scores: Iterable[float]) -> tuple[tuple[int, ...], int]:
    """Exact single live row. Other rows can change merge timing but never the winners."""
    _check_profile(profile)
    k = profile.k
    records: list[tuple[int, int]] = []
    cutoff = 0xFFFFFFFF
    extra = 0
    pending = profile.pending
    stop = False
    for i, score in enumerate(scores):
        if i >= profile.max_entries:
            raise ValueError("Too many eligible scores")
        rank = _rank(score)
        if i < k or rank >= cutoff:
            records.append((rank, i))
            if i < k:
                cutoff = min(cutoff, rank)
            else:
                extra += 1
        if (i + 1 + pending) % 16 == 0:
            stop = len(records) >= k + WATERMARK
        if (i + 1) % 16 == 0 and stop:
            records = _merge(records, k)
            cutoff = min(pair[0] for pair in records)
            stop = False
    if len(records) > k:
        records = _merge(records, k)
    ids = tuple(i for _, i in records)
    return ids + (-1,) * (k - len(ids)), extra


@dataclass(frozen=True)
class GroupTrace:
    """Actual excesses above k at each merge, plus one final excess per row."""
    pauses: int
    merged: tuple[int, ...]
    tails: tuple[int, ...]

    @property
    def appends(self) -> int:
        return sum(self.merged) + sum(self.tails)


def group_traces(profile: Profile, scores: Sequence[Sequence[float]] | None,
                 frontiers: Sequence[Sequence[int]], *,
                 pauses_at: list[tuple[int, tuple[int, ...]]] | None = None,
                 drain_before_launch: bool = False) -> list[GroupTrace]:
    """Replay shared prefixes once for a series of increasing E7 frontiers.

    Each tile has the same score streams up to its last 16-key group.
    A heap gives the exact threshold only when the hardware samples it.
    With scores=None every candidate qualifies, including cutoff ties.
    Optionally record each pause as (groups issued, merged row excesses).
    drain_before_launch exposes every prior append to the watermark test.
    It changes sampling only and assigns no duration to such a wait.
    """
    _check_profile(profile)
    if not frontiers:
        raise ValueError("Expected nonempty CIM frontiers")
    k, rows = profile.k, len(frontiers[0])
    if not 1 <= rows <= profile.rows or (scores is not None and len(scores) != rows):
        raise ValueError("Incomplete score streams")
    if scores is not None:
        # The rank unit sees binary32. Round host doubles before comparing
        # a candidate to the current cutoff, including newly created ties.
        scores = [s if isinstance(s, array) and s.typecode == "f" else array("f", s)
                  for s in scores]
        if any(not all(map(isfinite, row)) for row in scores):
            raise ValueError("Nonfinite replay")
    pending = 0 if drain_before_launch else profile.pending
    best = [[] for _ in range(rows)]
    cutoff = [float("-inf")] * rows
    excess = [0] * rows
    merged = []
    cursor = issued = pauses = 0

    def advance(end):
        nonlocal cursor
        for r in range(rows):
            if scores is None:
                excess[r] += max(0, end - max(cursor, k))
                continue
            heap = best[r]
            for i in range(cursor, end):
                x = scores[r][i]
                if i < k:
                    heappush(heap, x)
                    if i + 1 == k:
                        cutoff[r] = heap[0]
                elif x >= cutoff[r]:
                    excess[r] += 1
                    if x > heap[0]:
                        heapreplace(heap, x)
        cursor = end

    result = []
    for bounds in frontiers:
        if len(bounds) != rows:
            raise ValueError("Inconsistent tile width")
        for r, v in enumerate(bounds):
            if (type(v) is not int or not k <= v <= profile.max_entries
                    or (scores is not None and v > len(scores[r]))):
                raise ValueError("Expected a seeded, covered score prefix")
        before_last = (max(bounds) - 1) // 16 * 16
        if not issued <= before_last <= min(bounds):
            raise ValueError("Expected ordered frontiers sharing full earlier groups")
        while issued < before_last:
            issued += 16
            advance(issued - pending)
            if max(excess) < WATERMARK:
                continue
            # Suppress the next group only. Finish every outstanding row,
            # including rows that reach the watermark during this drain.
            advance(issued)
            pauses += 1
            if pauses_at is not None:
                pauses_at.append((issued // 16, tuple(n for n in excess if n >= WATERMARK)))
            for r in range(rows):
                if excess[r] >= WATERMARK:
                    merged.append(excess[r])
                    excess[r] = 0
                    if scores is not None:
                        cutoff[r] = best[r][0]
        # The final group always drains directly to end. Snapshot the
        # remaining inputs without committing them to the next frontier.
        tails = []
        for r, v in enumerate(bounds):
            lo = max(k, cursor)
            if scores is None:
                hits = v - lo
            else:
                seed = cutoff[r] if cursor >= k else min(scores[r][:k])
                hits = sum(x >= seed for x in scores[r][lo:v])
            tails.append(excess[r] + hits)
        result.append(GroupTrace(pauses, tuple(merged), tuple(tails)))
    return result


@dataclass(frozen=True)
class Service:
    groups: int
    frame_cycles: int
    regular_merges: int
    final_merges: int
    drain_cycles: int
    query_bytes: int
    output_bytes: int
    stall_cycles: int = 0


def _shortlist_cycles(size: int, split_ii: int | None) -> int:
    if split_ii is None:
        # Scalar timing control with the same records and post-seed admissions.
        return 8 * (size + 1 + 16) + 2 * size
    groups = (size + 31) // 32
    # Last issue, two return edges and one branch decision per rank bit.
    return 32 * ((groups - 1) * split_ii + 4) + 2 * size


def pause_cycles(profile: Profile, merged: Sequence[int], *, pauses: int = 1,
                 split_ii: int | None = 1) -> int:
    """One tail, handshake and row check sequence per pause, plus all merges."""
    return pauses * (profile.tail_cycles + 1 + profile.rows) + sum(
        _shortlist_cycles(profile.k + n, split_ii) for n in merged)


def service(profile: Profile, bounds: Sequence[int], *, trace: GroupTrace,
            split_ii: int | None = 1) -> Service:
    """Count one tile with a single selector shared by all rows.

    The caller charges startup, final score tail, export and store visibility.
    split_ii sets the spacing between record-array group issues. None applies
    the scalar timing control to the same group trace.
    """
    _check_profile(profile)
    if not 1 <= len(bounds) <= profile.rows:
        raise ValueError(f"Expected 1 through {profile.rows} valid rows")
    if split_ii is not None and (type(split_ii) is not int or split_ii < 1):
        raise ValueError("Expected positive split spacing")
    for bound in bounds:
        _check_prefix(bound)
        if bound > profile.max_entries:
            raise ValueError("Index bound exceeds the hardware ID space")
    groups = (max(bounds) + 15) // 16
    limit = WATERMARK - 1 + 16 + profile.pending
    available = [max(0, v - profile.k) for v in bounds]
    if (not isinstance(trace, GroupTrace)
            or require_nonneg_int(trace.pauses, "pauses") >= max(groups, 1)
            or len(trace.tails) != len(bounds)
            or not trace.pauses <= len(trace.merged) <= len(bounds) * trace.pauses
            or any(type(n) is not int or not WATERMARK <= n <= limit for n in trace.merged)
            or any(type(n) is not int or not 0 <= n <= min(limit, a)
                   for n, a in zip(trace.tails, available))
            or trace.appends > sum(available)):
        raise ValueError("Invalid group trace")

    stalls = pause_cycles(profile, trace.merged, pauses=trace.pauses, split_ii=split_ii)
    drain = sum(_shortlist_cycles(profile.k + n, split_ii) for n in trace.tails if n)
    return Service(
        groups=groups,
        frame_cycles=profile.frame_cycles,
        stall_cycles=stalls,
        regular_merges=len(trace.merged),
        final_merges=sum(n > 0 for n in trace.tails),
        drain_cycles=drain,
        query_bytes=sum(v > 0 for v in bounds) * (profile.heads // 16) * 1152,
        output_bytes=len(bounds) * profile.k * 4,
    )

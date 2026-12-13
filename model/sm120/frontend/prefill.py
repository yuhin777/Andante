"""Prepared MXFP4 prefill for the digital Q array and the archived PR #56 control.

Selection starts at the ordered scorer's FP32 outputs. Native K64 arithmetic,
page placement and attention remain independent checks.
"""

from __future__ import annotations

from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from heapq import heappush, heapreplace
from math import isfinite
import struct

from ._common import require_nonneg_int

_MAX_PREFIX = 524288
_RUN = 768
SLACK = 512
WATERMARK = 480
TAIL = 48


@dataclass(frozen=True)
class Profile:
    name: str
    heads: int
    k: int
    rows: int
    slots: int
    cim: bool = False

    @property
    def max_entries(self) -> int:
        return _MAX_PREFIX // 4 if self.cim and self.k == 512 else _MAX_PREFIX

    @property
    def frame_cycles(self) -> int:
        # Four serial key-load edges precede each sweep over head pairs.
        return 16 * (4 + self.heads // 2) if self.cim else self.rows * self.heads


PROFILES = {
    p.name: p for p in (
        Profile("csa", 64, 512, 8, 10),
        Profile("glm", 32, 512, 8, 26),
        Profile("ernie", 64, 2048, 4, 26),
        Profile("kimi", 32, 2048, 4, 34),
        Profile("mistral", 32, 2048, 4, 34),
    )
}


CIM_PROFILES = {
    p.name: Profile(p.name, p.heads, p.k, 8, 4, cim=True) for p in PROFILES.values()
}


def _check_profile(profile: Profile) -> None:
    if not isinstance(profile, Profile) or not any(
        family.get(profile.name) == profile for family in (PROFILES, CIM_PROFILES)
    ):
        raise ValueError(f"Unsupported prefill profile {profile!r}")


def _check_prefix(n: int) -> None:
    if require_nonneg_int(n, "prefix") > _MAX_PREFIX:
        raise ValueError(f"Prefix exceeds {_MAX_PREFIX} entries")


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


def _first_run(profile: Profile, row: int) -> int:
    return _RUN - row * (_RUN // profile.rows)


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


def _merge(pairs: list[tuple[int, int]], k: int, digit_bits: int = 4) -> list[tuple[int, int]]:
    """Find the kth largest rank by radix and compact in ascending ID order."""
    tied = pairs
    need = k
    radix = 1 << digit_bits
    for shift in range(32 - digit_bits, -1, -digit_bits):
        bins: list[list[tuple[int, int]]] = [[] for _ in range(radix)]
        for pair in tied:
            bins[(pair[0] >> shift) & (radix - 1)].append(pair)
        for bucket in reversed(bins):
            if len(bucket) >= need:
                tied = bucket
                break
            need -= len(bucket)
    # Larger IDs win cutoff ties. The candidate stream is already ID ordered.
    cutoff = tied[-need]
    return [pair for pair in pairs if pair >= cutoff]


def _pending(profile: Profile) -> int:
    # Last pair to row 0..7 is 41..48 edges. The stop decision uses only
    # appends strictly before this edge, including no same-edge bypass.
    spacing = profile.frame_cycles // 16
    return (TAIL + spacing - 1) // spacing


def shortlist(profile: Profile, scores: Iterable[float]) -> tuple[tuple[int, ...], int]:
    """Exact single live row. Other rows can change merge timing but never the winners."""
    _check_profile(profile)
    if not profile.cim:
        raise ValueError("Shortlist requires a CIM profile")
    k = profile.k
    records: list[tuple[int, int]] = []
    cutoff = 0xFFFFFFFF
    extra = 0
    pending = _pending(profile)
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
            records = _merge(records, k, digit_bits=1)
            cutoff = min(pair[0] for pair in records)
            stop = False
    if len(records) > k:
        records = _merge(records, k, digit_bits=1)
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
                 frontiers: Sequence[Sequence[int]]) -> list[GroupTrace]:
    """Replay shared prefixes once for a series of increasing E7 frontiers.

    Each tile has the same score streams up to its last 16-key group.
    A heap gives the exact threshold only when the hardware samples it.
    With scores=None every candidate qualifies, including cutoff ties.
    """
    _check_profile(profile)
    if not profile.cim or not frontiers:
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
    pending = _pending(profile)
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


def select_ids(profile: Profile, scores: Iterable[float], row: int = 0) -> tuple[int, ...]:
    """Select from the eligible scores in ID order, using row's slot within the tile."""
    _check_profile(profile)
    if require_nonneg_int(row, "row") >= profile.rows:
        raise ValueError("Row outside the hardware tile")
    if profile.cim:
        return shortlist(profile, scores)[0]
    capacity = _first_run(profile, row)
    winners: list[tuple[int, int]] = []
    run: list[tuple[int, int]] = []
    for i, score in enumerate(scores):
        if i >= _MAX_PREFIX:
            raise ValueError("Too many eligible scores")
        pair = (_rank(score), i)
        if i < profile.k:
            winners.append(pair)
        else:
            if len(run) == capacity:
                winners = _merge(winners + run, profile.k)
                run = []
                capacity = _RUN
            run.append(pair)
    if run:
        winners = _merge(winners + run, profile.k)
    return tuple(i for _, i in winners) + (-1,) * (profile.k - len(winners))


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


def _merge_edges(k: int, length: int) -> int:
    lines = k // 32 + (length + 31) // 32
    return 8 * (lines + 24) + 6 * lines + 20 + 8


def _shortlist_cycles(size: int, split_ii: int | None) -> int:
    if split_ii is None:
        # Timing control at 26732f3. Same records and post-seed admissions.
        return 8 * (size + 1 + 16) + 2 * size
    groups = (size + 31) // 32
    # Last issue, two return edges and one branch decision per rank bit.
    return 32 * ((groups - 1) * split_ii + 4) + 2 * size


def service(profile: Profile, bounds: Sequence[int], *,
            trace: GroupTrace | None = None, appends: Sequence[int] | None = None,
            split_ii: int | None = 1) -> Service:
    """Count one descriptor's work under the specified single-port timing.

    For CIM use a group trace. The appends-only input reproduces the previous
    full-row freeze control. Archived fixed runs overlap regular merges.
    The caller charges startup, score tail, export and publication.
    split_ii is the spacing between record-array group issues. None selects
    the earlier scalar timing control without changing the selected IDs.
    """
    _check_profile(profile)
    if not 1 <= len(bounds) <= profile.rows:
        raise ValueError(f"Expected 1 through {profile.rows} valid rows")
    if split_ii is not None and (type(split_ii) is not int or split_ii < 1):
        raise ValueError("Expected positive split spacing")
    if profile.cim:
        if (trace is None) == (appends is None) or (appends is not None and len(appends) != len(bounds)):
            raise ValueError("Expected a group trace or archived append counts")
    elif appends is not None or trace is not None or split_ii != 1:
        raise ValueError("Fixed runs do not take selector parameters")
    regular = finals = drain = live = 0
    for row, bound in enumerate(bounds):
        _check_prefix(bound)
        if bound > profile.max_entries:
            raise ValueError("Index bound exceeds the hardware ID space")
        live += int(bound > 0)
        if trace is not None:
            continue
        if appends is not None:
            admitted = require_nonneg_int(appends[row], "post-seed appends")
            if admitted > max(0, bound - profile.k):
                raise ValueError("Excess post-seed appends")
            full, tail = divmod(admitted, SLACK)
            regular += full
            if tail:
                finals += 1
                drain += _shortlist_cycles(profile.k + tail, split_ii)
            continue
        extra = bound - profile.k
        if extra <= 0:
            continue
        first = _first_run(profile, row)
        # A full run is regular only if a later eligible candidate exists.
        if extra > first:
            subsequent, last = divmod(extra - first - 1, _RUN)
            regular += 1 + subsequent
            extra = last + 1
        finals += 1
        drain += _merge_edges(profile.k, extra)
    groups = (max(bounds) + 15) // 16
    if regular and not profile.cim:
        drain += _merge_edges(profile.k, _RUN)
    stalls = regular * _shortlist_cycles(profile.k + SLACK, split_ii) if profile.cim else 0
    if trace is not None:
        limit = WATERMARK - 1 + 16 + _pending(profile)
        available = [max(0, v - profile.k) for v in bounds]
        if (require_nonneg_int(trace.pauses, "pauses") >= max(groups, 1)
                or len(trace.tails) != len(bounds)
                or not trace.pauses <= len(trace.merged) <= len(bounds) * trace.pauses
                or any(type(n) is not int or not WATERMARK <= n <= limit for n in trace.merged)
                or any(type(n) is not int or not 0 <= n <= min(limit, a)
                       for n, a in zip(trace.tails, available))
                or trace.appends > sum(available)):
            raise ValueError("Invalid group trace")
        regular = len(trace.merged)
        finals = sum(n > 0 for n in trace.tails)
        # One tail, one pause handshake and eight row checks per stop.
        stalls = trace.pauses * (TAIL + 1 + profile.rows)
        stalls += sum(_shortlist_cycles(profile.k + n, split_ii) for n in trace.merged)
        drain = sum(_shortlist_cycles(profile.k + n, split_ii) for n in trace.tails if n)
    return Service(
        groups=groups,
        frame_cycles=profile.frame_cycles,
        stall_cycles=stalls,
        regular_merges=regular,
        final_merges=finals,
        drain_cycles=drain,
        query_bytes=live * (profile.heads // 16) * 1152,
        output_bytes=len(bounds) * profile.k * 4,
    )

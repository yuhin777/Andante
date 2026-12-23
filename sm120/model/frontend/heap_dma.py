"""Key supply for the shared heap. Time zero issues the first K sector."""

from collections.abc import Callable
from dataclasses import dataclass
from heapq import heappop, heappush

from ._common import require_nonneg_int, require_pos_int

# For a given (half, sector), return extra issue delay and total reply latency.
Service = Callable[[int, int], tuple[int, int]]


@dataclass(frozen=True)
class Supply:
    first: int
    step: int
    slip: int
    launches: tuple[int, ...] = ()
    retries: int = 0
    outstanding: int = 0

    def low(self, key: int) -> int:
        if self.launches:
            return self.launches[key]
        return self.first + self.step * key + self.slip * (key // 64)


def fixed(step: int, latency: int) -> Supply:
    """Closed form of continuous_halves with no selector pauses.

    The eighth subsequent burst can reuse a slot at low + 7P + 1.
    Charge the uncovered part of this wait once per eight half bursts.
    """
    return Supply(latency + 20, step, max(0, latency + 21 - 57 * step))


def irregular(groups: int, step: int, service: Service) -> Supply:
    """Replay paced 17-sector bursts with one issue and one return per edge.

    Charge issue delay once when the next request becomes eligible. Earlier
    due replies win, breaking ties in issue order. A response takes its 1RW
    bank away from the local reader, restarting the three-read sequence.
    """
    if not groups:
        return Supply(0, step, 0)
    free = [0] * 8
    received = [0] * 8
    replies = []
    lows = []
    edge = half = sector = due = key = phase = next_read = 0
    retries = peak = 0
    issue = None
    while key < 16 * groups:
        slot = half % 8
        if (half < 2 * groups and issue is None and len(replies) < 136
                and edge >= due and (sector or edge >= free[slot])):
            delay, latency = service(half, sector)
            issue = edge + require_nonneg_int(delay, "issue delay")
            require_pos_int(latency, "reply latency")
        # Neither a same-edge reply nor a same-edge release can fund an issue.
        if edge == issue:
            if sector == 0:
                free[slot] = float("inf")
                received[slot] = 0
                start = edge
            heappush(replies, (edge + latency, half, sector))
            peak = max(peak, len(replies))
            issue = None
            sector += 1
            if sector == 17:
                half, sector, due = half + 1, 0, start + 8 * step
        reply = heappop(replies) if replies and replies[0][0] <= edge else None
        target = (key // 8) % 8
        if phase == 3:
            lows.append(edge)
            if key % 8 == 7:
                free[target] = edge + 1
                received[target] = 0
            key += 1
            phase = 0
            next_read = edge + step - 3
        elif edge >= next_read and received[target] == 17:
            if reply and reply[1] % 4 == target % 4:
                retries += 1
                phase = 0
            else:
                phase += 1
        if reply:
            received[reply[1] % 8] += 1
        # Skip idle time while preserving issue, read and reply order.
        if key < 16 * groups:
            candidates = []
            if issue is not None:
                candidates.append(issue)
            elif half < 2 * groups and len(replies) < 136:
                candidates.append(max(due, 0 if sector else free[half % 8]))
            if replies:
                candidates.append(replies[0][0])
            if received[key // 8 % 8] == 17:
                candidates.append(next_read)
            edge = max(edge + 1, min(candidates))
    return Supply(lows[0], step, 0, tuple(lows), retries, peak)

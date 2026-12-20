"""Cycle witness coupling single-port DMA, low-dot commits and live selection.

The payload oracle supplies ordered FP32 scores. No arithmetic throughput or
raw memory service is inferred from this diagnostic.
"""

from heapq import heappop, heappush
from random import Random
import unittest

from sm120.model.frontend.prefill import (
    CONTINUOUS_PROFILES, GroupTrace, WATERMARK, _rank, group_traces, pause_cycles,
)


def stream(test, p, rows, *, jitter=False, late_half=None):
    """One offered sector and at most one returned sector per clock."""
    k, step = p.k, p.heads // 2
    groups = (max(map(len, rows)) + 15) // 16
    rng = Random(221 + step)
    responses, sectors = [], set()
    owners, receipts = [None] * 8, [set() for _ in range(8)]
    candidates = [[] for _ in rows]
    cutoff, retired = [0] * len(rows), [0] * len(rows)
    scores, merges, launches = {}, [], []
    h = beat = due = key = phase = resume = next_low = 0
    last_out = -1
    peak = retries = pauses = 0
    held = draining = stop = False
    pending = None
    deadline = groups * (16 * step + 100000)
    for t in range(deadline):
        # Each half-load is speculative until the high response. Data from
        # the outgoing key is sampled before that response overwrites it.
        reply = heappop(responses) if responses and responses[0][0] <= t else None
        if phase == 3:
            held, phase = True, 0
        if held and key % 16 == 0 and stop and t >= resume:
            draining = True
        launch = held and t >= resume and not draining
        if pending is not None and (launch or t >= next_low + 5):
            # A grant is unambiguously known at the fifth missed issue.
            gap = t - next_low
            last_out = next_low - 1 + p.score_tail(gap)
            for r in range(len(rows)):
                edge = last_out - 7 + r
                test.assertGreater(edge, t)
                test.assertNotIn(edge, scores)
                scores[edge] = (r, pending)
            pending = None
        if draining and pending is None and not scores and t > last_out:
            excesses = []
            for r, row in enumerate(candidates):
                if len(row) >= k + WATERMARK:
                    excesses.append(len(row) - k)
                    candidates[r] = sorted(row)[-k:]
                    cutoff[r] = candidates[r][0][0]
            test.assertTrue(excesses)
            merges.extend(excesses)
            pauses += 1
            resume = t + pause_cycles(p, excesses) - p.tail_cycles
            draining = stop = False
        # A stop already in progress freezes new burst starts. A partially
        # accepted burst and its replies still progress. Slot reuse starts on
        # the edge after the last high capture. Consume credits before returns.
        if draining or t < resume:
            due += 1
        elif launch and key % 16 == 0:
            for r, row in enumerate(candidates):
                inflight = key - retired[r]
                test.assertLessEqual(inflight, p.pending)
                test.assertLessEqual(len(row) + inflight + 16, k + 512)
        slot = h % 8
        if (h < 2 * groups and t >= due and (beat or owners[slot] is None)
                and len(responses) + int(reply is not None) < 136 and (not jitter or rng.randrange(4))):
            if beat == 0:
                test.assertFalse(receipts[slot])
                owners[slot] = h
                start = t
            sector = 34*(h//2) + (16*(h % 2) + beat if beat < 16 else 32 + h % 2)
            test.assertNotIn(sector, sectors)
            sectors.add(sector)
            latency = rng.randint(1, 18 * 8 * step) if jitter else 852
            if h == late_half and beat == 0:
                latency += 100
            heappush(responses, (t + latency, h, beat))
            beat += 1
            if beat == 17:
                h, beat, due = h + 1, 0, start + 8*step
        if launch:
            if key % 8 == 7:
                owners[key//8 % 8] = None
                receipts[key//8 % 8].clear()
            launches.append(t)
            held = False
            next_low, pending, key = t + step, key, key + 1
        target = key // 8
        if (not held and key != 16 * groups and t >= next_low - 3
                and len(receipts[target % 8]) == 17):
            test.assertEqual(owners[target % 8], target)
            if reply and reply[1] % 4 == target % 4:
                retries += 1
                phase = 0
            else:
                # Replay the entire load after any lost scale, low or high read.
                local = (16, 2*(key % 8), 2*(key % 8) + 1)[phase]
                test.assertIn(local, receipts[target % 8])
                phase += 1
        if reply:
            _, owner, j = reply
            test.assertEqual(owners[owner % 8], owner)
            test.assertNotIn(j, receipts[owner % 8])
            receipts[owner % 8].add(j)
        if t in scores:
            r, i = scores.pop(t)
            test.assertEqual(retired[r], i)
            retired[r] += 1
            if i < len(rows[r]):
                x = _rank(rows[r][i])
                if i < k or x >= cutoff[r]:
                    row = candidates[r]
                    row.append((x, i))
                    if len(row) == k:
                        cutoff[r] = min(row)[0]
                    stop |= len(row) >= k + WATERMARK
                    peak = max(peak, len(row))
        if key == 16 * groups and pending is None and not scores:
            break
    else:
        test.fail("lost progress")
    test.assertEqual(sectors, set(range(groups*34)))
    test.assertFalse(responses)
    test.assertEqual(owners, [None]*8)
    test.assertLessEqual(peak, k + WATERMARK - 1 + p.pending + 16)
    for r, row in enumerate(rows):
        reference = sorted(range(len(row)), key=lambda i: (row[i], i))[-k:]
        test.assertEqual(sorted(reference), sorted(i for _, i in sorted(candidates[r])[-k:]))
    trace = GroupTrace(pauses, tuple(merges), tuple(max(0, len(row)-k) for row in candidates))
    return trace, launches, retries


class TestLiveIssue(unittest.TestCase):
    def test_ties_threshold_and_masked_last_group(self):
        for name, skip in (("glm", 13), ("ax", 14)):
            p = CONTINUOUS_PROFILES[name]
            n = p.k + 1104
            rng = Random(781)
            rows = [[1]*p.k + [0]*skip + [1]*(1104-skip), [0.]*(n-1),
                    list(range(n-2)), list(range(n-3, 0, -1)),
                    [rng.randrange(-4, 5) for _ in range(n-4)]]
            reference, = group_traces(p, rows, [list(map(len, rows))])
            fixed, starts, conflicts = stream(self, p, rows)
            self.assertEqual(fixed, reference)
            self.assertEqual(conflicts, 0)
            self.assertEqual(starts[-1] + p.heads//2, 872 + n*p.heads//2 +
                             pause_cycles(p, fixed.merged, pauses=fixed.pauses))
            stalled, later, conflicts = stream(self, p, rows, jitter=True)
            self.assertGreater(conflicts, 0)
            self.assertGreater(later[-1], starts[-1])
            self.assertGreater(stalled.pauses, 0)

    def test_gap_changes_watermark_with_fixed_winners(self):
        for name, skip in (("glm", 13), ("ax", 14)):
            p = CONTINUOUS_PROFILES[name]
            scores = [[1]*p.k + [0]*skip + [1]*(528-skip)]
            fast, _, _ = stream(self, p, scores)
            slow, _, _ = stream(self, p, scores, late_half=(p.k + 496)//8)
            self.assertEqual(fast.merged, (512 - skip,))
            self.assertEqual(slow.merged, (496 - skip,))

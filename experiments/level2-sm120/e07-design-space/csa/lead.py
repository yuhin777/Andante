"""Price scanner lead under an observed, fixed attention cadence in model cycles."""

import argparse
from itertools import product
from pathlib import Path
import sys

from frontier import Point, SCENARIOS, area, collect_inputs, div, save


def work(length, widths, lanes, fanout):
    """Busy edges by group and domain, ignoring DMA and selection."""
    if (sum(widths) != 1024 or length not in (131072, 262144) or lanes <= 0 or lanes % 2
            or fanout not in (1, 2) or not all(1 <= n <= 84 for n in widths)):
        raise ValueError("invalid scan geometry")
    start, result = 0, []
    for n in widths:
        packing = 1 if n <= 42 else 2
        demands = [0] * 42
        for i in range(n):
            keys = (length - 1024 + start + i + 1) // 4
            demands[i//packing] += 64 * keys if fanout == 1 else div(keys, 2) * div(128, lanes)
        # Plain issue is free to share a last beat within a group.
        result.append([div(x, lanes) for x in demands] if fanout == 1 else demands)
        start += n
    return result


def lead_budget(demands, period, depth):
    """Map at consumer start. All primed commands can issue from -lead.

    Each domain is independent and serves the earliest deadline first.
    Even unlimited lead cannot refill a live bank before its map.
    """
    if period <= 0 or depth < 1 or not demands or not demands[0] or any(
            len(row) != len(demands[0]) or min(row) < 0 for row in demands):
        raise ValueError("invalid cadence")
    sums = [0] * len(demands[0])
    lead = 0
    for g, row in enumerate(demands):
        sums = [a+b for a, b in zip(sums, row)]
        lead = max(lead, max(sums) - g*period)

    def delay(advance):
        ready = [-advance] * len(sums)
        starts = []
        for g, row in enumerate(demands):
            release = starts[g-depth] if g >= depth else -advance
            ready = [max(t, release)+busy for t, busy in zip(ready, row)]
            starts.append(max(starts[-1]+period if g else 0, max(ready)))
        return starts[-1] - (len(starts)-1)*period

    residual = delay(max(sums))
    if not residual and delay(lead):
        raise AssertionError("prefix and bank constraints disagree")
    return dict(unbounded_depth_lead=lead, min_lead=None if residual else lead,
                zero_lead_delay=delay(0), unlimited_lead_delay=residual)


def screen(base, length, period, span, busy):
    for rank, depth, fanout, lanes in product((64, 96), (1, 2, 4), (1, 2), range(16, 45, 2)):
        tags, fifo = max(2, depth), max(1, depth-1)
        p = Point("B", lanes, 2, 8, 256, cmd_depth=fifo, id_depth=tags,
                  rank_kib=rank, lookahead=256, q_fanout=fanout)
        if not p.fits():
            raise ValueError("invalid footprint")
        costs = {sc+"_pct": area(p, base[sc], sc, 192)["net_pct"] for sc in SCENARIOS}
        for position in range(13):
            widths = [84]*position + [16] + [84]*(12-position)
            plan = ",".join(map(str, widths))
            demands = work(length, widths, lanes, fanout)
            # Sensitivity only. Apply the observed full-group service / dot-floor
            # ratio to every active domain, including the singleton domain rows.
            scaled = [[div(x * span, busy) for x in row] for row in demands]
            sensitivity = lead_budget(scaled, period, depth)
            yield dict(length=length, period=period, plan=plan, short_group=position, depth=depth, lanes=lanes,
                       fanout=fanout, rank_kib=rank, tags=tags, fifo=fifo,
                       runtime_supported=rank != 64 or tags == 2, **costs,
                       **lead_budget(demands, period, depth), service_over_floor=span/busy,
                       scaled_min_lead=sensitivity["min_lead"],
                       scaled_unlimited_lead_delay=sensitivity["unlimited_lead_delay"])


def observed(case):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "e05-operator/csa-pipeline"))
    try:
        from packed_timing import measure
    finally:
        sys.path.pop(0)
    result = measure(case)
    w = result["workload"]
    if (w["mode"] != "pipeline" or w.get("fused") or w.get("prep") or w["batch"] != 1
            or w["rows"] != 168 or w["group"] != 84 or w["packing"] != 2
            or w.get("group_plan", [84, 84]) != [84, 84]):
        raise ValueError("expected prepared two-wave control")
    bounds = result["scan_bounds"][1]
    period = bounds["window_through_previous_write_cycles"]
    return w["length"], period, period + bounds["id_lag_cycles"], bounds["scan_floor_cycles"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+", type=Path)
    args = parser.parse_args()
    _, base, _ = collect_inputs(args.experiments)
    save(args.output, [dict(case=str(case), **row) for case in args.cases
                       for row in screen(base, *observed(case))])

#!/usr/bin/env python3
"""Project ideal two-stage overlap from audited hardware event medians.

Keep the residual serial. Group service is linear in row count. This intentionally
excludes launch overhead, underfill and contention. No results are simulation data.
"""
import argparse
import json
import math
import sys
from pathlib import Path

from compare import SHAPES


def bound(record, width=None):
    n = record["queries"]
    index, attention = (record["marked_us_per_query"][k] for k in ("index", "attention"))
    full = record["C_us_per_query"]
    if not (0 < index and 0 < attention and index + attention <= full < math.inf):
        raise ValueError("invalid timing breakdown")
    if type(n) is not int or n <= 0 or (width is not None and
                                      (type(width) is not int or not 1 <= width <= n)):
        raise ValueError("invalid group geometry")
    residual = full - index - attention
    if width is None:
        service = max(index, attention)
    else:
        # One producer and one consumer, ordered delivery, two reusable buffers.
        producer = consumer = 0.0
        for first in range(0, n, width):
            count = min(width, n - first)
            producer += index * count
            consumer = max(producer, consumer) + attention * count
        service = consumer / n
    projected = residual + service
    saved = full - projected
    return dict(group_rows=width, groups=math.ceil(n / width) if width else None,
                service_us_per_query=service, projected_C_us_per_query=projected,
                projected_ms=projected * n / 1000, saved_ms=saved * n / 1000,
                savings_fraction=saved / full, R=saved / min(index, attention),
                stage_speedup=(index + attention) / service, C_speedup=full / projected,
                model_speedup_by_C_time_share={str(f): 1 / (1 - f * saved / full)
                                               for f in (.1, .25, .5, .75, 1.)})


def finite_plan(record, cap):
    """Minimize the ideal critical path at the minimum possible group count.

    At boundary j, the path through producer j and consumers j..G costs
    I * end[j] + A * (N - start[j]). Minimize the largest such path.
    Recheck the optimum with two ID banks released at consumer start.
    """
    steady = bound(record)
    fixed = bound(record, cap)
    n, groups = record["queries"], fixed["groups"]
    index, attention = (record["marked_us_per_query"][k] for k in ("index", "attention"))
    states = {0: (0., ())}
    for g in range(1, groups+1):
        rest = groups - g
        new = {}
        for end in range(max(g, n-rest*cap), min(n-rest, g*cap)+1):
            new[end] = min((max(cost, index*end + attention*(n-start)), sizes + (end-start,))
                           for start, (cost, sizes) in states.items() if 1 <= end-start <= cap)
        states = new
    floor, sizes = states[n]
    producer = consumer = 0.
    release = [0., 0.]
    for g, rows in enumerate(sizes):
        producer = max(producer, release[g % 2]) + index*rows
        release[g % 2] = max(producer, consumer)
        consumer = release[g % 2] + attention*rows
    serial = n * record["C_us_per_query"]
    opportunity = n * min(index, attention)
    total = serial - n*(index + attention) + consumer
    return dict(cap=cap, sizes=sizes, fixed_speedup=fixed["C_speedup"],
                fixed_R=fixed["R"], two_bank_speedup=serial/total,
                two_bank_R=(serial-total)/opportunity,
                achieves_unbounded_buffer_floor=math.isclose(floor, consumer, rel_tol=1e-12),
                slack_to_90pct_us=serial-.9*opportunity-total,
                fixed_slack_to_90pct_us=opportunity*(fixed["R"]-.9),
                steady_speedup=steady["C_speedup"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--plan", type=int, help="Optimize B1 group sizes under this row cap")
    args = parser.parse_args()
    shapes = json.loads(args.audit.read_text())["shapes"]
    if args.plan is not None:
        print(json.dumps({k: finite_plan(shapes[k], args.plan)
                          for k in sorted(SHAPES) if k.startswith("b1-")}, indent=2))
        sys.exit(0)
    widths = (None, 1024, 512, 256, 168, 128, 96, 84, 64, 32, 1)
    print(json.dumps({name: [bound(shapes[name], w) for w in widths]
                      for name in sorted(SHAPES)}, indent=2))

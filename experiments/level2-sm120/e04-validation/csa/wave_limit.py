"""B1 sensitivity with discrete attention waves and finite scanner occupancy.

Normalize both service budgets to the original device medians. No simulator
cycles or other GPU's durations enter the reference.
"""
import argparse
import json
import math
from pathlib import Path

from overlap_limit import finite_plan


def replay(record, widths, scanner_waves):
    n = record["queries"]
    if n != 1024 or sum(widths) != n or not all(type(x) is int and 1 <= x <= 84 for x in widths):
        raise ValueError("expected a complete B1 partition with at most 84 rows per group")
    index, attention = [n * record["marked_us_per_query"][k] for k in ("index", "attention")]
    total = n * record["C_us_per_query"]
    if not (index > 0 and attention > 0 and index + attention <= total < math.inf):
        raise ValueError("bad reference")
    # The packed kernel uses two CTAs per query. Each full 170-SM wave
    # serves at most 85 queries. A scanner step covers 42 complete domains.
    attention_step = attention / math.ceil(n / 85)
    index_step = index / math.ceil(n / 42) if scanner_waves else index / n
    end_i = end_a = 0.
    release = [0., 0.]
    for j, width in enumerate(widths):
        units = math.ceil(width / 42) if scanner_waves else width
        end_i = max(end_i, release[j % 2]) + index_step * units
        release[j % 2] = max(end_i, end_a)
        end_a = release[j % 2] + attention_step * math.ceil(width / 85)
    projected = total - index - attention + end_a
    return dict(widths=widths, attention_waves=len(widths),
                producer_steps=sum(math.ceil(w / 42) for w in widths) if scanner_waves else None,
                producer_done_us=end_i, service_us=end_a, projected_C_us=projected,
                speedup=total / projected, R=(total-projected) / min(index, attention),
                slack_to_90pct_us=total - .9 * min(index, attention) - projected)


def screen(audit):
    result = {}
    for k in (128, 256):
        shape = f"b1-h{k}k-q1024"
        r = audit["shapes"][shape]
        # The 68 unused positions permit at most one group of <=42 rows.
        # Move that short group across all 13 positions. Also price the
        # solution that assumes both stages scale linearly in query count.
        plans = {f"short_at_{i}": [84]*i + [16] + [84]*(12-i) for i in range(13)}
        plans["linear_plan"] = list(finite_plan(r, 84)["sizes"])
        result[shape] = {name: {key: replay(r, sizes, quantized) for key, sizes in plans.items()}
                         for name, quantized in (("linear_index", False), ("scanner_steps", True))}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    print(json.dumps(screen(json.loads(parser.parse_args().audit.read_text())), indent=2))

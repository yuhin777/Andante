#!/usr/bin/env python3
"""Project ideal two-stage overlap from audited hardware event medians.

Keep the residual serial. Group service is linear in row count. This intentionally
excludes launch overhead, underfill and contention. No results are simulation data.
"""
import argparse
import json
import math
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    shapes = json.loads(parser.parse_args().audit.read_text())["shapes"]
    widths = (None, 1024, 512, 256, 168, 128, 96, 84, 64, 32, 1)
    print(json.dumps({name: [bound(shapes[name], w) for w in widths]
                      for name in sorted(SHAPES)}, indent=2))

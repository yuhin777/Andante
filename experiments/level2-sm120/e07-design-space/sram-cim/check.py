"""Join the native-checked scores, sampled admission trace and RTL selector log."""

import argparse
from array import array
from heapq import heapify, heapreplace
import math
from pathlib import Path
import sys

from ceiling import sample_counts
from model.sm120.frontend.prefill import CIM_PROFILES, service, visible
from model.sm120.prefill import LENGTHS, ROWS


def check_prefixes(values, k, bounds):
    """Use a heap over every score, sampling its minimum only when RAM fills."""
    best = list(values[:k])
    heapify(best)
    cutoff = best[0]
    extra = 0
    pos = k
    for bound, expected in sorted(bounds):
        while pos < bound:
            x = values[pos]
            pos += 1
            if x > best[0]:
                heapreplace(best, x)
            if x >= cutoff:
                extra += 1
                if extra % 512 == 0:
                    cutoff = best[0]
        if extra != expected:
            raise ValueError(f"Post-seed appends at {bound}: {extra} vs {expected}")


def check_run(root):
    traces = sample_counts(root / "admissions.csv")
    with (root / "shortlist.log").open() as f:
        rows = [dict(field.split("=") for field in line.split()[1:])
                for line in f if line.startswith("replay ")]
    profiles = dict(GLM="glm", DeepSeek="csa", ERNIE="ernie", Kimi="kimi", Mistral="mistral")
    if len(rows) != len(profiles) * len(LENGTHS):
        raise ValueError("Incomplete selector replay")
    with (root / "scores.bin").open("rb") as stream:
        for name, key in profiles.items():
            p = CIM_PROFILES[key]

            def bound(x):
                return visible(p, x, x // 4 if key == "csa" else None)

            for row in range(p.rows):
                scores = array("f")
                scores.fromfile(stream, 524288)
                if sys.byteorder != "little":
                    scores.byteswap()
                if not all(map(math.isfinite, scores)):
                    raise ValueError("Nonfinite replay")
                check_prefixes(scores, p.k, [
                    (bound(n - ROWS + 1 + i), traces[key, n][i])
                    for n in LENGTHS for i in range(row, ROWS, p.rows)
                ])
            for n in LENGTHS:
                actual, = (d for d in rows if d["profile"] == name and int(d["n"]) == n)
                limits = [bound(x) for x in range(n - p.rows + 1, n + 1)]
                work = service(p, limits, appends=traces[key, n][-p.rows:])
                cycles = (1 + sum(limits) + work.stall_cycles + 1
                          + p.rows + work.drain_cycles + 2 * p.rows * p.k)
                expected = dict(candidates=sum(limits), k=p.k, full=work.regular_merges,
                                final=work.final_merges, regular_cycles=work.stall_cycles,
                                final_cycles=work.drain_cycles, selector_cycles=cycles)
                for field, value in expected.items():
                    if value != int(actual[field]):
                        raise ValueError(f"{name} {n} {field}: {value} vs {actual[field]}")
        if stream.read(1):
            raise ValueError("Extra score data")
    print(f"Verified {len(traces) * ROWS} admission counts and {len(rows)} eight-row RTL replays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check_run(parser.parse_args().directory)

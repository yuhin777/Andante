"""Extract cache-conditioned native kernel boundaries and sample-matched clock estimates."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sqlite3
import statistics

KERNELS = {
    "sparse": ["rows_kernel", "score_kernel", "score_kernel", "count_ids", "map_batch",
               "sparse_mla_prefill_mg_dual_kernel"],
    "count_map": ["count_ids", "map_batch"], "count": ["count_ids"], "map": ["map_batch"]
}
# Inclusive launch indices within each graph, after the unrelated L2 sweep.
BOUNDARIES = {
    "sparse": {"rows": (0, 0), "inactive_resident_score": (1, 1),
               "rows_through_inactive": (0, 1), "streamed_score": (2, 2),
               "select": (0, 2), "count_after_selection": (3, 3),
               "map_after_selection": (4, 4), "attention": (5, 5), "sparse": (0, 5)},
    "count_map": {"count": (0, 0), "map_after_count": (1, 1), "count_map": (0, 1)},
    "count": {"count": (0, 0)}, "map": {"map": (0, 0)}
}


def extract(directory):
    clocks = json.loads((directory / "profile-clocks.json").read_text())["sm_mhz_after_sample"]
    db = sqlite3.connect(":memory:")
    db.deserialize(gzip.decompress((directory / "evicted.sqlite.gz").read_bytes()))
    launches = defaultdict(list)
    for graph, cid, name, start, end, stream in db.execute("""
        SELECT k.graphId, k.correlationId, s.value, k.start, k.end, k.streamId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id ORDER BY k.start
    """):
        launches[(graph, cid)].append((name, start, end, stream))
    db.close()
    series = defaultdict(list)
    for launches_in_graph in launches.values():
        sweep, *ops = launches_in_graph
        if sweep[0] != "evict" or len({r[3] for r in launches_in_graph}) != 1:
            raise ValueError("Expected an eviction followed by work on one stream")
        matches = [name for name, kernels in KERNELS.items() if [op[0] for op in ops] == kernels]
        if len(matches) != 1:
            raise ValueError(f"Unexpected kernel sequence after eviction: {ops}")
        series[matches[0]].append(ops)
    output = {}
    for name in KERNELS:
        replays = series[name]
        mhz = clocks[name]
        if len(replays) != 21 or len(mhz) != len(replays):
            raise ValueError(f"{name}: expected 21 paired traces and clock observations")
        intervals = {}
        for label, (first, last) in BOUNDARIES[name].items():
            ns = [r[last][2] - r[first][1] for r in replays]
            cycles = [n * freq / 1000 for n, freq in zip(ns, mhz, strict=True)]
            intervals[label] = dict(ns=ns, median_ns=statistics.median(ns),
                                    median_estimated_cycles=statistics.median(cycles))
        output[name] = intervals
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(extract(parser.parse_args().directory), indent=2))

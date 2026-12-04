"""Report measured branch overlap and CTA resource bounds from E2 Nsight exports."""

import argparse
import csv
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "e01-full-batch"))
from timeline import union_ns


def paired_captures(db):
    columns = {row[1] for row in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    if "graphId" in columns:
        graph_expr = "k.graphId"
    elif "graphNodeId" in columns:
        graph_expr = "(k.graphNodeId >> 32)"
    else:
        raise ValueError("CUPTI_ACTIVITY_KIND_KERNEL lacks graphId and graphNodeId")
    sql = f"""
        SELECT {graph_expr}, k.start, k.end, s.value, k.staticSharedMemory + k.dynamicSharedMemory
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.demangledName
        ORDER BY k.start
    """
    graphs = {}
    for graph, start, end, name, shared in db.execute(sql):
        graphs.setdefault(graph, []).append((start, end, name, shared))
    if len(graphs) != 2:
        raise ValueError(f"Expected two paired graph replays, saw {len(graphs)}")
    for mode, records in zip(("AB", "BA"), graphs.values(), strict=True):
        index, attention = [], []
        for start, end, name, shared in records:
            if "sparse_mla" in name:
                attention.append((start, end, shared))
            elif "sm120_dsa_indexer" in name:
                index.append((start, end, shared))
            else:
                continue
        if not index or not attention:
            raise ValueError("Missing indexer or attention kernel")
        overlaps = []
        excess = []
        for a, b, m in index:
            for c, d, n in attention:
                if min(b, d) > max(a, c):
                    overlap = (max(a, c), min(b, d))
                    overlaps.append(overlap)
                    if m + n > 102400:
                        excess.append(overlap)
        yield dict(order=mode, index_kernels=len(index), attention_kernels=len(attention),
                   device_overlap_us=union_ns(overlaps) / 1000,
                   forced_cross_sm_overlap_us=union_ns(excess) / 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory holding e2-*.sqlite exports")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.directory.glob("e2-*.sqlite")):
        with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
            for result in paired_captures(db):
                rows.append(dict(shape=path.stem.removeprefix("e2-"), **result))
    if not rows:
        raise ValueError("No E2 captures found")
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

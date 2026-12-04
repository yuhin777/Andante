"""Reduce five Nsight graph replays to kernel overlap and per-group delivery times."""

import argparse
import csv
import json
from pathlib import Path
import sqlite3
import statistics


MODES = ("whole", "serial128", "overlap128", "serial512", "overlap512")


def union_ns(spans):
    total = 0
    previous = -1
    for start, end in sorted(spans):
        total += max(0, end - max(previous, start))
        previous = max(previous, end)
    return total


def export(database, output, total_rows):
    graphs = {}
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as db:
        columns = {r[1] for r in db.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        graph = "k.graphId" if "graphId" in columns else "(k.graphNodeId >> 32)"
        query = f"""select {graph}, k.start, k.end, s.value, d.value, k.graphNodeId
                    from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id
                    join StringIds d on k.demangledName=d.id order by k.start"""
        for gid, first, last, short, full, node in db.execute(query):
            graphs.setdefault(gid, []).append((first, last, short, full, node))
    result, deliveries = {}, []
    for name, kernels in zip(MODES, graphs.values(), strict=True):
        size = total_rows if name == "whole" else int(name.removeprefix("overlap").removeprefix("serial"))
        n = total_rows // size
        kernels.sort(key=lambda k: k[4])
        idx = [k for k in kernels if "sm120_dsa_indexer::" in k[3]]
        count = [k for k in kernels if k[2] == "count_ids"]
        mapping = [k for k in kernels if k[2] == "map_batch"]
        mla = [k for k in kernels if "sparse_mla_prefill" in k[2]]
        if not idx or len(idx) % n or (len(count), len(mapping), len(mla)) != (n, n, n):
            raise ValueError(f"{name} contains an unexpected kernel sequence")
        per_group = len(idx) // n
        if len(idx) + 3 * n != len(kernels):
            raise ValueError(f"{name} has unclassified kernels: {set(k[2] for k in kernels) - set(k[2] for k in idx + count + mapping + mla)}")
        origin = min(k[0] for k in kernels)
        overlaps = []
        edge_gaps = []
        for i in range(n):
            selected = idx[i * per_group:(i + 1) * per_group]
            assert [k[2] for k in selected] == [k[2] for k in idx[:per_group]]
            # Nsight timestamps for dependent kernels can have overlapping tails.
            # Keep their signed endpoint gaps and check the observed launch order.
            assert selected[-1][4] < count[i][4] < mapping[i][4] < mla[i][4]
            index_start = min(k[0] for k in selected)
            index_end = max(k[1] for k in selected)
            edges = [(max(selected, key=lambda k: k[1]), count[i]), (count[i], mapping[i]), (mapping[i], mla[i])]
            depth = 2 if name.startswith("overlap") else 1
            if i >= depth:
                edges.append((mla[i - depth], selected[0]))
            for before, after in edges:
                assert before[0] <= after[0]
                edge_gaps.append(after[0] - before[1])
            pair_ns = 0
            if i:
                a, b = mla[i - 1][:2]
                pair = [(max(a, k[0]), min(b, k[1])) for k in selected if min(b, k[1]) > max(a, k[0])]
                pair_ns = union_ns(pair)
                overlaps.extend(pair)
            deliveries.append(dict(mode=name, group=i, first_row=i*size,
                index_start_ns=index_start-origin, ids_ready_ns=index_end-origin,
                count_start_ns=count[i][0]-origin, count_end_ns=count[i][1]-origin,
                map_start_ns=mapping[i][0]-origin, map_end_ns=mapping[i][1]-origin,
                attention_start_ns=mla[i][0]-origin, output_ready_ns=mla[i][1]-origin,
                previous_attention_index_overlap_ns=pair_ns))
        gaps = [(b[1]-a[1])/1000 for a,b in zip(mla, mla[1:])]
        # The fill and drain groups can distort the completion spacing.
        interior = gaps[:-1] if len(gaps) >= 2 else []
        result[name] = dict(kernel_count=len(kernels), groups=n,
                            span_us=(mla[-1][1]-origin)/1000,
                            index_attention_device_overlap_us=union_ns(overlaps)/1000,
                            min_dependency_endpoint_gap_ns=min(edge_gaps),
                            completion_interval_count=len(interior),
                            median_completion_interval_us=statistics.median(interior) if interior else None)
    with output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=deliveries[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(deliveries)
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("output", type=Path, help="File stem for CSV and JSON summaries")
    parser.add_argument("--total-rows", type=int, required=True)
    args = parser.parse_args()
    export(args.database, args.output, args.total_rows)

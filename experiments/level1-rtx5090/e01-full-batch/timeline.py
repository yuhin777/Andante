"""Export one captured full-batch CUDA graph replay from an Nsight Systems SQLite file."""

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def read_kernels(path):
    query = """
        SELECT k.start, k.end, k.streamId, s.value,
               k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
        JOIN StringIds AS s ON s.id = k.demangledName
        ORDER BY k.start, k.end
    """
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        records = db.execute(query).fetchall()
    if not records:
        raise ValueError(f"No kernel intervals in {path}")
    origin = records[0][0]
    return [
        dict(start_ns=start - origin, end_ns=end - origin, stream=stream,
             kernel=name, grid=f"{gx}x{gy}x{gz}", block=f"{bx}x{by}x{bz}")
        for start, end, stream, name, gx, gy, gz, bx, by, bz in records
    ]


def union_ns(spans):
    covered, last = 0, -1
    for start, end in sorted(spans):
        covered += max(0, end - max(start, last))
        last = max(last, end)
    return covered


def classify(rows, final_tokens):
    names = [row["kernel"] for row in rows]
    def indices(fragment):
        return [i for i, name in enumerate(names) if fragment in name]

    pools = indices("_pool")
    packs = indices("pack_index")
    score = indices("score_kernel")
    mapping = indices("map_batch")
    attention = indices("sparse_mla_prefill")
    if len(pools) != 2 or len(packs) != 2 or not score or len(mapping) != 1 or not attention:
        raise ValueError(f"Unexpected graph signatures; inspect the kernels: {names}")

    # Each compressor begins with a single KV/gate projection immediately before its pool.
    compressor_start = pools[0] - 1
    if not (0 < compressor_start < pools[1] < packs[0] < score[0] < mapping[0] < attention[0]):
        raise ValueError("Unexpected graph order")
    # All requests share a length. At 128K the small resident class is
    # launched but has no matching blocks. Only the two-slot class scores rows.
    slots = 4 if final_tokens == 32768 else 2
    active = [i for i in score if f"(int){slots}>" in names[i]]
    if len(active) != 1 or not any(
        tag in names[compressor_start].lower() for tag in ("cutlass", "nvjet", "gemm", "cublas")
    ):
        raise ValueError("Unknown resident specialization or compressor projection")
    stages = [
        (0, "query_and_kv_projection"),
        (compressor_start, "compressors"),
        (packs[0], "quantize_and_update_cache"),
        (max(indices("append_cache")) + 1, "index_setup"),
        (active[0], "index_qk_and_topk"),
        (indices("count_ids")[0], "count_selected_ids"),
        (mapping[0], "map_selected_ids"),
        (attention[0], "sparse_attention"),
    ]
    for i, row in enumerate(rows):
        row["stage"] = next(label for start, label in reversed(stages) if i >= start)
    return active[0]


def summarize(rows, final_tokens):
    first_score = classify(rows, final_tokens)
    spans = [(row["start_ns"], row["end_ns"]) for row in rows]
    wall = max(end for _, end in spans)
    stage_spans = defaultdict(list)
    for row, span in zip(rows, spans):
        stage_spans[row["stage"]].append(span)
    return dict(
        elapsed_ns=wall, first_score_ns=rows[first_score]["start_ns"],
        score_to_output_ns=wall - rows[first_score]["start_ns"],
        kernel_union_ns=union_ns(spans), outside_kernel_intervals_ns=wall - union_ns(spans),
        summed_kernel_ns=sum(b - a for a, b in spans),
        stages={stage: dict(count=len(items), first_ns=min(a for a, _ in items),
                            last_ns=max(b for _, b in items), kernel_union_ns=union_ns(items))
                for stage, items in stage_spans.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--final-tokens", type=int, required=True, choices=(32768, 131072))
    parser.add_argument("--out", required=True, type=Path,
                        help="Output prefix for the timeline CSV and summary JSON")
    args = parser.parse_args()
    rows = read_kernels(args.sqlite)
    summary = summarize(rows, args.final_tokens)
    with args.out.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, lineterminator="\n", fieldnames=["stage", "start_ns", "end_ns", "stream",
                                                    "grid", "block", "kernel"])
        writer.writeheader()
        writer.writerows(rows)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

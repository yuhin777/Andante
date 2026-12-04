"""Summarize E1 and E2 samples on the same 24-shape grid, preserving missing points."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def summarize(root):
    fixtures = {}
    for batch in (1, 32):
        for context in (32, 64, 128, 256, 512, 1024):
            for chunk in (1024, 2048):
                key = f"b{batch}-h{context}k-q{chunk}"
                path = root / "e1" / f"{key}.json"
                e1 = json.loads(path.read_text()) if path.exists() else {}
                result = dict(shape=key, batch=batch, final_tokens=context * 1024, new_tokens=chunk,
                              e1_status=e1.get("status", "missing"), e2_status="missing")
                if e1.get("status") == "ok":
                    assert (e1["batch"], e1["length"], e1["rows_per_request"]) == (batch, context * 1024, chunk)
                    fixture = e1["fixture_sha256"]
                    assert fixture == fixtures.setdefault((context, chunk), fixture)
                    assert len(e1["correctness"]) == batch
                    for run in ("marked", "uninstrumented"):
                        for field, hashes in e1[run]["replay_hashes"].items():
                            assert hashes == [r[field] for r in e1["correctness"]]
                    full = e1["uninstrumented"]["complete"]["samples_us"]
                    assert len(full) == 21
                    env = e1["environment"]
                    board_bytes = env.get("board_memory_bytes", env.get("total_memory_bytes"))
                    if board_bytes is not None:
                        result["board_memory_GiB"] = board_bytes / 2**30
                    result["timing_peak_reserved_GiB"] = max(
                        e1["memory"][phase]["peak_reserved_bytes"] for phase in ("marked", "uninstrumented")) / 2**30
                    result["full_ms"] = median(full) / 1000
                    for stage in ("prepare", "index", "count_and_map", "attention"):
                        series = e1["marked"][stage]["samples_us"]
                        assert len(series) == len(full)
                        result[f"{stage}_us_per_query"] = median(series) / (batch * chunk)
                    marked = e1["marked"]
                    result["index_share_pct"] = 100 * median(i / t for i, t in zip(
                        marked["index"]["samples_us"], marked["complete"]["samples_us"], strict=True))
                    pair = root / "e2" / path.name
                    if pair.exists():
                        e2 = json.loads(pair.read_text())
                        assert e2["fixture_sha256"] == fixture
                        for mode in ("A", "B", "AB", "BA"):
                            samples = e2["samples"][mode]
                            assert len(samples) == 25
                            result[mode + "_last_us"] = median(max(s["completion_us"].values()) for s in samples)
                            for branch in mode:
                                result[f"{mode}_{branch}_span_us"] = median(s["active_us"][branch] for s in samples)
                        isolated_sum = result["A_last_us"] + result["B_last_us"]
                        for mode in ("AB", "BA"):
                            result[f"{mode}_saved_pct"] = 100 * (1 - result[f"{mode}_last_us"] / isolated_sum)
                            for branch in mode:
                                result[f"{mode}_{branch}_slowdown"] = (result[f"{mode}_{branch}_span_us"] /
                                                                      result[f"{branch}_{branch}_span_us"])
                        result["e2_status"] = "ok"
                yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = list(summarize(args.directory))
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (args.directory / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

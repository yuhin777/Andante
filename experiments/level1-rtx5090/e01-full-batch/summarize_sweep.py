"""Regenerate the context sweep tables from timing samples and Nsight Systems exports."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from timeline import read_kernels


def verified_point(path, batch, length):
    point = json.loads(path.read_text())
    assert (point["status"], point["batch"], point["length"], point["rows_per_request"]) == (
        "ok", batch, length * 1024, 128)
    checked = point["correctness"]
    assert len(checked) == batch and all(r["rows"] == 128 for r in checked)
    for run in (point["uninstrumented"], point["marked"]):
        for name, hashes in run["replay_hashes"].items():
            assert hashes == [r[name] for r in checked]
        assert len(run["complete"]["samples_us"]) == 21
    marked = point["marked"]
    durations = [marked[stage]["samples_us"] for stage in ("prepare", "index", "count_and_map", "attention")]
    for times in zip(*durations, marked["complete"]["samples_us"], strict=True):
        # Driver rounds each elapsed interval independently to the event resolution.
        assert all(t > 0 for t in times) and abs(sum(times[:4]) - times[4]) < .5
    return point


def index_nodes(profile, tmp):
    tmp.write_bytes(gzip.decompress(profile.read_bytes()))
    rows = read_kernels(tmp)
    start = max(i for i, r in enumerate(rows) if "append_cache" in r["kernel"]) + 1
    end, = (i for i, r in enumerate(rows) if "count_ids" in r["kernel"])
    assert end > start and any("score_kernel" in r["kernel"] for r in rows[start:end])
    assert any("sparse_mla_prefill" in r["kernel"] for r in rows[end:])
    return rows[start:end]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    summary, kernels = [], []
    reference_fixtures = {}
    model_hashes = set()
    with TemporaryDirectory() as tmp:
        for batch in (1, 32):
            for length in (4, 8, 16, 32, 64, 96, 128, 256):
                case = f"b{batch}-h{length}k"
                point = verified_point(root / f"{case}.json", batch, length)
                fixture = point["fixture_sha256"]
                model_hashes.add(fixture["model_sha256"])
                if batch == 1:
                    reference_fixtures[length] = fixture
                else:
                    assert fixture == reference_fixtures[length], f"Different fixture for {case}"
                marked = point["marked"]
                index = marked["index"]["samples_us"]
                attention = marked["attention"]["samples_us"]
                complete = marked["complete"]["samples_us"]
                pairs = zip(index, complete, strict=True)
                summary.append(dict(batch=batch, final_tokens=length * 1024, new_queries=batch * 128,
                                    full_median_us=median(point["uninstrumented"]["complete"]["samples_us"]),
                                    index_median_us=median(index), attention_median_us=median(attention),
                                    index_us_per_query=median(index) / (batch * 128),
                                    attention_us_per_query=median(attention) / (batch * 128),
                                    index_share_pct=median(i / c for i, c in pairs) * 100))
                profile = root / "profiles" / f"{case}.sqlite.gz"
                for row in index_nodes(profile, Path(tmp) / "capture.sqlite"):
                    kernels.append(dict(case=case, **row))
    assert len(model_hashes) == 1
    write_csv(root / "summary.csv", summary)
    write_csv(root / "index-kernels.csv", kernels)


if __name__ == "__main__":
    main()

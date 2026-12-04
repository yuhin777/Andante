"""Summarize warm graph medians and the SM120 union-builder and attention traces."""
import argparse
import csv
import gzip
import json
import sqlite3
from pathlib import Path
from tempfile import NamedTemporaryFile


def summarize(directory, history):
    result = json.loads((directory / f"msa-{history}.json").read_text())
    row = {"history_k": history, **{f"{k}_us": round(v, 3) for k, v in result["median_us"].items()}}
    names = {"ScoreFp4MmaSm12x": "proxy", "TopKSelect": "selection", "BuildUnionMetaSm12x": "union_builder",
             "SparsePrefillSm12x": "sparse_attention"}
    with NamedTemporaryFile() as tmp:
        tmp.write(gzip.open(directory / f"dispatch-{history}.sqlite.gz", "rb").read())
        tmp.flush()
        with sqlite3.connect(tmp.name) as db:
            durations = db.execute("SELECT s.value, k.end-k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                                   "JOIN StringIds s ON k.demangledName=s.id ORDER BY k.start").fetchall()
    for symbol, label in names.items():
        kernels = [dt for name, dt in durations if symbol in name]
        if len(kernels) != 1:
            raise ValueError(f"Expected one {symbol} kernel at {history}K, saw {len(kernels)}")
        row[f"trace_{label}_us"] = round(sum(kernels)/1000, 3)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    rows = [summarize(args.archive, h) for h in (32,128)]
    with args.output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

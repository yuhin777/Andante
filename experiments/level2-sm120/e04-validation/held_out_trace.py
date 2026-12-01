"""Extract the sparse interval from the B1/128K/Q1024 Level 1 Nsight export."""
import argparse
import gzip
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def extract(path):
    with gzip.open(path, "rb") as source:
        contents = source.read()
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(contents)
        launches = db.execute("""
            SELECT k.graphId, k.streamId, s.value, d.value, k.start, k.end,
                   k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ,
                   k.staticSharedMemory, k.dynamicSharedMemory, k.registersPerThread, m.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id = k.shortName
            JOIN StringIds d ON d.id = k.demangledName
            JOIN StringIds m ON m.id = k.mangledName
            ORDER BY k.start
        """).fetchall()

    starts = [i for i, row in enumerate(launches) if row[2] == "rows_kernel"]
    ends = [i for i, row in enumerate(launches) if row[2] == "sparse_mla_prefill_mg_dual_kernel"]
    if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
        raise ValueError("Expected one captured graph from indexer rows through sparse attention")
    sparse = launches[starts[0]:ends[0] + 1]
    if len({row[:2] for row in sparse}) != 1:
        raise ValueError("The retained reference requires a single graph and stream")
    origin = sparse[0][4]
    return {
        "source": path.name,
        "sqlite_sha256": hashlib.sha256(contents).hexdigest(),
        "interval_ns": sparse[-1][5] - origin,
        "launches": [
            dict(kernel=r[2], specialization=r[3], start_ns=r[4] - origin,
                 end_ns=r[5] - origin, grid=r[6:9], block=r[9:12],
                 static_shared_bytes=r[12], dynamic_shared_bytes=r[13],
                 registers_per_thread=r[14], symbol=r[15])
            for r in sparse
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="e1-b1-h128k-q1024.sqlite.gz")
    print(json.dumps(extract(parser.parse_args().trace), indent=2))

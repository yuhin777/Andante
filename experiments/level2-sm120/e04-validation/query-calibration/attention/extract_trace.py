"""Extract the 21 matched sweep/attention pairs from an Nsight Systems SQLite export."""

import argparse
import csv
import sqlite3
import sys
from pathlib import Path


def extract(db):
    rows = db.execute("""
        SELECT k.start, k.end, n.value, k.gridX, k.gridY, k.gridZ,
               k.blockX, k.blockY, k.blockZ, k.dynamicSharedMemory, k.streamId
        FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
        JOIN StringIds AS n ON k.demangledName = n.id
        ORDER BY k.start
    """).fetchall()
    if len(rows) != 42:
        raise ValueError(f"Expected 42 kernel activities, found {len(rows)}")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("sample", "sweep_start_ns", "sweep_end_ns", "attention_start_ns",
                     "attention_end_ns", "attention_duration_ns"))
    for i in range(0, len(rows), 2):
        sweep, attention = rows[i:i + 2]
        if ("::sweep(" not in sweep[2] or sweep[3:10] != (49152, 1, 1, 256, 1, 1, 0)
                or "sparse_mla_prefill_mg_dual_kernel<" not in attention[2]
                or attention[3:10] != (2, 1, 1, 384, 1, 1, 97936)
                or sweep[10] != attention[10]
                or not sweep[0] < sweep[1] <= attention[0] < attention[1]):
            raise ValueError(f"Unexpected activity pair {i // 2 + 1}: {sweep}, {attention}")
        writer.writerow((i // 2 + 1, sweep[0], sweep[1], attention[0], attention[1],
                         attention[1] - attention[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        extract(conn)

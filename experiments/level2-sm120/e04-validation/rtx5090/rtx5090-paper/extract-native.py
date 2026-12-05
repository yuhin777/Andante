"""Extract one GPU kernel interval and its complete output check per process."""
import csv
import sqlite3
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = sqlite3.connect(root / "rounds.sqlite").execute("""
    SELECT start, end, gridX, gridY, gridZ, blockX, blockY, blockZ, value, globalPid
    FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON id = demangledName
    ORDER BY start
""").fetchall()
assert len(rows) == 15 and len({row[-1] for row in rows}) == 15
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["round", "shape", "start_ns", "end_ns", "duration_ns", "grid_x", "grid_y", "grid_z",
                 "block_x", "block_y", "block_z", "validated_fp16"])
shapes = [("m1760_n16_k1760", 28, 28160), ("m2048_n128_k2048", 64, 262144),
          ("m3072_n16_k1024", 48, 49152)]
for i, row in enumerate(rows):
    shape, blocks, elements = shapes[i % len(shapes)]
    start, end, gx, gy, gz, bx, by, bz, name, pid = row
    assert (name, gx, gy, gz) == ("kernel_tma_gemm", blocks, 1, 1)
    n = i // len(shapes) + 1
    log = (root / f"{n}-{shape}.log").read_text()
    expected = f"Validation PASSED for arg[2]: all {elements} elements match"
    assert log.count(expected) == 1 and "Validation FAILED" not in log
    assert end > start
    writer.writerow([n, shape, start, end, end-start, gx, gy, gz, bx, by, bz, elements])

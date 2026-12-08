"""Project one Nsight Systems E1 graph onto its untimed cuBLAS launch metadata."""
import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile

from schema import Unsupported
from software import gemm_shapes, validate_gemm


# Recorded row order identifies the single-stream E1 graph. No temporal
# column is selected or used to order, join, filter or identify a launch.
QUERY = """
SELECT s.value AS kernel, d.value AS symbol, k.gridX AS gx, k.gridY AS gy, k.gridZ AS gz,
       k.blockX*k.blockY*k.blockZ AS threads, k.registersPerThread AS regs,
       k.staticSharedMemory+k.dynamicSharedMemory AS smem, k.localMemoryPerThread AS local
FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN StringIds s ON k.shortName=s.id
JOIN StringIds d ON k.demangledName=d.id
ORDER BY k.rowid
"""
TILE = re.compile(r"gemm(?:_relu)?(?:_bf16)?_(\d+)x(\d+)_(\d+)x(\d+)_(tn|nn)_align8")
ORDER = ("q_a", "norm", "q_b", "rotate", "kv", "rotate", "index_q", "rotate",
         "q_hadamard", "head_projection", "scale", "cast", "kv_compress", "pool",
         "rotate", "key_compress", "pool", "rotate", "key_hadamard",
         "pack", "pack", "append", "append", "rows")
VECTOR = {"norm": "vectorized_layer_norm_kernel", "rotate": "_normalize_rotate",
          "scale": "vectorized_elementwise_kernel", "cast": "unrolled_elementwise_kernel",
          "pool": "_pool", "pack": "pack_index", "append": "append_cache", "rows": "rows_kernel"}


def project(records):
    if sum(r["kernel"] == "rows_kernel" for r in records) != 1:
        raise Unsupported("expected one E1 graph with a single row-setup kernel")
    if len(records) < len(ORDER):
        raise Unsupported("incomplete preparation graph")
    n = next((r["gx"]*r["gy"]*r["gz"] for r in records
              if r["kernel"] == VECTOR["norm"]), 0)
    if not n or n % 4:
        raise Unsupported("cannot determine the cached chunk size from the normalization grid")
    shapes, grids = gemm_shapes(n), {}
    pos = 0
    for name in ORDER:
        if pos >= len(records):
            raise Unsupported("truncated preparation launch sequence")
        zero = 0
        if records[pos]["kernel"] == "memset":
            zero = records[pos]["size"]
            pos += 1
            if name in VECTOR or not zero or pos == len(records):
                raise Unsupported("unexpected fill node in the preparation graph")
        r = records[pos]
        pos += 1
        if r["kernel"] != VECTOR.get(name, "Kernel2"):
            raise Unsupported(f"unexpected kernel at {name}")
        if name in VECTOR:
            continue
        tile = TILE.search(r["symbol"])
        if (not tile or "cutlass_80_" not in r["symbol"] or "bf16" not in r["symbol"] or
                r["local"] or
                tile[5] != ("nn" if name.endswith("hadamard") else "tn")):
            raise Unsupported(f"{name} requires a recognized BF16 CUTLASS image without spills")
        a = {key: r[key] for key in ("gx", "gy", "gz", "threads", "regs", "smem")}
        a.update(rows=shapes[name][0], tile_m=int(tile[2]), tile_n=int(tile[1]),
                 tile_k=int(tile[3]), depth=int(tile[4]), reduce_ctas=0,
                 reduce_threads=0, reduce_regs=0, reduce_smem=0)
        if pos < len(records) and records[pos]["kernel"] == "splitKreduce_kernel":
            red = records[pos]
            pos += 1
            if red["local"] or "cublasLt::splitKreduce_kernel" not in red["symbol"]:
                raise Unsupported("unknown or spilling split-K reduction")
            a.update(reduce_ctas=red["gx"]*red["gy"]*red["gz"], reduce_regs=red["regs"],
                     reduce_smem=red["smem"], reduce_threads=red["threads"])
        if zero:
            a["zero_bytes"] = zero
        grids[name] = a
    validate_gemm(grids, n)
    return grids


def ordered(db):
    kernels = db.execute(QUERY).fetchall()
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                      "AND name='CUPTI_ACTIVITY_KIND_MEMSET'").fetchone():
        return kernels
    ids = [r[0] for r in db.execute("SELECT graphNodeId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY rowid")]
    if sorted(ids) != ids or len(ids) != len(set(ids)):
        raise Unsupported("kernel node IDs do not preserve graph order")
    nodes = dict(zip(ids, kernels, strict=True))
    for node, value, size in db.execute("SELECT graphNodeId,value,bytes FROM CUPTI_ACTIVITY_KIND_MEMSET"):
        if node in nodes or value != 0 or node > ids[-1]:
            raise Unsupported("unexpected fill identity, position or value")
        nodes[node] = dict(kernel="memset", size=size)
    return [nodes[i] for i in sorted(nodes)]


def stock_graph(path):
    path = Path(path)
    with tempfile.TemporaryDirectory() as tmp:
        if path.suffix == ".gz":
            raw = Path(tmp)/"launches.sqlite"
            with gzip.open(path, "rb") as source, raw.open("wb") as dst:
                shutil.copyfileobj(source, dst)
            path = raw
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in ordered(db)]


def extract(path):
    return project(stock_graph(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metadata = extract(args.input)
    with args.output.open("x") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")

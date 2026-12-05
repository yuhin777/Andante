"""Measure alternating native RTX 5090 prefix launches. Run only after saving predictions."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path
import sqlite3
import subprocess

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def activity(trace, rows):
    with sqlite3.connect(trace.as_uri() + "?mode=ro", uri=True) as db:
        kernels = db.execute("""
            SELECT n.value,k.start,k.end,k.gridX,k.gridY,k.gridZ,
                   k.blockX,k.blockY,k.blockZ,k.dynamicSharedMemory,k.streamId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds n ON k.demangledName=n.id
            ORDER BY k.start
        """).fetchall()
    assert len(kernels) == 42, len(kernels)
    durations = []
    for sweep, target in zip(kernels[::2], kernels[1::2]):
        assert "::sweep(" in sweep[0] and sweep[3:10] == (49152,1,1,256,1,1,0)
        assert "sparse_mla_prefill_mg_dual_kernel<" in target[0]
        assert target[3:10] == (2*rows,1,1,384,1,1,97936)
        assert sweep[10] == target[10] and sweep[1] < sweep[2] <= target[1] < target[2]
        durations.append(target[2] - target[1])
    return durations

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("app", type=Path)
    ap.add_argument("capture", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("rows", type=int, nargs="+")
    ap.add_argument("--tiles", nargs="+", type=int, help="Paired single-row inputs in CAPTURE/tiles-N")
    ap.add_argument("--nsys", required=True)
    ap.add_argument("--expected-app-sha256", default="ed9869c11bbeab40357071349fb9723779004f39b4a4cb2d6f90daf16eeb2b2a", help="Native binary SHA-256 sealed before prediction")
    args = ap.parse_args()
    app, cap, out = (p.resolve() for p in (args.app, args.capture, args.out))
    out.mkdir()
    app_hash = sha(app)
    if app_hash != args.expected_app_sha256:
        raise ValueError("Native executable differs from the frozen production harness")
    runtime = subprocess.check_output(["ldd", app], text=True)
    if "libcudart.so.13 => /usr/local/cuda" not in runtime:
        raise ValueError(runtime)
    if args.tiles and args.rows != [1]:
        ap.error("The effective-KV challenge requires one query row")
    cases = [(q, cap, f"q{q}", None) for q in args.rows]
    if args.tiles:
        cases = [(1, cap/f"tiles-{t}", f"tiles-{t}", t) for t in args.tiles]
    metadata = {"app": app_hash, "captures": {label:sha(c/"manifest.json") for _,c,label,_ in cases}, "runtime": runtime,
                "device": subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv"], text=True)}
    (out/"identity.json").write_text(json.dumps(metadata, indent=2))
    env = {**os.environ, "TRACE_ROW":"1", "TZ":"UTC"}
    for block in range(1,22):
        order = cases if block % 2 else list(reversed(cases))
        for rows, case_cap, label, tiles in order:
            run = out/f"block-{block:02}-{label}"
            run.mkdir()
            with (run/"clocks.csv").open("w") as clocks, (run/"log.txt").open("w") as log:
                monitor = subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,clocks.sm,clocks.mem,utilization.gpu","--format=csv,noheader,nounits","-lms","10"],stdout=clocks,env=env)
                try:
                    subprocess.run([args.nsys,"profile","-t","cuda","-s","none","--cpuctxsw=none","--cuda-graph-trace=node","-c","cudaProfilerApi","--capture-range-end=stop","-o","trace",app,case_cap,str(rows)],cwd=run,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    subprocess.run([args.nsys,"export","--type","sqlite","-o","trace.sqlite","trace.nsys-rep"],cwd=run,stdout=log,stderr=subprocess.STDOUT,check=True)
                finally:
                    monitor.terminate()
                    monitor.wait()
            output = (run/"log.txt").read_text()
            assert "PASS L2 sweep checksums" in output and "unequal_bits=0 " in output and "PASS all 64 heads" in output
            assert (run/"bf16.bin").stat().st_size == rows*64*512*2
            assert (run/"lse.bin").stat().st_size == rows*64*4
            ns = activity(run/"trace.sqlite", rows)
            record = {"block":block,"rows":rows,"ns":ns,"bf16":sha(run/"bf16.bin"),"lse":sha(run/"lse.bin")}
            if tiles is not None:
                record["tiles"] = tiles
            window = [int(re.search(rf"samples_{edge}_unix_us=(\d+)", output)[1])
                      for edge in ("begin", "end")]
            samples = []
            with (run/"clocks.csv").open() as clock_file:
                for stamp, sm, mem, busy in csv.reader(clock_file):
                    instant = datetime.strptime(stamp.strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
                    if window[0] <= instant.timestamp()*1e6 <= window[1]:
                        samples.append([int(sm), int(mem), int(busy)])
            record["window_us"] = window
            record["sm_mhz_mem_mhz_busy_pct"] = samples
            with (out/"blocks.jsonl").open("a") as records:
                print(json.dumps(record),file=records)
            if block > 1:
                for name in ("bf16.bin","lse.bin"):
                    if sha(run/name) != sha(out/f"block-01-{label}"/name):
                        raise ValueError(f"Unstable {name} for {rows} rows")
                    (run/name).unlink()
            print(f"Finished block {block}, rows {rows}",flush=True)

if __name__ == "__main__":
    main()

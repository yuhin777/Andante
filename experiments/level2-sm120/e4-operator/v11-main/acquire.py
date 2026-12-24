"""Independent B=1 Mapping + Attention address and traffic experiment on RTX 5080.

Stage this file next to the frozen calibration bundle and solo_counters.py.
Invoke python -u -B acquire.py once in a new managed work directory.
"""

import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


DEVICE = "GPU-4cef5ba9-8906-ed7d-9ef2-217d35a99a4b"
BUNDLE = "4a9914e53c97c4245018bfa5dba0a9873ea232c2dc7955563e035d5ccf5c19c0"
DRIVER = "575d2cc4547265ada566d8e07162e565410da227bb61f4a76aef121862886998"
NCU = "/opt/nvidia/nsight-compute/2026.2.1/ncu"
METRICS = {"lr": "lts__t_sectors_op_read.sum", "lw": "lts__t_sectors_op_write.sum",
           "dr": "dram__bytes_op_read.sum", "dw": "dram__bytes_op_write.sum"}
PROFILES = ("mistral", "ax", "kimi", "dots_bf", "glm", "ernie", "csa")
PHASES = ("time", "ncu1", "ncu2")
LENGTH, OFFSET, ROWS = 524288, 500000, 1024
OUT = Path("out")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def timing(torch, capture, dispatch, digest, op, name, folder):
    """Time unmarked graph replays, then capture symbols in a separate replay."""
    from types import SimpleNamespace

    def verify():
        check(digest(*op.inputs) == op.record["inputs_sha256"], "Changed prepared inputs")
        check(digest(*op.results) == op.record["results_sha256"], "Changed graph results")

    graph, _ = capture.graph_for(torch, [op.mapping, op.attention], False, False)
    for tensor in op.results[1:]:
        tensor.fill_(float("nan") if tensor.is_floating_point() else -2)
    if hasattr(op, "case"):
        op.case.counts.zero_()
        op.case.lens.zero_()
    graph.replay()
    verify()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(21):
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1e6)
    verify()
    ids = capture.save_ids(folder, "first", op.ids)
    maps = {k: capture.save_ids(folder, k, v) for k, v in op.maps.items()}
    check(ids["sha256"] == op.record["ids_sha256"] and
          {k: v["sha256"] for k, v in maps.items()} == op.record["maps_sha256"],
          "Export digest mismatch")
    symbols = dispatch.dispatch(torch, SimpleNamespace(serial=graph, verify=verify))
    check(symbols["status"] == "recorded", f"Missing untimed dispatch {symbols}")
    calls = dispatch.kernels.attention(name, op.record["validation"]["backend"], symbols["kernels"])
    return dict(samples_ns=samples, ids=ids, maps=maps, dispatch=symbols, attention=calls)


def worker(phase):
    root = Path("bundle").resolve()
    sys.path.insert(0, str(root))
    import prepared
    import capture
    import torch
    from batch import digest
    from reference import metadata
    from solo_counters import profile

    check(phase in PHASES and __debug__, "Invalid phase")
    check(prepared.suite.validate(root) == BUNDLE, "Wrong source bundle")
    capture.sources()
    device = dict(metadata(), flashinfer=capture.version("flashinfer-python"))
    check(torch.cuda.device_count() == 1 and device["uuid"] == DEVICE and device["sms"] == 84
          and device["l2_bytes"] == 64 * 1024**2, "Wrong board")
    torch.backends.cuda.matmul.allow_tf32 = False
    # App-range replay may launch the target more than once. Keep every attempt.
    dest = OUT / phase / str(time.time_ns())
    dest.mkdir(parents=True)
    save(dest / "device.json", device)
    for index, name in enumerate(PROFILES):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        folder = dest / name
        folder.mkdir()
        seed = OFFSET + (713 if name == "csa" else 20261210)
        print("Start", phase, name, seed, flush=True)
        op = prepared.make_request(torch, name, LENGTH, seed)
        if name == "csa":
            op.record["validation"]["backend"] = prepared.benchmark.kernels.BACKENDS[name]
        check(op.record["validation"]["backend"] == prepared.benchmark.kernels.BACKENDS[name],
              f"Wrong backend {name}")
        pools = op.case.pools if hasattr(op, "case") else [op.kv]
        layout = [dict(shape=list(t.shape), stride=list(t.stride()), itemsize=t.element_size(),
                       contiguous=t.is_contiguous(), alignment=t.data_ptr() % 128) for t in pools]
        if phase == "time":
            extra = timing(torch, capture, prepared.benchmark, digest, op, name, folder)
        else:
            # Exactly the archived poisoning, validation, ten warm replays and
            # one profiled Mapping + Attention replay. No ID substitution.
            profile(torch, op, capture, digest)
            extra = dict(range_id=index)
        save(folder / "record.json", dict(request=op.record, phase=phase, offset=OFFSET,
             layout=layout, stages=["mapping", "attention"], batch=1, warmups=10,
             peak_allocated_bytes=torch.cuda.max_memory_allocated(), **extra))
        print("Verified", phase, name, flush=True)
        del op, pools


def run():
    check(sha(Path("solo_counters.py")) == DRIVER and
          sha(Path("bundle/manifest.json")) == BUNDLE, "Wrong staged sources")
    if len(sys.argv) == 2:
        worker(sys.argv[1])
        return
    check(len(sys.argv) == 1, "Unexpected arguments")
    OUT.mkdir()
    log = []
    (OUT / "ncu.txt").write_bytes(subprocess.check_output([NCU, "--version"]))
    for phase in PHASES:
        (OUT / f"{phase}-before.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
        cmd = [sys.executable, "-u", "-B", "acquire.py", phase]
        if phase != "time":
            cmd = [NCU, "--replay-mode", "app-range", "--cache-control", "none",
                   "--clock-control", "none", "--metrics", ",".join(METRICS.values()),
                   "--csv", "--page", "raw", "--log-file", str(OUT / (phase + ".csv")), *cmd]
        start = time.monotonic()
        result = subprocess.run(cmd)
        log.append(dict(phase=phase, command=cmd, returncode=result.returncode,
                        seconds=time.monotonic() - start))
        if result.returncode:
            break
    (OUT / "after.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
    save(OUT / "status.json", dict(phases=log, bundle=BUNDLE, solo_counters=DRIVER,
                                    acquire=sha(Path(__file__))))
    with (OUT / "SHA256SUMS").open("x") as f:
        for path in sorted(OUT.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                print(sha(path), path.relative_to(OUT), file=f, sep="  ")
    # Keep even a failed worker's logs and partial evidence for managed fetch.
    # The reducer requires a complete sequence of successful worker statuses.
    if result.returncode:
        print("FAILED worker", phase, result.returncode, "see status.json", flush=True)


if __name__ == "__main__":
    run()

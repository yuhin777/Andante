"""Measure short serial CUDA graph chains with and without CUPTI on RTX 5090."""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import tempfile

import pynvml
import torch
import triton
import triton.language as tl

THREADS = (32, 128, 256, 512)
CTAS = (1, 85, 169, 170, 171, 340, 341)
LENGTHS = (1, 8, 32, 64)
REPS = 9


@triton.jit
def graph_floor_marker(state, WIDTH: tl.constexpr):
    i = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    old = tl.load(state + i, cache_modifier=".cg")
    tl.store(state + i, old + 1 + (i & 15))


def verify(state, updates):
    i = torch.arange(state.numel(), dtype=torch.int32)
    if not torch.equal(state.cpu(), i + updates * (1 + (i & 15))):
        raise ValueError(f"marker output mismatch after {updates} updates")


def capture(state, threads, ctas, length):
    def launch():
        graph_floor_marker[(ctas,)](state, threads, num_warps=threads // 32)

    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    for _ in range(length):
        launch()
    graph.capture_end()
    for _ in range(5):
        graph.replay()
    verify(state, 1 + 5 * length)
    return graph


def profile(graphs):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for graph in graphs.values():
            for _ in range(REPS):
                graph.replay()
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "activity.json"
        prof.export_chrome_trace(str(dst))
        trace = json.loads(dst.read_text(), parse_float=Decimal)
    events = sorted((e for e in trace["traceEvents"] if e.get("cat") == "kernel"),
                    key=lambda e: e["ts"])
    if (len(events) != REPS * sum(LENGTHS) or len({e["name"] for e in events}) != 1
            or "graph_floor_marker" not in events[0]["name"]
            or len({e["tid"] for e in events}) != 1):
        raise ValueError("missing kernels, unexpected symbol or multiple streams")
    return events


def collect(threads, ctas, timed, activity, device):
    states = {n: torch.arange(threads * ctas, device="cuda", dtype=torch.int32) for n in LENGTHS}
    graphs = {n: capture(states[n], threads, ctas, n) for n in LENGTHS}
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    begin.record()
    end.record()
    end.synchronize()
    for rep in range(REPS):
        # Rotate length order across repetitions. Queue both events before
        # the graph starts so Python launch latency stays outside the pair.
        k = rep % len(LENGTHS)
        for n in LENGTHS[k:] + LENGTHS[:k]:
            torch.cuda._sleep(500000)
            begin.record()
            graphs[n].replay()
            end.record()
            end.synchronize()
            timed.writerow((threads, ctas, n, rep, begin.elapsed_time(end) * 1000))
    for n, state in states.items():
        verify(state, 1 + (5 + REPS) * n)
    mhz = pynvml.nvmlDeviceGetClockInfo(device, pynvml.NVML_CLOCK_SM)
    events = profile(graphs)
    for n, state in states.items():
        verify(state, 1 + (5 + 2 * REPS) * n)
    origin = events[0]["ts"]
    rows = iter(events)
    for n in LENGTHS:
        for rep, node in product(range(REPS), range(n)):
            e = next(rows)
            start = round((e["ts"] - origin) * 1000)
            duration = round(e["dur"] * 1000)
            if duration <= 0:
                raise ValueError("invalid activity duration")
            activity.writerow((threads, ctas, n, rep, node, start, start + duration))
    return dict(threads=threads, ctas=ctas, sm_mhz_after_events=mhz, symbol=events[0]["name"],
                validated_elements_per_chain=threads * ctas)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    prop = torch.cuda.get_device_properties(0)
    if (prop.name, prop.multi_processor_count, prop.major, prop.minor, prop.L2_cache_size) != (
            "NVIDIA GeForce RTX 5090", 170, 12, 0, 96 << 20):
        raise ValueError("expected RTX 5090 with 170 SMs and 96 MiB L2")
    args.out.mkdir()
    uuid = f"GPU-{prop.uuid}"
    pynvml.nvmlInit()
    try:
        device = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        driver = pynvml.nvmlSystemGetDriverVersion()
        env = dict(gpu=prop.name, uuid=uuid, sms=prop.multi_processor_count,
                   sm=[prop.major, prop.minor], l2_bytes=prop.L2_cache_size,
                   torch=torch.__version__, triton=triton.__version__, cuda=torch.version.cuda,
                   driver=driver.decode() if isinstance(driver, bytes) else driver)
        checks = []
        with (args.out / "events.csv").open("x") as f, (args.out / "activity.csv").open("x") as g:
            timed, activity = csv.writer(f), csv.writer(g)
            timed.writerow(("threads", "ctas", "length", "rep", "total_us"))
            activity.writerow(("threads", "ctas", "length", "rep", "node", "start_ns", "end_ns"))
            with torch.cuda.stream(torch.cuda.Stream()):
                for threads, ctas in product(THREADS, CTAS):
                    print(threads, ctas, flush=True)
                    checks.append(collect(threads, ctas, timed, activity, device))
    finally:
        pynvml.nvmlShutdown()
    hashes = {name: sha256((args.out / name).read_bytes()).hexdigest()
              for name in ("events.csv", "activity.csv")}
    result = dict(environment=env, command=sys.argv, checks=checks, sha256=hashes,
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (args.out / "run.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

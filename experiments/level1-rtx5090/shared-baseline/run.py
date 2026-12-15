"""Measure uninstrumented SM120 graph replays and capture separate profiler executions."""

import argparse
import json
import statistics
from datetime import datetime, timezone
import time
from pathlib import Path
import sys

import pynvml
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sm120/kernels/csa"))
from batch import Batch, digest
import reference


def write(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def warm_graph(graph):
    # Drive the GPU out of its idle P-state before the measured series.
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        for _ in range(16):
            graph.replay()
        torch.cuda.synchronize()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()


def summarize(samples):
    med = statistics.median(samples)
    q1, _, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    return dict(samples_us=samples, median_us=med, p25_us=q1, p75_us=q3,
                mad_us=statistics.median(abs(x - med) for x in samples))


def marked_replays(case, device):
    markers = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(3)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        markers[0].record()
        q, weights = case.prepare()
        markers[1].record()
        case.score(weights)
        case.consume(q)
        markers[2].record()
    case.out.fill_(float("nan"))
    case.ids.fill_(-2)
    warm_graph(graph)
    complete, sparse, clocks = [], [], []
    begin = datetime.now(timezone.utc).isoformat()
    for _ in range(21):
        graph.replay()
        markers[2].synchronize()
        complete.append(1000 * markers[0].elapsed_time(markers[2]))
        sparse.append(1000 * markers[1].elapsed_time(markers[2]))
        clocks.append(pynvml.nvmlDeviceGetClockInfo(device, pynvml.NVML_CLOCK_SM))
    return dict(complete=summarize(complete), index_setup_to_output=summarize(sparse),
                sm_mhz_after_sample=clocks, timing_start_utc=begin,
                timing_end_utc=datetime.now(timezone.utc).isoformat())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "time", "nsys", "ncu"))
    parser.add_argument("--case", action="append", choices=["b1-h32k", "b1-h128k", "b4-h32k", "b4-h128k"])
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    environment = reference.metadata()
    if args.mode == "validate":
        write(args.output / "boundary-fixtures.json", reference.boundary_checks())
    for name in args.case or ["b1-h32k", "b1-h128k", "b4-h32k", "b4-h128k"]:
        b, h = name.split("-")
        batch, length = int(b[1:]), int(h[1:-1]) * 1024
        print(time.strftime("%T"), name, args.mode, flush=True)
        case = Batch(batch, length, seed=713)
        filename = args.output / f"{name}-{args.mode}.json"
        if args.mode == "validate":
            write(filename, dict(environment=environment, batch=batch, length=length, seed=713,
                                 correctness=case.validate()))
        else:
            case.full()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                case.full()
            case.ids.fill_(-2)
            case.out.fill_(float("nan"))
            warm_graph(graph)
            if args.mode == "time":
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                pynvml.nvmlInit()
                try:
                    _, _, device = reference.nvml_device(0)
                    clocks = []
                    samples = []
                    utc_start = datetime.now(timezone.utc).isoformat()
                    for _ in range(21):
                        start.record()
                        graph.replay()
                        end.record()
                        end.synchronize()
                        samples.append(start.elapsed_time(end) * 1000)
                        clocks.append(pynvml.nvmlDeviceGetClockInfo(device, pynvml.NVML_CLOCK_SM))
                    utc_end = datetime.now(timezone.utc).isoformat()
                    checked = json.loads((args.output / f"{name}-validate.json").read_text())["correctness"]
                    ids_hash = [digest(x) for x in case.ids.chunk(batch)]
                    out_hash = [digest(x) for x in case.out.chunk(batch)]
                    assert ids_hash == [r["ids_sha256"] for r in checked]
                    assert out_hash == [r["output_sha256"] for r in checked]
                    marked = marked_replays(case, device)
                    assert [digest(x) for x in case.ids.chunk(batch)] == ids_hash
                    assert [digest(x) for x in case.out.chunk(batch)] == out_hash
                finally:
                    pynvml.nvmlShutdown()
                write(filename, dict(environment=environment, batch=batch, length=length, seed=713,
                    timing_start_utc=utc_start, timing_end_utc=utc_end, sm_mhz_after_sample=clocks,
                    **summarize(samples), marked_graph=marked,
                    ids_sha256=ids_hash, output_sha256=out_hash))
            else:
                torch.cuda.cudart().cudaProfilerStart()
                if args.mode == "nsys":
                    graph.replay()
                else:
                    # Native eager launches allow Nsight Compute to filter by kernel names.
                    case.full()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
            del graph
        del case
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

"""Validate and time one full-batch CSA context point on SM120 / RTX 5090."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys

import pynvml
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sm120/kernels/csa"))
from batch import Batch, digest
import reference
from run import summarize, warm_graph


SEED = 713
SAMPLES = 21
CONTEXT_K = (4, 8, 16, 32, 64, 96, 128, 256)
# Indices identify CUDA event nodes captured on the same stream as the workload.
MARKED_INTERVALS = {
    "complete": (0, 4),
    "prepare": (0, 1),
    "index": (1, 2),
    "count_and_map": (2, 3),
    "attention": (3, 4),
    "count_map_attention": (2, 4),
    "index_to_output": (1, 4),
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save(path, result):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@contextmanager
def memory_phase(name, result):
    # Release cached blocks and any dead graph/pool before resetting peak counters.
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    stats = result["memory"][name] = {
        "start_allocated_bytes": torch.cuda.memory_allocated(),
        "start_reserved_bytes": torch.cuda.memory_reserved(),
    }
    print(utc_now(), name, flush=True)
    try:
        yield
    finally:
        stats.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved())


def capture(case, marked):
    graph = torch.cuda.CUDAGraph()
    events = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(5)] if marked else []
    with torch.cuda.graph(graph):
        if marked:
            events[0].record()
            query, weights = case.prepare()
            events[1].record()
            case.select(weights)
            events[2].record()
            case.count_and_map()
            events[3].record()
            case.attend(query)
            events[4].record()
        else:
            case.full()
    return graph, events


def verify_replay(case, graph, correctness):
    # A fresh replay must regenerate its observables after the timed series.
    case.ids.fill_(-2)
    case.extra.fill_(-2)
    case.out.fill_(float("nan"))
    graph.replay()
    actual = {}
    for name, tensor in [("ids_sha256", case.ids), ("slots_sha256", case.extra),
                         ("output_sha256", case.out)]:
        actual[name] = [digest(part) for part in tensor.chunk(case.batch)]
        if actual[name] != [r[name] for r in correctness]:
            raise ValueError(f"CUDA graph replay disagrees with the validated {name}")
    return actual


def measure(case, correctness, device, marked):
    graph, events = capture(case, marked)
    warm_graph(graph)
    if marked:
        intervals = MARKED_INTERVALS
    else:
        intervals = {"complete": (0, 1)}
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        # Materialize timing events before measuring their first replay.
        for event in events:
            event.record()
        events[-1].synchronize()
    samples = {stage: [] for stage in intervals}
    sm_mhz, memory_mhz = [], []
    start = utc_now()
    for _ in range(SAMPLES):
        if not marked:
            events[0].record()
        graph.replay()
        if not marked:
            events[1].record()
        events[-1].synchronize()
        for stage, (a, b) in intervals.items():
            samples[stage].append(1000 * events[a].elapsed_time(events[b]))
        sm_mhz.append(pynvml.nvmlDeviceGetClockInfo(device, pynvml.NVML_CLOCK_SM))
        memory_mhz.append(pynvml.nvmlDeviceGetClockInfo(device, pynvml.NVML_CLOCK_MEM))
    end = utc_now()
    return dict(**{stage: summarize(values) for stage, values in samples.items()},
                sm_mhz_after_sample=sm_mhz, memory_mhz_after_sample=memory_mhz,
                timing_start_utc=start, timing_end_utc=end,
                replay_hashes=verify_replay(case, graph, correctness))


def profile(case, validated):
    # Prime eager dispatch and allocator state before capturing one plain graph.
    case.full()
    torch.cuda.synchronize()
    graph, _ = capture(case, marked=False)
    warm_graph(graph)
    torch.cuda.cudart().cudaProfilerStart()
    graph.replay()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    verify_replay(case, graph, validated["correctness"])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=(1, 32), required=True)
    parser.add_argument("--length-k", type=int, choices=(*CONTEXT_K, 512, 1024), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nsys", action="store_true",
                        help="Capture one plain replay using an existing validated point JSON")
    parser.add_argument("--rows", type=int, choices=(128, 1024, 2048), default=128)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.rows == 128 else f"-q{args.rows}"
    path = args.output / f"b{args.batch}-h{args.length_k}k{suffix}.json"
    length = args.length_k * 1024
    torch.backends.cuda.matmul.allow_tf32 = False
    environment = reference.metadata()
    if args.nsys:
        checked = json.loads(path.read_text())
        if (checked["status"], checked["batch"], checked["length"], checked["seed"], checked["environment"]) != (
                "ok", args.batch, length, SEED, environment):
            raise ValueError(f"Profile requires a matching successful measurement in {path}")
        case = Batch(args.batch, length, SEED, rows=args.rows, compact=True)
        if checked["rows_per_request"] != args.rows:
            raise ValueError("Profile query count differs from measured input")
        if case.fixture_fingerprints() != checked["fixture_sha256"]:
            raise ValueError("Profile fixture differs from the measured input")
        profile(case, checked)
        return

    result = dict(status="running", environment=environment, batch=args.batch, length=length,
                  rows_per_request=args.rows, seed=SEED, memory={})
    try:
        with memory_phase("fixture", result):
            case = Batch(args.batch, length, SEED, rows=args.rows, compact=True)
            result["fixture_sha256"] = case.fixture_fingerprints()
        with memory_phase("validation", result):
            correctness = case.validate()
            if len(correctness) != args.batch or any(row["rows"] != case.rows for row in correctness):
                raise ValueError("Incomplete validation coverage")
            result["correctness"] = correctness
        pynvml.nvmlInit()
        try:
            _, _, device = reference.nvml_device(0)
            for phase in ("uninstrumented", "marked"):
                with memory_phase(phase, result):
                    result[phase] = measure(case, correctness, device, marked=(phase == "marked"))
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save(path, result)
        raise
    result["status"] = "ok"
    save(path, result)
    print(utc_now(), path, flush=True)


if __name__ == "__main__":
    main()

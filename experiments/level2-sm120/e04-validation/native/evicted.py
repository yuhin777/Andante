"""Time sparse and mapping intervals immediately after an unrelated 192 MiB L2 sweep."""

import argparse
import json
from pathlib import Path
import sys

import pynvml
import torch
import triton
import triton.language as tl

from capture import save


@triton.jit
def evict(source, checksums, block: tl.constexpr):
    row = tl.program_id(0)
    vals = tl.load(source + row * block + tl.arange(0, block), cache_modifier=".cg")
    tl.store(checksums + row, tl.sum(vals.to(tl.int32), 0))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e1", type=Path, required=True)
    p.add_argument("--capture", type=Path, required=True, help="Directory containing manifest.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    sys.path.insert(0, str(args.e1.resolve()))
    from batch import Batch, digest
    from reference import count_ids, metadata
    from run import summarize, warm_graph

    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads((args.capture / "manifest.json").read_text())
    shape = manifest["shape"]
    case = Batch(shape["batch"], shape["length"], shape["seed"], shape["rows"], compact=True)
    if metadata() != manifest["environment"] or case.fixture_fingerprints() != manifest["fixture_sha256"]:
        raise ValueError("Eviction experiment differs from captured environment or inputs")
    query, weights = case.prepare()
    case.select(weights)
    case.count_and_map()
    case.attend(query)
    sweep_bytes, block = 192 * 1024**2, 4096
    scratch = torch.ones(sweep_bytes, device="cuda", dtype=torch.uint8)
    checksums = torch.empty(sweep_bytes // block, device="cuda", dtype=torch.int32)

    def sweep():
        evict[(checksums.numel(),)](scratch, checksums, block)

    def count():
        count_ids[(case.nr,)](case.ids, case.counts, 512)

    def sparse():
        case.select(weights)
        case.count_and_map()
        case.attend(query)

    sweep()
    if not torch.all(checksums == block):
        raise ValueError("Eviction kernel did not read the entire aligned buffer")

    operations = {"sparse": sparse, "count_map": case.count_and_map,
                  "count": count, "map": case._map}
    graphs = {}
    for name, op in operations.items():
        start, end = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            sweep()
            if not args.profile:
                start.record()
            op()
            if not args.profile:
                end.record()
        graphs[name] = (graph, start, end)
    # Bring clocks out of idle before each measured series or profiled graph sequence.
    result = {}
    if args.profile:
        warm_graph(graphs["sparse"][0])
        pynvml.nvmlInit()
        try:
            device = pynvml.nvmlDeviceGetHandleByIndex(0)
            clocks = {name: [] for name in graphs}
            torch.cuda.cudart().cudaProfilerStart()
            for _ in range(21):
                for name, (graph, _, _) in graphs.items():
                    graph.replay()
                    torch.cuda.synchronize()
                    clocks[name].append(pynvml.nvmlDeviceGetClockInfo(device, pynvml.NVML_CLOCK_SM))
            torch.cuda.cudart().cudaProfilerStop()
        finally:
            pynvml.nvmlShutdown()
        save(args.output, dict(shape=shape, sweep_bytes=sweep_bytes, sm_mhz_after_sample=clocks))
    else:
        pynvml.nvmlInit()
        try:
            device = pynvml.nvmlDeviceGetHandleByIndex(0)
            for name, (graph, start, end) in graphs.items():
                warm_graph(graph)
                samples, clocks = [], []
                for _ in range(21):
                    graph.replay()
                    end.synchronize()
                    samples.append(1000 * start.elapsed_time(end))
                    clocks.append(pynvml.nvmlDeviceGetClockInfo(device, pynvml.NVML_CLOCK_SM))
                result[name] = dict(timing=summarize(samples), sm_mhz_after_sample=clocks)
        finally:
            pynvml.nvmlShutdown()
    for name in ("ids", "counts", "local", "extra", "lens", "out"):
        if digest(getattr(case, name)) != manifest["tensors"][name]["sha256"]:
            raise ValueError(f"Eviction experiment disagrees with native {name}")
    if not args.profile:
        save(args.output, dict(shape=shape, sweep_bytes=sweep_bytes, intervals=result))


if __name__ == "__main__":
    main()

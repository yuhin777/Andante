"""Capture the held-out E1 sparse interval, its native observables and its launch binaries."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys

import pynvml
import torch


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def dump_tensor(directory, name, tensor):
    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    path = directory / (name + ".bin")
    data.tofile(path)
    return dict(file=path.name, shape=list(tensor.shape),
                dtype=str(tensor.dtype).removeprefix("torch."),
                bytes=data.nbytes, sha256=hashlib.sha256(data).hexdigest())


def dump_kernel(directory, name, kernel, grid):
    files = {}
    for ext in ("ptx", "cubin"):
        data = kernel.asm[ext]
        if isinstance(data, str):
            data = data.encode()
        path = directory / f"{name}.{ext}"
        path.write_bytes(data)
        files[ext] = dict(file=path.name, sha256=hashlib.sha256(data).hexdigest())
    meta = kernel.metadata
    files.update(grid=list(grid), threads_per_block=32 * meta.num_warps,
                 shared_bytes=meta.shared, registers_per_thread=kernel.n_regs,
                 spill_count=kernel.n_spills, triton_hash=kernel.hash)
    save(directory / f"{name}.json", files)
    return files


def measure(graph, marks, device, summarize, warm_graph):
    warm_graph(graph)
    outer = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for e in outer:
        e.record()
    outer[-1].synchronize()
    intervals = {"sparse": (0, 1)} if not marks else {
        "select": (0, 1), "count": (1, 2), "map": (2, 3),
        "count_map": (1, 3), "attention": (3, 4), "sparse": (0, 4)}
    samples = {name: [] for name in intervals}
    clocks = []
    for _ in range(21):
        if not marks:
            outer[0].record()
        graph.replay()
        if not marks:
            outer[1].record()
        events = marks or outer
        events[-1].synchronize()
        for name, (start, stop) in intervals.items():
            samples[name].append(events[start].elapsed_time(events[stop]) * 1000)
        clocks.append(pynvml.nvmlDeviceGetClockInfo(device, pynvml.NVML_CLOCK_SM))
    return {"sm_mhz_after_sample": clocks, **{k: summarize(v) for k, v in samples.items()}}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--profile", action="store_true", help="Profile one plain sparse replay against saved hashes")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[5]
    sys.path[:0] = [str(root / "sm120/kernels/csa"),
                    str(root / "experiments/level1-rtx5090/shared-baseline")]
    from batch import Batch, digest, map_batch
    from reference import count_ids, metadata, nvml_device
    from run import summarize, warm_graph

    # Preserve the registered 5080 manifest schema and driver query.
    full = metadata()
    if "5080" not in full["gpu"]:
        raise ValueError(f"expected RTX 5080 SM120, found {full['gpu']}")
    fields = ("flashinfer_revision", "verified_sources", "flashinfer_path", "gpu",
              "sms", "sm", "torch", "cuda", "triton", "python")
    env = {key: full[key] for key in fields}
    env["driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    torch.backends.cuda.matmul.allow_tf32 = False
    if sys.byteorder != "little":
        raise ValueError("The capture ABI uses little-endian tensors")
    shape = dict(batch=1, length=131072, rows=1024, top_k=512, seed=args.seed)
    case = Batch(shape["batch"], shape["length"], args.seed, shape["rows"], compact=True)
    fingerprints = case.fixture_fingerprints()
    query, weights = case.prepare()
    grid = (case.nr,)
    mp, ep = case.tables

    def count():
        return count_ids[grid](case.ids, case.counts, 512)

    def mapper():
        return map_batch[grid](case.ids, case.counts, mp, ep, case.local, case.extra,
                               case.lens, case.rows, case.first, mp.shape[1], ep.shape[1])

    def capture_graph(marked):
        graph = torch.cuda.CUDAGraph()
        events = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(5)] if marked else []
        operations = (lambda: case.select(weights), count, mapper, lambda: case.attend(query))
        with torch.cuda.graph(graph):
            for i, op in enumerate(operations):
                if marked:
                    events[i].record()
                op()
            if marked:
                events[-1].record()
        return graph, events

    case.select(weights)
    count_kernel = count()
    map_kernel = mapper()
    case.attend(query)
    torch.cuda.synchronize()
    graph, _ = capture_graph(False)
    directory = args.output
    if args.profile:
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["shape"] != shape or manifest["fixture_sha256"] != fingerprints or manifest["environment"] != env:
            raise ValueError("Profile fixture differs from the measured capture")
        warm_graph(graph)
        torch.cuda.cudart().cudaProfilerStart()
        graph.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        for name, t in (("ids", case.ids), ("extra", case.extra), ("out", case.out)):
            if digest(t) != manifest["tensors"][name]["sha256"]:
                raise ValueError(f"Profile replay changed {name}")
        return

    directory.mkdir(parents=True, exist_ok=False)
    kernels = {"count_ids": dump_kernel(directory, "count_ids", count_kernel, grid),
               "map_batch": dump_kernel(directory, "map_batch", map_kernel, grid)}
    # Check that a plain replay overwrites every logical ID, map, length and output.
    observables = {"ids": case.ids, "counts": case.counts, "local": case.local,
                   "extra": case.extra, "lens": case.lens, "out": case.out}
    expected = {name: digest(t) for name, t in observables.items()}
    for t in observables.values():
        t.fill_(float("nan") if t.is_floating_point() else -2)
    graph.replay()
    if expected != {name: digest(t) for name, t in observables.items()}:
        raise ValueError("Plain sparse replay disagrees with eager results")
    # The score-returning variant is an untimed diagnostic on the same packed operands.
    scores = torch.empty_like(case.ids, dtype=torch.float32)
    case.select(weights, scores)
    if digest(case.ids) != expected["ids"]:
        raise ValueError("Enabling diagnostic score returns changed the winning IDs")
    tensors = {"q_index": case.q_index, "qs": case.qs, "k": case.k, "ks": case.ks,
               "weights": weights, "qb": case.qb, "kb": case.kb, "offset": case.offset,
               "table_main": mp, "table_extra": ep, "pool_main": case.pools[0],
               "pool_extra": case.pools[1], "query": query, "sink": case.prep.sink,
               "scores": scores, **observables}
    manifest = dict(shape=shape, first=case.first, endian=sys.byteorder,
                    fixture_sha256=fingerprints, environment=env, kernels=kernels,
                    platform=platform.system(), tensors={k: dump_tensor(directory, k, t) for k, t in tensors.items()})
    save(directory / "manifest.json", manifest)
    print("Captured", directory, flush=True)

    pynvml.nvmlInit()
    try:
        _, _, device = nvml_device(0)
        plain = measure(graph, [], device, summarize, warm_graph)
        marked, events = capture_graph(True)
        marked_timing = measure(marked, events, device, summarize, warm_graph)
    finally:
        pynvml.nvmlShutdown()
    if expected != {name: digest(t) for name, t in observables.items()}:
        raise ValueError("Timed replay disagrees with eager results")
    checked = case.validate()
    for name, native_key in (("ids", "ids_sha256"), ("extra", "slots_sha256"), ("out", "output_sha256")):
        if checked[0][native_key] != expected[name]:
            raise ValueError(f"E1 validation differs from replay for {name}")
    save(directory / "measurement.json", dict(shape=shape, environment=env, plain=plain,
         marked=marked_timing, correctness=checked, fixture_sha256=fingerprints))
    print("Validated", directory, flush=True)


if __name__ == "__main__":
    main()

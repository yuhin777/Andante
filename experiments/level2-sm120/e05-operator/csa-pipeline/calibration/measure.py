#!/usr/bin/env python3
"""Measure Native B1 Q1024 CUDA graphs. Use one new process per fixture."""

import argparse
from copy import copy
import ctypes as ct
import json
from pathlib import Path
import random
from statistics import median
import sys
import time

import pynvml as nv
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "seeded"))
from paired import build_case, load_e1, save


def event():
    return torch.cuda.Event(enable_timing=True, external=True)


def elapsed(start, end):
    return 1000 * start.elapsed_time(end)


class OutputMismatch(ValueError):
    """Keep rejected attention variants separate from verified Native schedules."""


class Observables:
    def poison(self):
        for x in (self.ids, self.counts, self.local, self.extra, self.lens):
            x.fill_(-2)
        self.out.fill_(float("nan"))

    def verify(self, branches="AB"):
        hashes = {}
        for key, tensor in (("ref_ids", self.ids), ("ref_extra", self.extra),
                            ("ref_local", self.local), ("native_out", self.out)):
            if key == "native_out" and "B" not in branches:
                continue
            value = self.batch.digest(tensor)
            if value != self.expected[key + ".bin"]:
                if key == "native_out":
                    path = self.request / "native_out.bin"
                    expected = torch.from_file(str(path), size=tensor.numel(), dtype=torch.int16)
                    bits = tensor.view(torch.int16).cpu().reshape(-1)
                    bad = (bits != expected).view(1024, -1).sum(1)
                    diff = bits.view(torch.bfloat16).float() - expected.view(torch.bfloat16).float()
                    raise OutputMismatch(dict(actual_sha256=value, expected_sha256=self.expected[key + ".bin"],
                                              differing_elements=int(bad.sum()),
                                              differing_rows=bad.nonzero().flatten().tolist(),
                                              max_abs=float(diff.abs().max()) if diff.isfinite().all() else None))
                raise ValueError(f"{self.engine}: unexpected {key} digest {value}")
            hashes[key] = value
        if not (self.counts.eq(512).all() and self.lens.eq(128).all()):
            raise ValueError("Invalid window or winner count")
        return hashes


class PackedCase(Observables):
    def __init__(self, root, manifest, batch):
        self.batch = batch
        self.length = manifest["length"]
        self.keys = self.length // 4
        self.request = root / "request-000"
        self.expected = json.loads((self.request / "meta.json").read_text())["sha256"]
        self.ids, self.counts, self.local, self.extra, self.lens = batch.ref.allocated(1024)

        def alloc(*shape, dtype=torch.uint8):
            return torch.empty(shape, device="cuda", dtype=dtype)

        self.out = alloc(1024, 64, 512, dtype=torch.bfloat16)
        self.lse = alloc(1024, 64, dtype=torch.float32)
        self.q, self.qs = alloc(1024, 64, 64), alloc(1024, 64, dtype=torch.int32)
        self.k, self.ks = alloc(self.keys, 64), alloc(self.keys, dtype=torch.int32)
        self.weights = alloc(1024, 64, dtype=torch.float32)
        self.kb = batch.ref.int32(0, self.keys)
        self.descriptors = {}
        buffers = [self.ids, self.local, self.extra, self.lens, self.counts, self.out,
                   self.lse, self.q, self.qs, self.k, self.ks, self.weights]
        lib = self.lib = ct.CDLL(str(HERE / "control.so"))
        ptr = ct.c_void_p
        lib.open_control.argtypes = [ct.c_char_p, ct.c_int, ct.POINTER(ptr)]
        lib.open_control.restype = ptr
        lib.close_control.argtypes = [ptr]
        lib.close_control.restype = None
        for name, n in (("prepare", 1), ("select", 3), ("map", 2), ("attend", 2)):
            getattr(lib, name + "_control").argtypes = [ptr, ptr] + [ct.c_int] * n
        addresses = (ptr * len(buffers))(*(x.data_ptr() for x in buffers))
        self.handle = lib.open_control(bytes(root), self.length, addresses)
        if not self.handle:
            raise RuntimeError("Packed CUDA state creation failed")

    def close(self):
        torch.cuda.synchronize()
        self.lib.close_control(self.handle)

    def enqueue(self, name, *args):
        stream = torch.cuda.current_stream().cuda_stream
        status = getattr(self.lib, name + "_control")(self.handle, stream, *args)
        if status:
            raise RuntimeError(f"CUDA {name} failed ({status})")

    def select(self, start, rows, lane=0):
        if self.engine == "packed":
            self.enqueue("select", start, rows, lane)
            return
        # Metadata is static for this graph. Materialize before capture.
        if (start, rows) not in self.descriptors:
            self.descriptors[start, rows] = (
                self.batch.ref.int32(0, rows),
                torch.tensor([self.length - 1024 + start], device="cuda", dtype=torch.int64))
        qb, offset = self.descriptors[start, rows]
        r = slice(start, start + rows)
        self.batch.dsa_indexer_det_topk(
            self.q[r], self.k, self.weights[r], qb, self.kb, top_k=512, backend="sm120",
            ratio=4, q_causal_offsets=offset, max_seqlen_k=self.keys, k_scale=self.ks,
            q_scale=self.qs[r], indices=self.ids[r], scores=None, return_scores=False)

    def prepare(self):
        self.enqueue("prepare", self.engine == "flashinfer")

class E1Case(Observables):
    """Keep a shipping whole-operator candidate alongside the custom kernels."""

    def __init__(self, args, manifest, batch):
        self.batch = batch
        self.request = args.root / "request-000"
        self.expected = json.loads((self.request / "meta.json").read_text())["sha256"]
        self.case, fingerprints, _ = build_case(
            args.e1, 1, manifest["length"], manifest["seed"], args.rng_library,
            replay_splits=args.preparation == "e1-split")
        if fingerprints != manifest["fixture_sha256"]:
            raise ValueError("E1 generator does not reproduce the bundle inputs")
        self.views = {(0, 1024): self.case}
        for k in ("ids", "counts", "local", "extra", "lens", "out"):
            setattr(self, k, getattr(self.case, k))

    def view(self, start, rows):
        if (start, rows) not in self.views:
            v = copy(self.case)
            v.rows = v.nr = rows
            v.first += start
            v.qb = self.batch.ref.int32(0, rows)
            v.offset = self.case.offset + start
            for k in ("q_index", "qs", "ids", "counts", "local", "extra", "lens", "out"):
                setattr(v, k, getattr(self.case, k)[start:start + rows])
            self.views[start, rows] = v
        return self.views[start, rows]

    def prepare(self):
        self.query, self.weights = self.case.prepare()

    def select(self, start, rows, lane=0):
        self.view(start, rows).select(self.weights[start:start + rows])

    def enqueue(self, name, start, rows):
        view = self.view(start, rows)
        if name == "map":
            view.count_and_map()
        elif name == "attend":
            view.attend(self.query[start:start + rows])
        else:
            raise ValueError(name)

    def close(self):
        torch.cuda.synchronize()


def operator(case, schedule, size, marked):
    """A spans all producers, including interleaved stalls. B includes the join."""
    m = {}

    def mark(name):
        if marked:
            m[name] = event()
            m[name].record()

    root = torch.cuda.current_stream()
    parallel = schedule in ("dual", "overlap")
    streams = [torch.cuda.Stream() for _ in range(2)] if parallel else [root]
    mark("start")
    case.prepare()
    mark("index")
    if parallel:
        for stream in streams:
            stream.wait_stream(root)
    groups = (1024 + size - 1) // size
    done = []
    for i in range(groups):
        start = size * i
        rows = min(size, 1024 - start)
        lane = i % 2 if schedule == "dual" else 0
        prod = streams[lane]
        cons = streams[1] if schedule == "overlap" else prod
        with torch.cuda.stream(prod):
            if schedule == "overlap" and i >= 2:
                prod.wait_event(done[i - 2])
            case.select(start, rows, lane)
            if i == groups - 1 or (schedule == "dual" and i == groups - 2):
                mark(f"selected{lane}")
        if cons != prod:
            cons.wait_stream(prod)
        with torch.cuda.stream(cons):
            case.enqueue("map", start, rows)
            if schedule == "whole":
                mark("mapped")
            case.enqueue("attend", start, rows)
            if schedule == "overlap":
                done.append(cons.record_event())
    if parallel:
        for stream in streams:
            root.wait_stream(stream)
    mark("end")
    return m


def capture(case, name, size, marked):
    operator(case, name, size, False)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        m = operator(case, name, size, marked)
    return graph, m


def measure_operator(case, name, size, device):
    print(case.engine, name, size, flush=True)
    graphs = [capture(case, name, size, marked) for marked in (False, True)]
    plain, (marked, m) = graphs[0][0], graphs[1]
    left, right = event(), event()
    left.record()
    right.record()
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        for _ in range(8):
            plain.replay()
            marked.replay()
        torch.cuda.synchronize()
    samples = []
    for _ in range(21):
        # Only the unmarked replay contributes to the critical full latency.
        left.record()
        plain.replay()
        right.record()
        right.synchronize()
        row = dict(C=elapsed(left, right))
        marked.replay()
        m["end"].synchronize()
        row.update(marked_C=elapsed(m["start"], m["end"]),
                   prepare=elapsed(m["start"], m["index"]),
                   A=max(elapsed(m["index"], v) for k, v in m.items() if k.startswith("selected")),
                   B=elapsed(m["index"], m["end"]))
        if name == "whole":
            row.update(count_and_map=elapsed(m["selected0"], m["mapped"]),
                       attention=elapsed(m["mapped"], m["end"]))
        samples.append(row)
    checked = []
    for graph, _ in graphs:
        case.poison()
        graph.replay()
        checked.append(case.verify())
    return dict(engine=case.engine, schedule=name, group_rows=size, samples_us=samples,
                median_us={k: median(r[k] for r in samples) for k in samples[0]},
                sm_mhz=nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_SM),
                replay_sha256=checked)


def branch_graph(case, mode):
    origin, join = event(), event()
    begin = {b: event() for b in mode}
    end = {b: event() for b in mode}
    graph = torch.cuda.CUDAGraph()
    root = torch.cuda.Stream()
    branches = {k: torch.cuda.Stream() for k in mode}
    with torch.cuda.graph(graph, stream=root):
        origin.record()
        gate = root.record_event()
        for k, branch in branches.items():
            branch.wait_event(gate)
            with torch.cuda.stream(branch):
                begin[k].record()
                if k == "A":
                    case.select(0, 1024)
                else:
                    case.enqueue("attend", 0, 1024)
                end[k].record()
        for branch in branches.values():
            root.wait_stream(branch)
        join.record()

    def sample():
        graph.replay()
        join.synchronize()
        return dict(join_us=elapsed(origin, join),
                    active_us={b: elapsed(begin[b], end[b]) for b in mode},
                    completion_us={b: elapsed(origin, end[b]) for b in mode})
    return graph, sample


def contention(case, seed):
    # As in E2, attention consumes independently materialized slot arrays.
    # Perform real dynamic selection and mapping outside this diagnostic scope.
    case.poison()
    case.prepare()
    case.select(0, 1024)
    case.enqueue("map", 0, 1024)
    case.enqueue("attend", 0, 1024)
    case.verify()
    graphs = {mode: branch_graph(case, mode) for mode in ("A", "B", "AB", "BA")}
    for graph, _ in graphs.values():
        for _ in range(5):
            graph.replay()
    torch.cuda.synchronize()
    rng = random.Random(seed)
    samples = {mode: [] for mode in graphs}
    for _ in range(25):
        order = list(graphs)
        rng.shuffle(order)
        for mode in order:
            samples[mode].append(graphs[mode][1]())
    checked = {}
    for mode, (graph, _) in graphs.items():
        if "A" in mode:
            case.ids.fill_(-2)
        if "B" in mode:
            case.out.fill_(float("nan"))
        graph.replay()
        checked[mode] = case.verify(mode)
    last = {k: median(max(s["completion_us"].values()) for s in v) for k, v in samples.items()}
    return dict(samples=samples, last_completion_median_us=last, replay_sha256=checked)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--e1", type=Path, default=HERE.parents[3] / "level1-rtx5090/shared-baseline")
    p.add_argument("--groups", type=int, nargs="+", default=[32, 128, 512])
    p.add_argument("--preparation", choices=("packed", "e1", "e1-split"), default="packed")
    p.add_argument("--rng-library", type=Path, help="170-SM Philox override for E1 fixture generation")
    a = p.parse_args()
    if any(n < 1 or n >= 1024 for n in a.groups):
        p.error("Group sizes must be in [1, 1023]")
    manifest = json.loads((a.root / "manifest.json").read_text())
    if (manifest["batch"], manifest["rows"]) != (1, 1024) or manifest["status"] not in ("ok", "diagnostic"):
        p.error("Expected a validated B1 Q1024 fixture")
    batch, env = load_e1(a.e1)
    if a.preparation == "packed":
        case = PackedCase(a.root, manifest, batch)
        engines = ("packed", "flashinfer")
    else:
        case = E1Case(a, manifest, batch)
        engines = ("flashinfer",)
    nv.nvmlInit()
    try:
        device = batch.ref.nvml_device(0)[2]
        result = dict(environment=env, preparation=a.preparation,
                      fixture_sha256=manifest["fixture_sha256"],
                      archive_input_match=manifest.get("archive_input_match"), seed=manifest["seed"],
                      length=manifest["length"], rows=1024, batch=1, native=[], rejected=[], e2={})
        for engine in engines:
            case.engine = engine
            schedules = [("whole", 1024)]
            for size in a.groups:
                # Only packed exposes two independent score scratch allocations.
                schedules.extend((s, size) for s in ("serial", "overlap", "dual")
                                 if engine == "packed" or s != "dual")
            for name, size in schedules:
                try:
                    result["native"].append(measure_operator(case, name, size, device))
                except OutputMismatch as error:
                    if name == "whole":
                        raise
                    result["rejected"].append(dict(engine=engine, schedule=name, group_rows=size,
                                                   reason="output_bit_mismatch", **error.args[0]))
                save(a.output, result)
            result["e2"][engine] = contention(case, manifest["seed"])
            save(a.output, result)
        best = min(result["native"], key=lambda r: r["median_us"]["C"])
        result["fastest_tested"] = {k: best[k] for k in ("engine", "schedule", "group_rows", "median_us")}
        save(a.output, result)
        print(result["fastest_tested"])
    finally:
        case.close()
        nv.nvmlShutdown()


if __name__ == "__main__":
    main()

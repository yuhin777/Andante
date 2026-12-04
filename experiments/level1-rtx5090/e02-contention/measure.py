"""SM120 / RTX 5090 E2 contention driver, with raw timings, traces, and independent numerical checks."""
import argparse
import ctypes as C
import gzip
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e01-full-batch"))
import reference as ref

PTR = C.c_void_p
ROWS, KEYS, FIRST, SEED = 128, 8192, 32768 - 128, 712
ORDER = ("A", "B", "AB", "BA")


def checked(value):
    if value:
        raise RuntimeError(f"GPU launcher returned {value}")


def pointers(names):
    class Pointers(C.Structure):
        _fields_ = [(k, PTR) for k in names.split()]

    return Pointers


Index = pointers("q k qs ks w start end ids scratch")
Attention = pointers("q main compressed window_slots compressed_slots window_lengths compressed_lengths out lse")


def sha(tensor):
    raw = tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def write_json(path, data):
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as f:
            json.dump(data, f, separators=(",", ":"), allow_nan=False)
    else:
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def warm(graph, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        for _ in range(64):
            graph.replay()
        torch.cuda.synchronize()


def graph_pair(launch, mode):
    root = torch.cuda.Stream()
    branch = {k: torch.cuda.Stream() for k in mode}
    event = lambda: torch.cuda.Event(enable_timing=True, external=True)
    origin, join = event(), event()
    gate = torch.cuda.Event()
    begin = {k: event() for k in mode}
    end = {k: event() for k in mode}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=root):
        origin.record(root)
        gate.record(root)
        for k in mode:
            s = branch[k]
            s.wait_event(gate)
            begin[k].record(s)
            checked(launch[k](s.cuda_stream))
            end[k].record(s)
        for s in branch.values():
            root.wait_stream(s)
        join.record(root)

    def sample():
        graph.replay()
        join.synchronize()
        return dict(
            join_us=1000 * origin.elapsed_time(join),
            active_us={k: 1000 * begin[k].elapsed_time(end[k]) for k in mode},
            completion_us={k: 1000 * origin.elapsed_time(end[k]) for k in mode},
        )

    return graph, sample


def prepare_fixture():
    x = ref.index_inputs(ROWS, KEYS, FIRST, SEED)
    ids, counts, local, slots, lengths = ref.allocated(ROWS)
    scores = torch.empty_like(ids, dtype=torch.float32)
    ref.index(x, ids, counts, scores)
    ref.check_index(x, ids, counts, scores, FIRST)
    mp, main, main_ref = ref.cache_pool(FIRST + ROWS, SEED + 11)
    ep, compressed, compressed_ref = ref.cache_pool(KEYS, SEED + 13)
    ref.map_ids[(ROWS,)](ids, counts, mp, ep, local, slots, lengths, FIRST, 512, 128, 64)
    mapped = ref.verify_map(ids, counts, mp, ep, local, slots, lengths, FIRST)
    q = (torch.randn(ROWS, 1, 64, 512, device="cuda", generator=ref.gen(SEED + 15)) * 0.25).bfloat16()
    out = torch.empty_like(q)
    lse = torch.empty(ROWS, 64, device="cuda")
    target = torch.empty_like(ids)
    start = torch.zeros_like(counts)
    end = (torch.arange(ROWS, device="cuda", dtype=torch.int32) + FIRST + 1) // 4
    lib = C.CDLL(str(HERE / "build/production.so"))
    lib.scratch_words.restype = C.c_longlong
    scratch = torch.empty(lib.scratch_words(), device="cuda", dtype=torch.float32)
    ix = [x[k] for k in ("q", "k", "q_scales", "k_scales", "weights")] + [start, end, target, scratch]
    at = [q, main, compressed, local, slots, lengths, counts, out, lse]
    return locals()


def production(f, directory, repeats, phases, warm_seconds):
    samples, traces, checks, resources = [], [], {}, {}
    for traced in (False, True):
        name = "trace" if traced else "production"
        lib = C.CDLL(str(HERE / f"build/{name}.so"))
        lib.prepare.argtypes = [Index, Attention]
        checked(lib.prepare(Index(*(t.data_ptr() for t in f["ix"])), Attention(*(t.data_ptr() for t in f["at"]))))
        records = {k: torch.zeros(n, 3, dtype=torch.int64, device="cuda") for k, n in zip("AB", (64, 256))}
        lib.configure_trace.argtypes = [PTR, PTR]
        checked(lib.configure_trace(*(t.data_ptr() for t in records.values())))
        attrs = (C.c_int * 8)()
        checked(lib.resources(attrs))
        resources[name] = dict(zip(("index_dynamic_smem", "index_static_smem", "index_regs",
                                    "attention_dynamic_smem", "attention_static_smem", "attention_regs",
                                    "sm_smem", "sm_regs"), attrs))
        launch = {"A": lib.launch_index, "B": lib.launch_attention}
        for fn in launch.values():
            fn.argtypes = [PTR]
            checked(fn(torch.cuda.current_stream().cuda_stream))
        torch.cuda.synchronize()
        torch.testing.assert_close(f["target"], f["ids"], atol=0, rtol=0)
        checks[name] = ref.attention_oracle(f["q"], f["main_ref"], f["compressed_ref"], f["mapped"], f["out"])
        if not traced:
            oracle_output = f["out"].clone()
            oracle_lse = f["lse"].clone()
        graphs = {mode: graph_pair(launch, mode) for mode in ORDER}
        for _ in range(6):
            for graph, _ in graphs.values():
                graph.replay()
        torch.cuda.synchronize()
        warm(graphs["AB"][0], warm_seconds)
        phases[name] = [time.time_ns()]
        rng = random.Random(20261201)
        for i in range(3 if traced else repeats):
            order = list(ORDER)
            rng.shuffle(order)
            for mode in order:
                if traced:
                    for t in records.values():
                        t.zero_()
                # Independent of sample order, use identical fixture and AB cache warm-up.
                graphs["AB"][0].replay()
                if traced:
                    for t in records.values():
                        t.zero_()
                sample = graphs[mode][1]()
                if traced:
                    traces.append(dict(rep=i, mode=mode, cta={k: records[k].tolist() for k in mode}))
                else:
                    samples.append(dict(rep=i, mode=mode, **sample))
        phases[name].append(time.time_ns())
        for mode, (graph, _) in graphs.items():
            f["target"].fill_(-3)
            f["out"].fill_(float("nan"))
            f["lse"].fill_(float("nan"))
            graph.replay()
            if "A" in mode:
                torch.testing.assert_close(f["target"], f["ids"], rtol=0, atol=0)
            if "B" in mode:
                assert torch.equal(f["out"], oracle_output) and torch.equal(f["lse"], oracle_lse)
    write_json(directory / "production_samples.json", samples)
    write_json(directory / "production_residency.json.gz", traces)
    return dict(resources=resources, oracles=checks, outputs=dict(ids=sha(f["ids"]), attention=sha(oracle_output)),
                operands={k: sha(t) for k, t in {**f["x"], **{k: f[k] for k in
                          ("q", "main", "compressed", "local", "slots", "lengths", "counts", "start", "end")}}.items()
                          if k not in ("q_bounds", "k_bounds", "offset")},
                index_query_sha256=sha(f["x"]["q"]))


def stress_reference(f, sms=None):
    if sms is None:
        sms = torch.cuda.get_device_properties(0).multi_processor_count
    blocks = np.arange(sms, dtype=np.uint32)[:, None]
    lanes = np.arange(32, dtype=np.uint32)[None, :]
    best = np.zeros((sms, 16), dtype=np.uint32)
    for step in range(256):
        i = 16 * step + lanes[:, :16]
        values = (i * np.uint32(1664525) + (blocks + 1) * np.uint32(1013904223)) ^ ((i * np.uint32(2654435761)) >> 13)
        ordered = np.sort(np.concatenate((best, values), axis=1), axis=1)[:, ::-1]
        best = ordered[:, :16]
    slots = f["slots"].cpu().numpy()
    cache = f["compressed"].cpu().numpy().view(np.uint32).reshape(-1)
    gathered = blocks + lanes
    for step in range(1024):
        slot = slots[(blocks + step // 512) % ROWS, step % 512]
        addr = (slot // 64) * (64 * 584 // 4) + (slot % 64) * (576 // 4)
        gathered = (gathered << 5 | gathered >> 27) ^ cache[addr + (lanes * 5 + 3) % 32]
    return [ordered, gathered]


def stress(f, directory, repeats, phases, warm_seconds):
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    lib = C.CDLL(str(HERE / "build/stress.so"))
    reference = stress_reference(f, sms)
    occupancy = C.c_int()
    checked(lib.stress_configure(C.byref(occupancy)))
    assert occupancy.value == 1
    lib.stress_launch.argtypes = [C.c_int] * 4 + [PTR] * 5
    records = torch.zeros(sms, 3, 6, device="cuda", dtype=torch.int64)
    results = torch.zeros(sms, 3, 32, device="cuda", dtype=torch.int32)
    event = lambda: torch.cuda.Event(enable_timing=True, external=True)
    samples, traces = [], []
    for kind, workload in enumerate(("topk", "gather")):
        for nmma in (1, 2):
            graphs = {}
            for mask in (1, 2, 3):
                graph = torch.cuda.CUDAGraph()
                start, end = event(), event()
                with torch.cuda.graph(graph):
                    s = torch.cuda.current_stream()
                    start.record(s)
                    checked(lib.stress_launch(sms, kind, nmma, mask, f["compressed"].data_ptr(),
                                              f["slots"].data_ptr(), records.data_ptr(), results.data_ptr(),
                                              s.cuda_stream))
                    end.record(s)
                graphs[mask] = (graph, start, end)
            for _ in range(6):
                for graph, _, _ in graphs.values():
                    graph.replay()
            warm(graphs[3][0], warm_seconds)
            phase = f"{workload}_1x{nmma}"
            phases[phase] = [time.time_ns()]
            rng = random.Random(20261201)
            for i in range(repeats):
                order = [1, 2, 3]
                rng.shuffle(order)
                for mask in order:
                    graphs[3][0].replay()
                    records.zero_()
                    graph, start, end = graphs[mask]
                    graph.replay()
                    end.synchronize()
                    roles = ([0] if mask & 1 else []) + (list(range(1, nmma + 1)) if mask & 2 else [])
                    data = records.cpu().numpy()[:, roles, :]
                    assert len(set(data[:, 0, 0])) == sms and np.all(data[:, :, 0] == data[:, :1, 0])
                    assert np.all(data[:, :, 3] > data[:, :, 2])
                    if mask == 3:
                        assert np.all(data[:, :, 3].min(axis=1) > data[:, :, 2].max(axis=1))
                    samples.append(dict(workload=workload, mma_warps=nmma, rep=i, mask=mask,
                                        launch_us=1000 * start.elapsed_time(end)))
                    traces.append(dict(workload=workload, mma_warps=nmma, rep=i, mask=mask,
                                       roles=roles, blocks=data.tolist()))
            phases[phase].append(time.time_ns())
            for mask, (graph, _, _) in graphs.items():
                results.fill_(-7)
                graph.replay()
                actual = results.cpu().numpy().view(np.uint32)
                if mask & 1:
                    np.testing.assert_array_equal(actual[:, 0], reference[kind])
                if mask & 2:
                    assert (actual[:, 1:nmma+1] == 16 * 4 * 4096).all()
    write_json(directory / "stress_samples.json", samples)
    write_json(directory / "stress_residency.json.gz", traces)
    return dict(occupancy_ctas_per_sm=occupancy.value, verified_sms=sms, verified_all_overlaps=True,
                validation="Every active lane compared with independent CPU Top16/gather or exact MMA accumulation.")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--warm-seconds", type=float, default=4.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    meta = ref.metadata()
    f = prepare_fixture()
    phases = {}
    prod = production(f, args.output, args.repeats, phases, args.warm_seconds)
    st = stress(f, args.output, args.repeats, phases, args.warm_seconds)
    write_json(args.output / "run.json", dict(environment=meta, seed=SEED, first_query=FIRST,
               rows=ROWS, keys=KEYS, repeats=args.repeats, warm_seconds=args.warm_seconds,
               phase_unix_ns=phases, production=prod, stress=st))


if __name__ == "__main__":
    main()

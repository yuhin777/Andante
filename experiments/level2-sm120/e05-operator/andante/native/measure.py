"""Measure one full B32 fixture. Keep instrumented rows out of the calibrated event time."""
import argparse
import ctypes as ct
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
import pynvml
import torch

import batch
import reference
from generate import MODES
from stock_test import PIN, captured, digest, parse_lse, pointers, require, summary


def stream():
    return ct.c_void_p(torch.cuda.current_stream().cuda_stream)


def capture(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    return graph


def trace_sample(clock):
    trace = clock.cpu().numpy().copy()
    require(np.array_equal(np.sort(trace[0, :, 0]), np.arange(170)) and
            np.all(trace[:, :, 0] == trace[0, :, 0]), "CTA migration or missing SM")
    require(np.all(trace[:, :, 35] >= trace[:, :, 34]), "Invalid wave barrier")
    active = trace.reshape(-1, 36)[:4096]
    require(np.all(np.diff(active[:, 1:], axis=1) >= 0) and
            np.all(active[:, 5:34:4] > active[:, 2:34:4]), "Incomplete row trace")
    require(not trace[-1, 16:, 2:34].any(), "Inactive tail executed")
    return trace


@torch.inference_mode()
def run(k, fixture, libdir, out, expected_lse, arms, repetitions, unaligned):
    torch.backends.cuda.matmul.allow_tf32 = False
    environment = reference.metadata()
    manifest = json.loads((fixture / "manifest.json").read_text())
    ref = manifest["identity"]
    require((ref["batch"], ref["length"], ref["rows_per_request"], ref["seed"])
            == (32, k * 1024, 1024, 713), "Fixture identity")
    require(environment["gpu"] == ref["gpu"] and environment["sms"] == ref["sms"] == 170
            and environment["flashinfer_revision"] == ref["flashinfer_revision"] == PIN, "Hardware or pin")
    case = batch.Batch(32, k * 1024, 713, rows=1024, compact=True)
    require(case.fixture_fingerprints() == ref["fixture_sha256"], "Fixture fingerprint")
    expected = {key: captured(fixture, key, manifest, getattr(case, key)) for key in ("ids", "local", "extra")}
    hashes = ref["replay_hashes"]

    def check_baseline():
        for key, gold in expected.items():
            require(torch.equal(getattr(case, key), gold), f"Regenerated {key} differs")
        require(bool((case.counts == 512).all()) and bool((case.lens == 128).all()), "Entry counts")
        require([batch.digest(x) for x in case.out.chunk(32)] == hashes["output_sha256"], "Reference BF16")

    # Verify the original selection and the complete graph independently of the consumer tests.
    intact = capture(case.full)
    check_baseline()
    print("Verified the original full graph", k, flush=True)
    q, weights = case.prepare()
    case.select(weights)
    case.count_and_map()
    check_baseline()
    del weights
    lse_ref = torch.full((case.nr, 64), float("nan"), device="cuda", dtype=torch.float32)
    stock_args = pointers(q, case.pools[0], case.local, case.pools[1], case.extra, case.lens,
                          case.counts, case.prep.sink, case.out, lse_ref)
    binaries = {filename: checksum for checksum, filename in
                (line.split() for line in (libdir / "binaries.sha256").read_text().splitlines())}
    libraries, records, graphs = {}, {}, {}

    def load(arm):
        filename = f"{arm}.so"
        path = libdir / filename
        require(digest(path) == binaries[filename], f"Library digest {arm}")
        libraries[arm] = ct.CDLL(str(path.resolve()), mode=ct.RTLD_LOCAL)
        return libraries[arm]

    stat = (ct.c_int * 3)()
    stock = load("stock").stock
    stock.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.POINTER(ct.c_int)]
    stock.restype = ct.c_int

    def baseline():
        case.count_and_map()
        require(stock(stock_args, stream(), stat) == 0, "Stock launch")

    case.out.fill_(float("nan"))
    graphs["stock"] = capture(baseline)
    check_baseline()
    require(batch.digest(lse_ref) == expected_lse and bool(torch.isfinite(lse_ref).all()), "Reference FP32 LSE")
    records["stock"] = dict(resources=list(stat))
    output = torch.empty_like(case.out)
    lse = torch.empty_like(lse_ref)
    mapped = torch.empty((case.nr, 640), device="cuda", dtype=torch.int32)
    clock = torch.zeros((25, 170, 36), device="cuda", dtype=torch.int64)
    table = torch.empty((4096, 256), device="cuda", dtype=torch.uint8)
    consumer_q = q
    if unaligned:
        # Offset the consumer by exactly one BF16. Keep stock aligned and
        # preserve the logical shape, order, strides and all input bits.
        backing = torch.empty(q.numel() + 1, device=q.device, dtype=q.dtype)
        consumer_q = backing[1:].view_as(q)
        consumer_q.copy_(q)
    require(consumer_q.data_ptr() % 16 == (2 if unaligned else 0), "Unexpected Q alignment")
    args = pointers(case.ids, consumer_q, *case.tables, *case.pools, case.prep.sink, mapped, output, lse, clock, table)

    def poison(arm):
        output.fill_(float("nan"))
        lse.fill_(float("nan"))
        if arm.startswith("pre") or arm == "pass":
            mapped[:, :128].copy_(case.local)
            mapped[:, 128:].copy_(case.extra)
        else:
            mapped.fill_(-1)

    def verify(arm):
        require(torch.equal(case.ids, expected["ids"]), f"IDs {arm}")
        require(torch.equal(mapped[:, :128], expected["local"]) and
                torch.equal(mapped[:, 128:], expected["extra"]), f"Physical mapping {arm}")
        require(torch.equal(case.out.view(torch.int16), output.view(torch.int16)), f"BF16 {arm}")
        require(torch.equal(lse_ref.view(torch.int32), lse.view(torch.int32)), f"FP32 LSE {arm}")

    for arm in arms:
        launch = load(arm).launch
        launch.argtypes = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_void_p, ct.POINTER(ct.c_int)]
        launch.restype = ct.c_int

        def invoke():
            rc = launch(args, case.length, stream(), stat)
            require(rc == 0 and 0 < stat[0] <= 168 and stat[2] == 1, f"{arm} launch {rc}, {list(stat)}")

        poison(arm)
        graphs[arm] = capture(invoke)
        verify(arm)
        records[arm] = dict(resources=list(stat), shared=67584 if arm in ("one_panel", "late_one") else 98304)
        print("Exact", arm, list(stat), flush=True)

    clocks, order = [], []
    graphs["intact"] = intact
    records["intact"] = {}
    for item in records.values():
        item.update(samples_ms=[], sm_mhz=[])
    pynvml.nvmlInit()
    try:
        _, _, device = reference.nvml_device(0)

        def measure(key):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[key].replay()
            end.record()
            end.synchronize()
            records[key]["samples_ms"].append(start.elapsed_time(end))
            records[key]["sm_mhz"].append(pynvml.nvmlDeviceGetClockInfo(device, pynvml.NVML_CLOCK_SM))

        for _ in range(repetitions):
            measure("intact")
        check_baseline()
        keys = ["stock"] + [arm for arm in arms if arm != "trace"]
        for i in range(repetitions):
            j = (i // 2) % len(keys)
            names = keys[j:] + keys[:j]
            if i % 2:
                names.reverse()
            order.append(names)
            for key in names:
                measure(key)
        if "trace" in arms:
            for _ in range(repetitions):
                measure("trace")
                clocks.append(trace_sample(clock))
    finally:
        pynvml.nvmlShutdown()
    check_baseline()
    require(batch.digest(lse_ref) == expected_lse, "LSE changed")
    for arm in arms:
        poison(arm)
        graphs[arm].replay()
        verify(arm)
        records[arm]["bit_exact"] = True
    out.mkdir(parents=True, exist_ok=True)
    if clocks:
        np.save(out / "clock.npy", np.stack(clocks))
        values = records["trace"]["samples_ms"]
        index = values.index(median(values))
        selected = np.ascontiguousarray(clocks[index], dtype="<u8")
        selected.tofile(out / "trace.bin")
        records["trace"].update(index=index, sha256=sha256(selected).hexdigest())
    for key, rec in records.items():
        rec.update(summary(rec["samples_ms"]))
        print(k, key, rec["median_ms"], rec["mad_ms"], flush=True)
    result = dict(environment=environment, batch=32, context=k*1024, queries=case.nr, topk=512,
                  seed=713, peer_feedback=False, query_offset_bytes=consumer_q.data_ptr() % 16,
                  fixture_sha256=digest(fixture / "manifest.json"),
                  build_sha256=digest(libdir / "sources.sha256"), libraries=binaries, order=order,
                  original_hashes=hashes, ids_sha256=batch.digest(case.ids), lse_sha256=batch.digest(lse),
                  slot_sha256=batch.digest(mapped), output_sha256=[batch.digest(x) for x in output.chunk(32)],
                  resources=["registers", "local bytes", "active CTAs per SM"], results=records)
    (out / "native.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("k", type=int, choices=(128, 256, 512))
    for path in ("fixture", "libdir", "out"):
        p.add_argument(path, type=Path)
    p.add_argument("expected_lse")
    p.add_argument("--arms", nargs="+", choices=MODES, default=["consumer", "trace"])
    p.add_argument("--repetitions", type=int, default=21)
    p.add_argument("--unaligned", action="store_true", help="Check the scalar fallback with a two-byte offset")
    a = p.parse_args()
    if a.repetitions < 3 or a.repetitions % 2 == 0 or len(set(a.arms)) != len(a.arms):
        p.error("Use unique controls and an odd number of at least three samples")
    run(a.k, a.fixture, a.libdir, a.out, parse_lse(a.expected_lse), a.arms, a.repetitions, a.unaligned)

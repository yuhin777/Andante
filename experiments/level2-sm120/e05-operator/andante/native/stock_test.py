"""Time full-grid count/map/attention controls on the archived B32 fixture.

Use the archived stock modules on PYTHONPATH. Run one process per context.
python3 stock_test.py 128 CAPTURE_DIR LIBDIR OUTDIR REFERENCE_LSE_SHA256_OR_JSON

Append --full to pair the stock and weights_pair_vec launchers from preparation
through selection, count, mapping, BF16 output and FP32 LSE. The separate
measure.py driver checks the original intact API. Use a separate output directory
for each interval.
"""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

import numpy as np
import pynvml
import torch

import batch
import reference
from stock_variants import ARMS, HEADERS, PIN, VECTORS, digest


def require(ok, context):
    if not ok:
        raise RuntimeError(context)


def summary(values):
    mid = median(values)
    return dict(median_ms=mid, mad_ms=median(abs(v-mid) for v in values))


def pointers(*tensors):
    require(all(x.is_cuda and x.is_contiguous() for x in tensors), "Device tensor layout")
    return (ct.c_void_p * len(tensors))(*(x.data_ptr() for x in tensors))


def captured(path, name, manifest, target):
    info = manifest["tensors"][name]
    require(info["dtype"] == "<i4" and list(target.shape) == info["shape"], name)
    data = np.fromfile(path / (name + ".bin"), dtype="<i4").reshape(target.shape)
    require(sha256(data).hexdigest() == info["sha256"], f"{name} digest")
    return torch.from_numpy(data).to(target.device)


def parse_lse(source):
    if re.fullmatch("[0-9a-f]{64}", source):
        return source
    data = json.loads(Path(source).read_text())
    expected = data["reference_lse_sha256"]
    require(expected == data["lse_sha256"], "Archived LSE validation failed")
    return expected


@torch.inference_mode()
def measure(k, capture, libdir, out, expected_lse, vector_only=False, full=False, marked=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    env = reference.metadata()
    cap = json.loads((capture / "manifest.json").read_text())
    identity = cap["identity"]
    require((identity["batch"], identity["length"], identity["rows_per_request"], identity["seed"])
            == (32, k*1024, 1024, 713), "Workload mismatch")
    require(env["gpu"] == identity["gpu"] and env["sms"] == identity["sms"] == 170
            and env["flashinfer_revision"] == identity["flashinfer_revision"] == PIN,
            "Wrong board or FlashInfer revision")
    build = json.loads((libdir / "stock_build.json").read_text())
    require(build["flashinfer_revision"] == PIN and build["inputs"] == HEADERS and
            build["variants"]["stock"]["headers"] == HEADERS, "Unverified stock build")
    case = batch.Batch(32, k*1024, 713, rows=1024, compact=True)
    require(case.fixture_fingerprints() == identity["fixture_sha256"], "Fixture mismatch")
    if full:
        arms = ("stock", "weights_pair_vec")
    else:
        query, _ = case.prepare()
        arms = ("stock", "weights_pair", "wave_weights_pair") + VECTORS if vector_only else tuple(
            arm for arm in ARMS if arm in build["variants"])
    require(all(arm in build["variants"] for arm in arms) and "stock" in arms,
            "Missing vector controls or stock")
    tensors = {name: captured(capture, name, cap, getattr(case, name))
               for name in ("ids", "local", "extra")}
    if not full:
        case.ids.copy_(tensors["ids"])
    hashes = identity["replay_hashes"]
    for name, key in (("ids", "ids_sha256"), ("extra", "slots_sha256")):
        require([batch.digest(x) for x in tensors[name].chunk(32)] == hashes[key],
                f"Captured {name} does not match the archived baseline")
    lse = torch.empty((case.nr, 64), device="cuda", dtype=torch.float32)
    def bind(q):
        require(q.dtype == torch.bfloat16 and q.data_ptr() % 16 == 0 and
                tuple(q.shape) == (32768, 1, 64, 512), "Aligned full-head BF16 query")
        return pointers(q, case.pools[0], case.local, case.pools[1], case.extra, case.lens,
                        case.counts, case.prep.sink, case.out, lse)

    fixed_args = None if full else bind(query)
    ref_out = ref_lse = None

    def poison():
        if full:
            case.ids.fill_(-1)
        for x in (case.local, case.extra, case.lens, case.counts):
            x.fill_(-1)
        case.out.fill_(float("nan"))
        lse.fill_(float("nan"))

    def verify(arm):
        nonlocal ref_out, ref_lse
        torch.cuda.synchronize()
        require(all(torch.equal(getattr(case, name), gold) for name, gold in tensors.items()),
                f"IDs or physical mappings differ for {arm}")
        require(bool((case.lens == 128).all()) and bool((case.counts == 512).all()),
                f"Wrong lengths for {arm}")
        if ref_out is None:
            require(arm == "stock", "Stock must run first")
            require([batch.digest(x) for x in case.out.chunk(32)] == hashes["output_sha256"],
                    "Stock BF16 digest mismatch")
            require(batch.digest(lse) == expected_lse and bool(torch.isfinite(lse).all()),
                    "Stock LSE digest mismatch")
            ref_out, ref_lse = case.out.clone(), lse.clone()
        # Integer views also detect a change of sign on a floating-point zero.
        require(torch.equal(case.out.view(torch.int16), ref_out.view(torch.int16)),
                f"BF16 mismatch or incomplete overwrite for {arm}")
        require(torch.equal(lse.view(torch.int32), ref_lse.view(torch.int32)),
                f"LSE mismatch or incomplete overwrite for {arm}")

    if marked and not full:
        raise ValueError("The index interval requires a complete graph")
    markers = {}
    graphs, libs, records = {}, {}, {}
    for arm in arms:
        image = libdir / (arm + ".so")
        require(digest(image) == build["variants"][arm]["library_sha256"], f"Wrong image {arm}")
        lib = libs[arm] = ct.CDLL(str(image.resolve()), mode=ct.RTLD_LOCAL)
        lib.stock.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.POINTER(ct.c_int)]
        lib.stock.restype = ct.c_int
        info = (ct.c_int * 3)()

        def launch(events=None):
            if full:
                # The query belongs to this capture's private allocator pool.
                # Keep it live through the external CUDA launch on this stream.
                if events:
                    events[0].record()
                q, weights = case.prepare()
                if events:
                    events[1].record()
                case.select(weights)
                args = bind(q)
            else:
                args = fixed_args
            if events:
                events[2].record()
            case.count_and_map()
            if events:
                events[3].record()
            stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
            code = lib.stock(args, stream, info)
            if events:
                events[4].record()
            require(code == 0 and info[2] == 1, f"{arm} launch {code}, resource info {list(info)}")

        poison()
        launch()
        verify(arm)
        graph = graphs[arm] = torch.cuda.CUDAGraph()
        if marked:
            markers[arm] = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(5)]
        with torch.cuda.graph(graph):
            launch(markers.get(arm))
        poison()
        graph.replay()
        verify(arm)
        records[arm] = dict(registers=info[0], local_bytes=info[1], occupancy=info[2],
                            samples_ms=[], clocks_mhz=[])
        if marked:
            records[arm]["index_to_output"] = dict(samples_ms=[])
        print("Verified eager and graph", k, arm, list(info), flush=True)

    # Both arms write the same persistent outputs. Poisoning is outside the events.
    for _ in range(3):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    orders = []
    pynvml.nvmlInit()
    try:
        _, _, device = reference.nvml_device(0)
        for rep in range(21):
            offset = 0 if full else (rep // 2) % len(arms)
            order = arms[offset:] + arms[:offset]
            if rep % 2:
                order = order[::-1]
            orders.append(order)
            for name in order:
                if full:
                    poison()
                if marked:
                    begin, index, _, _, end = markers[name]
                else:
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                graphs[name].replay()
                if not marked:
                    end.record()
                end.synchronize()
                if marked:
                    records[name]["index_to_output"]["samples_ms"].append(index.elapsed_time(end))
                records[name]["samples_ms"].append(begin.elapsed_time(end))
                records[name]["clocks_mhz"].append(
                    pynvml.nvmlDeviceGetClockInfo(device, pynvml.NVML_CLOCK_SM))
    finally:
        pynvml.nvmlShutdown()
    for name, record in records.items():
        poison()
        graphs[name].replay()
        verify(name)
        record.update(summary(record["samples_ms"]))
        if marked:
            interval = record["index_to_output"]
            interval.update(summary(interval["samples_ms"]))
        paired = [v-w for v, w in zip(record["samples_ms"], records["stock"]["samples_ms"])]
        record.update(correct=True, minus_stock=summary(paired))
        print(k, name, record["median_ms"], record["mad_ms"], flush=True)
    out.mkdir(exist_ok=True, parents=True)
    audit = dict(environment=env, identity=identity, expected_lse_sha256=expected_lse,
                 actual_lse_sha256=batch.digest(ref_lse), graph_order=orders, results=records,
                 stock_build_sha256=digest(libdir / "stock_build.json"),
                 test_sha256=digest(Path(__file__)), capture_sha256=digest(capture / "manifest.json"),
                 boundary="Frozen IDs through count, map, BF16 output and FP32 LSE in one CUDA graph")
    if full:
        audit.update(boundary="Preparation start through Top-K selection, count, mapping, "
                              "BF16 output and FP32 LSE in one native CUDA graph",
                     api_check="measure.py separately checks the intact original API.")
    if marked:
        audit["index_boundary"] = "External CUDA events before metadata and after BF16 and LSE"
    (out / "stock.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("context", type=int, choices=(128, 256, 512))
    for name in ("capture", "libdir", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("reference_lse")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--vector-only", action="store_true", help="Measure the three matched staging pairs")
    mode.add_argument("--full", action="store_true", help="Pair full stock and weights_pair_vec graphs")
    parser.add_argument("--marked", action="store_true",
                        help="With --full, capture the E4 stage events in a separate run")
    args = parser.parse_args()
    measure(args.context, args.capture, args.libdir, args.output, parse_lse(args.reference_lse),
            args.vector_only, args.full, args.marked)

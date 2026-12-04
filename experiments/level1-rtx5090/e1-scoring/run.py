"""Time a matched native operand-delivery pair and a unique-history single-pass control."""
import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pynvml
import torch
import triton
import triton.language as tl

sys.path.insert(0, os.environ.get("E1_DIR", str(Path(__file__).resolve().parents[1] / "shared-baseline")))
from batch import digest, pack_index
from prep import Prepared
from reference import dequant_index, gen, ordered_head_scores


ROWS = 1024
SEED = 713
PERIOD = 128


def make_fixture(batch, length):
    rows = batch * ROWS
    nkeys = length // 4
    prep = Prepared(batch, ROWS, length - ROWS, SEED, model_seed=SEED + 1_000_000)
    _, _, _, index_q, new_keys, w = prep.run()
    def storage(*shape):
        return torch.empty(shape, dtype=torch.uint8, device="cuda")
    q, qs = storage(rows, 64, 64), storage(rows, 64, 4)
    k, ks = storage(batch * nkeys, 64), storage(batch * nkeys, 4)
    pack_index[(rows * 64,)](index_q, q, qs, rows * 64, rows * 64, 0)
    for b in range(batch):
        keys = torch.randn((1, nkeys, 128), device="cuda", dtype=torch.bfloat16,
                           generator=gen(SEED + 101 + 97 * b))
        offset = b * nkeys
        pack_index[(nkeys,)](keys, k[offset:], ks[offset:], nkeys, nkeys, 0)
    pack_index[(rows // 4,)](new_keys, k, ks, ROWS // 4, nkeys, nkeys - ROWS // 4)
    return q, w, k, ks, qs


def library(path):
    lib = ct.CDLL(str(path.resolve()))
    lib.prepare.argtypes = [ct.c_void_p] * 9 + [ct.c_int] * 3 + [ct.c_bool]
    lib.prepare.restype = ct.c_void_p
    lib.submit.argtypes = [ct.c_void_p, ct.c_void_p]
    lib.submit.restype = ct.c_int
    lib.destroy.argtypes = [ct.c_void_p]
    return lib


class Plan:
    def __init__(self, lib, tensors, visible, on_chip, resident_order):
        q, w, k, ks, qs = tensors
        self.lib, self.handles, self.keep, self.outputs = lib, [], [], []
        rows = len(q)
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        keys_per_request = len(k) // (rows // ROWS)
        start = torch.arange(rows, device="cuda", dtype=torch.int32) // ROWS * keys_per_request
        end = start + visible
        self.keep += [start, end, *tensors]
        chunk = rows if resident_order else 4096
        for offset in range(0, rows, chunk):
            count = min(rows - offset, chunk)
            prefix = ((visible[offset:offset + count].view(-1, 2).amax(1) + 127) // 128).cumsum(
                0, dtype=torch.int32)
            self.keep.append(prefix)
            blocks = min(sms, count // 2)
            output = torch.empty((blocks, 64), dtype=torch.int64, device="cuda")
            self.outputs.append(output)
            args = (q[offset:], w[offset:], k, ks, qs[offset:], start[offset:], end[offset:])
            handle = lib.prepare(*(x.data_ptr() for x in args),
                                 None if resident_order else prefix.data_ptr(), output.data_ptr(),
                                 count, len(k), blocks, on_chip)
            if not handle:
                raise RuntimeError("Scoring launch preparation failed")
            self.handles.append(handle)
        self.submit()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.submit()

    def submit(self):
        stream = torch.cuda.current_stream().cuda_stream
        for h in self.handles:
            ret = self.lib.submit(h, stream)
            if ret:
                raise RuntimeError(f"CUDA launch error {ret}")

    def snapshot(self):
        for output in self.outputs:
            output.fill_(-1)
        self.graph.replay()
        out = torch.cat(self.outputs).cpu().numpy()
        assert np.all(out >= 0)
        return int(out.astype('uint64').sum(dtype='uint64')), hashlib.sha256(out.tobytes()).hexdigest()

    def close(self):
        for h in self.handles:
            self.lib.destroy(h)


def periodic_oracle(tensors, visible, batch):
    q, w, k, ks, qs = tensors
    nkeys = len(k) // batch
    total = 0
    for b in range(batch):
        lo = b * nkeys
        keys = dequant_index(k[lo:lo + PERIOD], ks[lo:lo + PERIOD])
        for row in range(b * ROWS, (b + 1) * ROWS, 64):
            r = slice(row, row + 64)
            dots = (dequant_index(q[r], qs[r]) @ keys.T).clamp_min_(0)
            assert torch.equal(dots, dots.float().double())
            words = ordered_head_scores(dots, w[r]).view(torch.int32).long() & 0xffffffff
            counts = visible[r, None] // PERIOD + (
                torch.arange(PERIOD, device="cuda") < visible[r, None] % PERIOD)
            total += int((words * counts).sum())
    return total % (1 << 64)


@triton.jit
def independent_scores(Q, K, W, V, OUT, nkeys: tl.constexpr, blocks: tl.constexpr,
                       rows_per_request: tl.constexpr, BK: tl.constexpr):
    # Independent dequantized FP16 inputs, dense matmul and explicit ordered head reduction.
    tile = tl.program_id(0)
    row = tl.program_id(1)
    ids = tile * BK + tl.arange(0, BK)
    h = tl.arange(0, 64)
    d = tl.arange(0, 128)
    query = tl.load(Q + row * 8192 + h[:, None] * 128 + d[None, :])
    key = tl.load(K + ((row // rows_per_request) * nkeys + ids[:, None]) * 128 + d[None, :])
    score = tl.maximum(tl.dot(key, tl.trans(query)), 0.)
    even, odd = tl.split(tl.reshape(score, (BK, 32, 2)))
    w0, w1 = tl.split(tl.reshape(tl.load(W + row * 64 + h), (32, 2)))
    pairs = tl.fma(even, w0[None, :], odd * w1[None, :])
    partial = tl.full((BK, 4), 0., tl.float32)
    for i in tl.static_range(8):
        group = tl.broadcast_to(i * 4 + tl.arange(0, 4)[None, :], (BK, 4))
        partial += tl.gather(pairs, group, axis=1)
    lane0, lane1 = tl.split(tl.reshape(partial, (BK, 2, 2)))
    first, second = tl.split(lane0 + lane1)
    words = (first + second).to(tl.uint32, bitcast=True)
    subtotal = tl.sum(tl.where(ids < tl.load(V + row), words, 0).to(tl.int64), axis=0)
    tl.store(OUT + row * blocks + tile, subtotal)


def unique_oracle(tensors, visible, batch):
    q, w, k, ks, qs = tensors
    nkeys = len(k) // batch
    def unpack(packed, scales):
        packed, scales = packed.reshape(-1, 64), scales.reshape(-1, 4)
        dst = torch.empty((len(packed), 128), dtype=torch.float16, device="cuda")
        for row in range(0, len(packed), 16384):
            r = slice(row, row + 16384)
            full = dequant_index(packed[r], scales[r])
            rounded = full.half()
            assert torch.equal(full, rounded.double())
            dst[r] = rounded
        return dst
    dq, dk = unpack(q, qs), unpack(k, ks)
    blocks = nkeys // 64
    out = torch.empty((len(q), blocks), device="cuda", dtype=torch.int64)
    independent_scores[(blocks, len(q))](dq, dk, w, visible, out, nkeys, blocks, ROWS, 64,
                                        enable_fp_fusion=False)
    return int(out.sum()) % (1 << 64)


def key_transfers(batch, length, sms):
    """Count 128-key TMA boxes from the native two-row work iterator."""
    n = [(length - ROWS + i + 1) // 4 for i in range(ROWS)] * batch
    blocks = [math.ceil(max(n[i:i + 2]) / 128) for i in range(0, len(n), 2)]
    pieces = []
    if length == 128 * 1024:
        pieces = blocks
    else:
        for first in range(0, len(blocks), 2048):
            chunk = blocks[first:first + 2048]
            per_cta = math.ceil(sum(chunk) / sms)
            cursor = 0
            for tiles in chunk:
                while tiles:
                    count = min(tiles, per_cta - cursor % per_cta)
                    pieces.append(count)
                    cursor += count
                    tiles -= count
    return dict(full_fetch_boxes=sum(pieces), on_chip_fill_boxes=sum(min(p, 5) for p in pieces),
                work_pieces=len(pieces), bytes_per_box=128 * (64 + 4))


def measure(plans, samples):
    pairs = list(plans.items())
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for event in (begin, end):
        event.record()
    torch.cuda.synchronize()
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        for _, plan in pairs:
            plan.graph.replay()
        torch.cuda.synchronize()
    pynvml.nvmlInit()
    dev = pynvml.nvmlDeviceGetHandleByUUID(str("GPU-" + str(torch.cuda.get_device_properties(0).uuid)))
    values = {name: [] for name in plans}
    clocks = []
    for i in range(samples):
        for name, plan in pairs if i % 2 == 0 else reversed(pairs):
            begin.record()
            plan.graph.replay()
            end.record()
            end.synchronize()
            values[name].append(begin.elapsed_time(end) * 1000)
        clocks.append(pynvml.nvmlDeviceGetClockInfo(dev, pynvml.NVML_CLOCK_SM))
    return values, clocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=(1,32), required=True)
    parser.add_argument("--length-k", type=int, choices=(128,512), required=True)
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--library", type=Path, default=Path("build/scoring.so"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    length, batch = args.length_k * 1024, args.batch
    tensors = make_fixture(batch, length)
    print("fixture ready", flush=True)
    q, w, k, ks, qs = tensors
    nkeys = length // 4
    pk = k.view(batch, nkeys, 64)[:, :PERIOD].repeat(1, nkeys // PERIOD, 1).view_as(k)
    ps = ks.view(batch, nkeys, 4)[:, :PERIOD].repeat(1, nkeys // PERIOD, 1).view_as(ks)
    periodic = q, w, pk, ps, qs
    visible = ((length - ROWS + 1 + torch.arange(ROWS, device='cuda', dtype=torch.int32)) // 4).repeat(batch)
    lib = library(args.library)
    plans = {}
    for name, inputs, chip in [('unique_fetch', tensors, False), ('periodic_fetch', periodic, False),
                               ('periodic_on_chip', periodic, True)]:
        plans[name] = Plan(lib, inputs, visible, chip, length == 128 * 1024)
    print("plans ready", flush=True)
    data, clocks = measure(plans, args.samples)
    result = {name: plan.snapshot() for name, plan in plans.items()}
    assert result['periodic_on_chip'] == result['periodic_fetch'], result
    pc = periodic_oracle(tensors, visible, batch)
    assert pc == result['periodic_fetch'][0], (pc, result)
    print("periodic oracle passed", flush=True)
    uc = unique_oracle(tensors, visible, batch)
    assert uc == result['unique_fetch'][0], (uc, result)
    count = int(visible.long().sum())
    paired = (np.array(data["periodic_fetch"]) - np.array(data["periodic_on_chip"])).tolist()
    record = dict(batch=batch, length=length, rows_per_request=ROWS, visible_scores=count,
                  key_transfers=key_transfers(batch, length, torch.cuda.get_device_properties(0).multi_processor_count),
                  input_sha256={n:digest(t) for n,t in zip(("q","weights","k","ks","qs"),tensors)},
                  score_word_sums={k:str(v[0]) for k,v in result.items()},
                  per_lane_sha256={k:v[1] for k,v in result.items()},
                  independent_unique_sum=str(uc), independent_periodic_sum=str(pc),
                  samples_us=data, paired_fetch_minus_on_chip_us=paired, sm_mhz=clocks)
    for name, vals in data.items():
        p25, med, p75 = np.percentile(vals, [25,50,75])
        record.setdefault("summary", {})[name] = dict(p25_us=p25, median_us=med, p75_us=p75,
                                                       us_per_query=med/(batch*ROWS),
                                                       scores_per_us=count/med)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    for plan in plans.values():
        plan.close()
    print(record["summary"], flush=True)


if __name__ == '__main__':
    main()

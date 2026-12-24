"""CUDA graph fixtures for actual eight-head token-level DSA."""

import ctypes as c
import itertools
import math
import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from dsa import sparse_mla_kernel

SCALE = (1 + 0.0707 * math.log(40)) ** 2 * 192**-0.5
gpu = "cuda"
bf = torch.bfloat16
U8 = torch.uint8
I32 = torch.int32
LIBRARY = Path(os.environ["LITE_LIBRARY"]).resolve()
lib = c.CDLL(str(LIBRARY))
native = lib.index8
native.argtypes = [c.c_void_p] * 8 + [c.c_int] * 6
native.restype = c.c_int


def device():
    props = torch.cuda.get_device_properties(0)
    uuid = "GPU-" + str(props.uuid).removeprefix("GPU-")
    if (
        torch.cuda.device_count() != 1
        or (props.major, props.minor) != (12, 0)
        or props.name != "NVIDIA GeForce RTX 5090"
        or props.multi_processor_count != 170
    ):
        raise ValueError("Expose a single RTX 5090 to the Lite runner")
    if uuid != os.environ.get("EXPECTED_UUID", uuid):
        raise ValueError("GPU UUID does not match EXPECTED_UUID")
    return {
        "gpu": props.name,
        "sms": props.multi_processor_count,
        "uuid": uuid,
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
    }


def index(q, qs, k, ks, w, scr, ids, n, stride, mode=0, valid=0):
    b, length = ids.shape[:2]
    assert (
        n <= stride
        and n in (4096, 8192, 16384, 32768, 65536, 131072)
        and length % 8 == 0
        and scr.numel() >= b * length * n
    )
    assert w.dtype == scr.dtype == torch.float32 and ids.dtype == I32 and q.dtype == k.dtype == U8
    err = native(
        torch.cuda.current_stream().cuda_stream,
        *[t.data_ptr() for t in (q, qs, k, ks, w, scr, ids)],
        b,
        n,
        stride,
        length,
        mode,
        valid or n,
    )
    if err:
        raise RuntimeError(("index8", err))


@triton.jit
def pad32(Q, QS, W, D, K, KS, L, B: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, 512)
    dst = D + row * 2304
    a = tl.load(Q + row * 512 + d)
    tl.store(dst + d, a)
    tl.store(dst + d + 512, 0)
    tl.store(dst + d + 1152, 0)
    tl.store(dst + d + 1664, 0)
    x = tl.arange(0, 32)
    tl.store(dst + 1024 + x, tl.load(QS + row * 32 + x))
    tl.store(dst + 1056 + x, 127)
    tl.store(dst + 1088 + x, tl.load(W + row * 32 + x))
    tl.store(dst + 1120 + x, 0)
    tl.store(dst + 2176 + tl.arange(0, 64), 127)
    tl.store(dst + 2240 + tl.arange(0, 64), 0)
    akey = row // 1024 * R + (row % 1024)
    block = L + (row // 16) * 1088 + row % 16 * 64
    tl.store(block + tl.arange(0, 64), tl.load(K + akey * 64 + tl.arange(0, 64)))
    tl.store(
        block + (16 - row % 16) * 64 + (row % 16) * 4 + tl.arange(0, 4),
        tl.load(KS + akey * 4 + tl.arange(0, 4)),
    )


def pad(q, qs, k, ks, w, d, tail, stride):
    """Pack eight active MXFP4 heads and zero-weight padding into 32 physical lanes."""
    b = q.size(0)
    pad32[(b * 1024,)](q, qs, w.view(U8), d, k, ks, tail, b, stride, num_warps=2)


@triton.jit
def _map(Ids, Mapped, Length: tl.constexpr, Stride: tl.constexpr):
    t = tl.program_id(0)
    i = t * 2048 + tl.arange(0, 2048)
    a = tl.load(Ids + i)
    tl.store(Mapped + i, tl.where(a < 0, -1, a + (t // Length) * Stride))


def main_attn(q, kv, ids, mapped, out, bn=16, nw=2, stages=2):
    b, length = ids.shape[:2]
    if b > 1:
        _map[(b * length,)](ids, mapped, length, kv.shape[1], num_warps=4)
    else:
        mapped = ids
    sparse_mla_kernel[(b * length, 1)](
        q, kv, mapped, None, out, 16, 64, 2048, SCALE, False, 16, bn, num_warps=nw, num_stages=stages
    )


def capture(fn):
    for _ in range(2):
        fn()
    # Both entry points already run on a non-default stream. Use the
    # CUDAGraph API directly to avoid GC and flushing the CUDA allocator
    # before each of the thousands of independent component captures.
    assert torch.cuda.current_stream() != torch.cuda.default_stream()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    try:
        fn()
    finally:
        graph.capture_end()
    return graph


def samples(fn, reps=11, warm=4):
    for _ in range(warm):
        fn()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(reps + 1)]
    for e in events:
        e.record()
    torch.cuda.synchronize()
    events[0].record()
    for event in events[1:]:
        fn()
        event.record()
    torch.cuda.synchronize()
    return [round(a.elapsed_time(b) * 1000, 4) for a, b in itertools.pairwise(events)]


def decode(v, s):
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=gpu)
    vals = lut[torch.stack([v & 15, v >> 4], -1).long()].flatten(-2)
    return vals * torch.exp2(s.float() - 127).repeat_interleave(32, -1)


def verify(q, qs, k, ks, w, scr, ids, mq, kv, out, n):
    b = q.size(0)
    inp = decode(q[0, :16], qs[0, :16])
    key = decode(k[0, :n], ks[0, :n])
    dot = (inp @ key.T).relu()
    weighted = dot[:, 1::2] * w[0, :16, 1::2, None]
    pairs = torch.addcmul(weighted, dot[:, ::2], w[0, :16, ::2, None])
    expected = (pairs[:, 0] + pairs[:, 1]) + (pairs[:, 2] + pairs[:, 3])
    actual = scr.view(-1, n)[:16]
    error = (actual - expected).abs().max().item()
    assert torch.allclose(actual, expected, rtol=1e-5, atol=2e-5), error
    z = []
    for r, first in [(0, 0), (b - 1, 1023)]:
        chosen = ids[r, first].long()
        assert (chosen[1:] > chosen[:-1]).all().item() and chosen.min() >= 0 and chosen.max() < n - 1023 + first
        kv0 = kv[r, chosen].float()
        logits = (mq[r, first].float() @ kv0.T) * SCALE
        y = logits.softmax(-1) @ kv0[:, :512]
        if y.norm().item() == 0:
            assert torch.equal(y, out[r, first].float()), "Failed empty-cache control"
            z.append(0.0)
        else:
            z.append(((y - out[r, first]).norm() / y.norm()).item())
    assert max(z) < 0.02, z
    return {"score_max_abs": error, "attn_rel_l2": z}

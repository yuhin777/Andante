"""Compact ragged routing for the Lite checkpoint, BF16 shared and E4M3 routed."""

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from lite_ops import I32, bf, gpu

fp8 = torch.float8_e4m3fn


@triton.jit
def quantize(X, Y, S, C: tl.constexpr, gate: tl.constexpr):
    g = tl.program_id(0)
    j = g * 128 + tl.arange(0, 128)
    if gate:
        row = (g * 128) // C
        p = j + row * C
        u = tl.load(X + p).to(tl.float32)
        a = u * tl.sigmoid(u) * tl.load(X + p + C)
    else:
        a = tl.load(X + j).to(tl.float32)
    mx = tl.maximum(tl.max(tl.abs(a), 0), 1e-9) / 448.0
    tl.store(S + g, mx)
    tl.store(Y + j, tl.minimum(448.0, tl.maximum(-448.0, a / mx)))


@triton.jit
def grouped(
    A,
    AS,
    B,
    BS,
    Y,
    End,
    Start,
    Order,
    P: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    first: tl.constexpr,
    M: tl.constexpr,
):
    t = tl.program_id(0) // (N // 128)
    if t >= tl.load(End + 63):
        return
    ends = tl.load(End + tl.arange(0, 64))
    e = tl.sum((ends <= t).to(tl.int32), 0)
    step = t - tl.load(End + e - 1, mask=e > 0, other=0)
    row = tl.load(Start + e) + step * M + tl.arange(0, M)
    valid = row < tl.load(Start + e + 1)
    if first:
        x = tl.load(Order + row, mask=valid, other=0) // 6
    else:
        x = row
    pid = tl.program_id(0) % (N // 128)
    col = pid * 128 + tl.arange(0, 128)
    inner = tl.arange(0, 128)
    acc = tl.full((M, 128), 0.0, tl.float32)
    for k in range(K // 128):
        a = tl.load(A + x[:, None] * K + (k * 128 + inner[None, :]), mask=valid[:, None], other=0.0)
        b = tl.load(B + (e * N + col[:, None]) * K + (k * 128 + inner[None, :]))
        sx = tl.load(AS + x * (K // 128) + k, mask=valid, other=0.0)
        sw = tl.load(BS + (e * (N // 128) + pid) * (K // 128) + k)
        acc += tl.dot(a, tl.trans(b), out_dtype=tl.float32) * (sx[:, None] * sw)
    tl.store(Y + row[:, None] * N + col[None, :], acc, mask=valid[:, None])


@triton.jit
def mix(Out, Inv, Prob, Shared, Residual, Y):
    i = tl.program_id(0)
    t = i // 4
    j = i % 4 * 512 + tl.arange(0, 512)
    base = t * 2048 + j
    a = tl.full((512,), 0.0, tl.float32)
    for r in tl.static_range(6):
        p = tl.load(Inv + t * 6 + r)
        w = tl.load(Prob + t * 6 + r)
        a += tl.load(Out + p * 2048 + j).to(tl.float32) * w
    shared = tl.load(Shared + base)
    tl.store(Y + base, tl.load(Residual + base) + (a.to(tl.bfloat16) + shared).to(tl.bfloat16))


def weights(t):
    # Source tensor [experts, out, in]. Cast each block independently.
    e, n, c = t.shape
    v = t.float().view(e, n // 128, 128, c // 128, 128)
    scale = v.abs().amax((2, 4)).clamp_min_(1.0e-9).div_(448.0)
    v.div_(scale[:, :, None, :, None]).clamp_(-448, 448)
    return v.view(e, n, c).to(fp8), scale


def pack(t, width, gate):
    rows = t.size(0)
    val = torch.empty((rows, width), device=gpu, dtype=fp8)
    scale = torch.empty((rows, width // 128), device=gpu)
    quantize[(rows * (width // 128),)](t, val, scale, width, gate, num_warps=1)
    return val, scale


def mlp(x, p):
    up, down = p
    u, v = F.linear(x, up).chunk(2, dim=-1)
    return F.linear(F.silu(u) * v, down)


def forward(x, residual, params, ranges, offsets):
    router, shared, up, down = params
    m = 64
    prob, idx = (F.linear(x.float(), router).softmax(-1)).topk(6, dim=-1, sorted=False)
    labels, order = idx.flatten().int().sort()
    starts = torch.searchsorted(labels, ranges, out_int32=True)
    steps = (starts[1:] - starts[:-1] + m - 1) // m
    ends = steps.cumsum(0, dtype=I32)
    inv = torch.empty_like(offsets).scatter_(0, order, offsets)
    dest = order.int()
    t = x.shape[0] * 6

    def prod(a, w, n, k, first):
        y = torch.empty((t, n), dtype=bf, device=gpu)
        grouped[((triton.cdiv(t, m) + 63) * (n // 128),)](
            *a, *w, y, ends, starts, dest, t, n, k, first, m, num_stages=3, num_warps=4
        )
        return y

    uv = prod(pack(x, 2048, False), up, 2816, 2048, True)
    g = pack(uv, 1408, True)
    del uv
    result = prod(g, down, 2048, 1408, False)
    common = mlp(x, shared)
    y = torch.empty_like(x)
    mix[(x.shape[0] * 4,)](result, inv, prob, common, residual, y, num_warps=4)
    return y

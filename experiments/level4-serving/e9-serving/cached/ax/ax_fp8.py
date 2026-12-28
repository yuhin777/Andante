"""A.X-K2 partial FP8 scenario. Only the routed experts use block FP8."""

import gc

import torch
from torch.nn import functional as F
import triton
import triton.language as tl

import ax_common as ax
from ax_common import D, E, K, INTERMEDIATE, gpu

fp8 = torch.float8_e4m3fn


@triton.jit
def _act(X, Y, S, WIDTH: tl.constexpr, GATE: tl.constexpr):
    r = tl.program_id(0)
    j = tl.program_id(1) * 1024 + tl.arange(0, 1024)
    if GATE:
        a = tl.load(X + r * (2 * WIDTH) + j).to(tl.float32)
        b = tl.load(X + r * (2 * WIDTH) + WIDTH + j).to(tl.float32)
        x = a * tl.sigmoid(a) * b
    else:
        x = tl.load(X + r * WIDTH + j).to(tl.float32)
    groups = tl.reshape(x, (8, 128))
    scales = tl.maximum(tl.max(tl.abs(groups), 1), 1.e-9) / 448.
    vals = tl.reshape(groups / scales[:, None], (1024,))
    tl.store(Y + r * WIDTH + j, tl.maximum(-448., tl.minimum(448., vals)))
    tl.store(S + r * (WIDTH // 128) + tl.program_id(1) * 8 + tl.arange(0, 8), scales)


@triton.jit
def _grouped(A, AS, W, WS, OUT, STARTS, ORDER, N: tl.constexpr, C: tl.constexpr,
             NT: tl.constexpr, UP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    expert = tl.program_id(1)
    pid = tl.program_id(0)
    m = (pid % NT) * BM + tl.load(STARTS + expert)
    end = tl.load(STARTS + expert + 1)
    if m >= end:
        return
    out_rows = m + tl.arange(0, BM)
    valid = out_rows < end
    cols = (pid // NT) * BN + tl.arange(0, BN)
    if UP:
        rows = tl.load(ORDER + out_rows, mask=valid, other=0) // 8
    else:
        rows = out_rows
    # A full gate/up tensor has more than 2^31 elements.
    base = W + expert.to(tl.int64) * (N * C)
    inner = tl.arange(0, 128)
    acc = tl.full((BM, BN), 0., tl.float32)
    for k in range(0, C // 128):
        a = tl.load(A + rows[:, None] * C + (k * 128 + inner[None, :]), mask=valid[:, None], other=0.)
        w = tl.load(base + cols[:, None] * C + (k * 128 + inner[None, :]))
        sx = tl.load(AS + rows * (C // 128) + k, mask=valid, other=0.)
        sw = tl.load(WS + (expert * (N // 128) + pid // NT // (128 // BN)) * (C // 128) + k)
        prod = tl.dot(a, tl.trans(w), out_dtype=tl.float32)
        acc += prod * (sx[:, None] * sw)
    tl.store(OUT + out_rows[:, None] * N + cols[None, :], acc, mask=valid[:, None])


def weight(n, c):
    w = torch.empty((E, n, c), device=gpu, dtype=fp8)
    s = torch.empty((E, n // 128, c // 128), device=gpu, dtype=torch.float32)
    for i in range(0, E, 4):
        row = ax.rand(4, n, c, scale=c**-0.5).float().view(4, n // 128, 128, c // 128, 128)
        scale = row.abs().amax((2, 4)).clamp_min_(1.e-9).div_(448.)
        s[i:i + 4].copy_(scale)
        row.div_(scale[:, :, None, :, None]).clamp_(-448, 448)
        w[i:i + 4].copy_(row.view(4, n, c))
        del row
    return w, s


def dequant(pair, chosen):
    w, s = pair
    _, n, c = w.shape
    vals = w.view(torch.uint8).index_select(0, chosen).view(fp8).float()
    vals.view(-1, n // 128, 128, c // 128, 128).mul_(s[chosen][:, :, None, :, None])
    return vals


def quant(x, gate):
    rows, width = x.shape
    width //= 2 if gate else 1
    packed = torch.empty((rows, width), device=gpu, dtype=fp8)
    scales = torch.empty((rows, width // 128), device=gpu)
    _act[(rows, width // 1024)](x, packed, scales, width, gate)
    return packed, scales


def ffn_fp8(t, d):
    residual = ax.rand(t, D)
    gate, down = ax.mat(D, INTERMEDIATE * 2), ax.mat(INTERMEDIATE, D)
    w1, w2 = ax.mat(D, 16), ax.mat(16, D)
    router = ax.rand(E, D, scale=D**-0.5, kind=torch.float32)
    bias = torch.zeros(E, device=gpu)

    def route():
        x = ax.rms(residual)
        x = x * torch.sigmoid(F.silu(x @ w1.T) @ w2.T)
        scores = (x.float() @ router.T).sigmoid()
        shifted = scores + bias
        group = shifted.view(t, 8, 32).topk(2, 2, sorted=False).values.sum(2)
        chosen = group.topk(4, 1, sorted=False).indices
        mask = torch.zeros_like(group, dtype=torch.bool).scatter_(1, chosen, True)
        idx = (shifted.view(t, 8, 32).masked_fill(~mask[:, :, None], -torch.inf)
               .view(t, E).topk(K, 1, sorted=False).indices)
        prob = scores.gather(1, idx)
        prob = prob * (2.5 / prob.sum(1, keepdim=True))
        return x, idx, prob

    def shared(x):
        u, v = (x @ gate.T).chunk(2, dim=-1)
        return (F.silu(u) * v) @ down.T

    ref = route()[1]
    counts = torch.bincount(ref.flatten(), minlength=E)
    cap = int(counts.max())
    ranges = torch.arange(E + 1, device=gpu, dtype=torch.int32)
    offsets = torch.arange(t * K, device=gpu, dtype=torch.int32)
    # Fix only the launch bound for this input. Each captured call reroutes and scatters.
    d.update(max_load=cap, min_load=int(counts.min()),
             allocated_weight_gib=(3 * D * E * INTERMEDIATE * (1 + 4 / 16384)) / 2**30)
    up = weight(2 * INTERMEDIATE, D)
    wo = weight(D, INTERMEDIATE)

    def forward(bm, bn, stages):
        x, idx, prob = route()
        labels, order = idx.flatten().int().sort()
        starts = torch.searchsorted(labels, ranges, out_int32=True)
        inv = torch.empty_like(offsets).scatter_(0, order, offsets)
        order32 = order.int()
        grids = triton.cdiv(cap, bm)

        def product(a, w, n, c, first):
            y = torch.empty((t * K, n), device=gpu, dtype=ax.dtype)
            _grouped[(grids * (n // bn), E)](*a, *w, y, starts, order32, n, c, grids, first, bm, bn,
                                             num_stages=stages, num_warps=4)
            return y

        uv = product(quant(x, False), up, 2 * INTERMEDIATE, D, True)
        g = quant(uv, True)
        del uv
        result = product(g, wo, D, INTERMEDIATE, False)
        out = torch.empty_like(x)
        ax.gather_sum[(t, D // 256)](result, inv, prob, shared(x), residual, out, D)
        return out, idx, inv

    def check(bm, bn, stages):
        out, ids, inv = forward(bm, bn, stages)
        assert torch.equal(ids, ref)
        assert torch.equal(ref.flatten().sort().values[inv.long()], ref.flatten())
        assert inv.unique().numel() == t * K and out.isfinite().all().item()
        x, idx, prob = route()
        # Compare eight routed paths for one row to independent FP32
        # matvecs on the same dequantized weights, without activation FP8.
        sel = idx[0]
        u, v = (dequant(up, sel) @ x[0].float()).chunk(2, -1)
        routed = (dequant(wo, sel) @ (F.silu(u) * v).unsqueeze(-1)).squeeze(-1)
        oracle = (routed * prob[0, :, None]).sum(0) + shared(x[:1])[0].float() + residual[0].float()
        rel = ((out[0].float() - oracle).norm() / oracle.norm()).item()
        assert rel < .12, rel
        return rel

    return forward, check


def timed_experts(t, d):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    run, check = ffn_fp8(t, d)
    d["moe_setup_gib"] = torch.cuda.max_memory_allocated() / 2**30
    cases = [(32, 128, 3), (64, 128, 3), (64, 64, 3)]
    probes = []
    for bm, bn, stages in cases:
        err = check(bm, bn, stages)
        observation = ax.time_one(lambda cfg=(bm, bn, stages): lambda: run(*cfg))
        observation.update(bm=bm, bn=bn, stages=stages, first_row_rel_l2=err)
        probes.append(observation)
    d["candidates"] = probes
    return min(probes, key=lambda x: x["median_us"])

"""Synthetic A.X-K2 components outside sparse attention. Time one graph at a time."""

import gc
from statistics import median

import torch
from torch.nn import functional as F
import triton
import triton.language as tl

D, E, K, INTERMEDIATE, H = 7168, 256, 8, 2048, 64
dtype = torch.bfloat16
gpu = "cuda"


def rand(*shape, scale=1., kind=dtype):
    return torch.empty(shape, device=gpu, dtype=kind).normal_(std=scale)


def mat(d, n):
    return rand(n, d, scale=d**-0.5)


def rms(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1.e-6)


@triton.jit
def pack_mx(x, q, s):
    p = tl.program_id(0)
    x0 = tl.load(x + p * 1024 + tl.arange(0, 1024)).to(tl.float32)
    groups = tl.reshape(x0, (32, 32))
    peak = tl.max(tl.abs(groups), 1)
    exponent = tl.ceil(tl.log2(tl.maximum(peak, 6.0 * (2.0 ** -126)) / 6.0))
    vals = tl.reshape(groups * tl.exp2(-exponent[:, None]), (512, 2))
    a, b = tl.split(vals)
    byte = tl.inline_asm_elementwise(
        asm="{ .reg .b8 a; cvt.rn.satfinite.e2m1x2.f32 a, $2, $1; mov.b32 $0, {a,0,0,0}; }",
        constraints="=r,f,f", args=[a, b], dtype=tl.int32, is_pure=True, pack=1)
    tl.store(q + p * 512 + tl.arange(0, 512), byte.to(tl.uint8))
    tl.store(s + p * 32 + tl.arange(0, 32), (exponent + 127).to(tl.uint8))


@triton.jit
def gather_sum(y, positions, weights, shared, residual, result, WIDTH: tl.constexpr):
    token = tl.program_id(0)
    offsets = tl.program_id(1) * 256 + tl.arange(0, 256)
    acc = tl.full((256,), 0., tl.float32)
    for j in tl.static_range(8):
        index = tl.load(positions + token * 8 + j)
        w = tl.load(weights + token * 8 + j)
        acc += w * tl.load(y + index * WIDTH + offsets).to(tl.float32)
    ptr = token * WIDTH + offsets
    acc += tl.load(shared + ptr).to(tl.float32)
    acc += tl.load(residual + ptr).to(tl.float32)
    tl.store(result + ptr, acc)


def prep(t):
    x = rand(t, D)
    w1, w2 = mat(D, 16), mat(16, D)
    qa, qgate, kv, key = mat(D, 1536), mat(3072, H * 320), mat(D, 576), rand(H, 128, 512, scale=512**-0.5)
    iq, ik, iw = mat(1536, H * 128), mat(D, 128), mat(D, H)
    gain = torch.ones(128, device=gpu, dtype=dtype)
    bias = torch.zeros_like(gain)
    h = torch.ones((1, 1), device=gpu)
    for _ in range(7):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    had = (h * 128**-0.5).bfloat16()
    # Both contexts use the same synthetic suffix work at the 256K endpoint.
    theta = torch.arange(261120, 262144, device=gpu, dtype=torch.float32).repeat(t // 1024)[:, None, None]
    theta = theta * 1e6**(-torch.arange(32, device=gpu).float() / 32)
    cos, sin = theta.cos().bfloat16(), theta.sin().bfloat16()

    def rotate(y):
        a, b = y[..., ::2], y[..., 1::2]
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

    def pack(n):
        return (torch.empty(n, 64, device=gpu, dtype=torch.uint8),
                torch.empty(n, 4, device=gpu, dtype=torch.uint8))

    qbuf, kbuf = pack(t * H), pack(t)
    kvbuf = torch.empty(t, 656, device=gpu, dtype=torch.uint8)

    def forward():
        a = rms(x)
        a = a * torch.sigmoid(F.silu(a @ w1.T) @ w2.T)
        lora = a @ qa.T
        norm = rms(lora)
        qg = (torch.cat((norm, lora), dim=-1) @ qgate.T).view(t, H, 320)
        main = torch.bmm(qg[..., :128].transpose(0, 1), key).transpose(0, 1)
        query = torch.cat((main, rotate(qg[..., 128:192])), dim=-1)
        cache = a @ kv.T
        latent = rms(cache[:, :512].contiguous()).view(t, 4, 128).float()
        sc = torch.exp2(torch.ceil(torch.log2(latent.abs().amax(2).clamp_min(1.e-4) / 448.)))
        kvbuf[:, :512].copy_((latent / sc[..., None]).to(torch.float8_e4m3fn).view(torch.uint8).view(t, 512))
        kvbuf[:, 512:528].copy_(sc.view(torch.uint8))
        kvbuf[:, 528:].copy_(rotate(cache[:, None, 512:]).view(t, 64).view(torch.uint8))
        q = (norm @ iq.T).view(t, H, 128)
        k = F.layer_norm(a @ ik.T, (128,), gain, bias).view(t, 1, 128)
        for z, buf in ((q, qbuf), (k, kbuf)):
            z = torch.cat((rotate(z[..., :64]), z[..., 64:]), dim=-1).view(-1, 128) @ had
            pack_mx[(z.numel() // 1024,)](z, *buf)
        weights = (a @ iw.T).float() * (H * 128)**-0.5
        return query, qg[..., 192:], weights

    return forward


def finish(t):
    y = rand(t, H, 512)
    residual, gate = rand(t, D), rand(t, H, 128)
    value, proj = rand(H, 512, 128, scale=512**-0.5), mat(H * 128, D)

    def forward():
        a = torch.bmm(y.transpose(0, 1), value).transpose(0, 1)
        act = (a * gate.sigmoid()).reshape(t, H * 128)
        return residual + act @ proj.T

    return forward


def dense(t):
    residual = rand(t, D)
    gate, down = mat(D, 2 * 18432), mat(18432, D)

    def forward():
        u, v = (rms(residual) @ gate.T).chunk(2, dim=-1)
        return residual + (F.silu(u) * v) @ down.T

    return forward


def endpoints(t):
    table, lm = rand(163840, D), mat(D, 163840)
    idx = torch.randint(163840, (t,), device=gpu)
    y = rand(t, D)

    def forward():
        embed = F.embedding(idx, table)
        logits = rms(y[1023::1024].contiguous()) @ lm.T
        return embed, logits.argmax(-1)

    return forward


def time_one(builder):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    op = builder()
    for _ in range(3):
        op()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        z = op()
    for _ in range(7):
        graph.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(21 + 1)]
    for e in events:
        e.record()
    torch.cuda.synchronize()
    events[0].record()
    for e in events[1:]:
        graph.replay()
        e.record()
    torch.cuda.synchronize()
    for part in z if isinstance(z, tuple) else (z,):
        if part.is_floating_point():
            assert part.isfinite().all().item()
    obs = [a.elapsed_time(b) * 1e3 for a, b in zip(events, events[1:])]
    peak = torch.cuda.max_memory_allocated() / 2**30
    assert peak < 29, peak
    return dict(median_us=median(obs), samples_us=obs, peak_gib=peak,
                reserved_gib=torch.cuda.max_memory_reserved() / 2**30)

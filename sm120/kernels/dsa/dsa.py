"""DSA operands, contract shapes, ID mapping and sparse attention."""
from dataclasses import dataclass, replace
import hashlib
import math

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class Contract:
    model: str
    revision: str
    index_heads: int
    heads: int
    k: int
    ratio: int
    local: int
    rope: int
    scale: float
    max_context: int
    fp4: bool


CONTRACTS = {
    "glm": Contract("zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
                    32, 64, 512, 4, 0, 0, 256**-0.5, 1048576, False),
    "ernie": Contract("baidu/ERNIE-5.5-Flash-Preview", "32b76b6af10728554292bfc0f53e5dbb827109b4",
                      64, 64, 2048, 1, 128, 64, 256**-0.5, 1048576, True),
    "kimi": Contract("moonshotai/Kimi-K3.1-Pro", "80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
                     32, 96, 2048, 1, 0, 64, 192**-0.5, 1048576, True),
}

CONTRACTS["glm_mxfp4"] = replace(CONTRACTS["glm"], fp4=True)


@triton.jit
def map_ids_kernel(idx, mapped, H: tl.constexpr, Q: tl.constexpr, K: tl.constexpr,
                   RATIO: tl.constexpr, LOCAL: tl.constexpr, STRIDE: tl.constexpr,
                   BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    visible = H - Q + row + 1
    pool = tl.maximum(visible - LOCAL, 0) // RATIO
    count = tl.minimum(pool, K)
    remote = count * RATIO
    tail = visible - pool * RATIO
    group = tl.load(idx + row * K + col // RATIO, mask=col < remote, other=0)
    token = tl.where(col < remote, group * RATIO + col % RATIO,
                     tl.where(col < remote + tail, pool * RATIO + col - remote, -1))
    tl.store(mapped + row * STRIDE + col, token, mask=col < STRIDE)


@triton.jit
def sparse_mla_kernel(q, kv, ids, sink, output, HEADS: tl.constexpr, ROPE: tl.constexpr,
                      K: tl.constexpr, SCALE: tl.constexpr, SINK: tl.constexpr,
                      BH: tl.constexpr, BN: tl.constexpr):
    """One query and one head tile; gather the shared latent once per KV tile."""
    row = tl.program_id(0)
    head = tl.program_id(1) * BH + tl.arange(0, BH)
    dim = tl.arange(0, 512)
    stride: tl.constexpr = 512 + ROPE
    qbase = (row * HEADS + head) * stride
    qm = tl.load(q + qbase[:, None] + dim[None, :])
    if ROPE:
        tail = tl.arange(0, ROPE)
        qr = tl.load(q + qbase[:, None] + 512 + tail[None, :])
    if SINK:
        m = tl.load(sink + head)
        z = tl.full((BH,), 1.0, tl.float32)
    else:
        m = tl.full((BH,), -float("inf"), tl.float32)
        z = tl.full((BH,), 0.0, tl.float32)
    acc = tl.full((BH, 512), 0.0, tl.float32)
    for tile in range(triton.cdiv(K, BN)):
        slot = tile * BN + tl.arange(0, BN)
        token = tl.load(ids + row * K + slot, mask=slot < K, other=-1)
        valid = token >= 0
        base = tl.maximum(token, 0) * stride
        latent = tl.load(kv + base[:, None] + dim[None, :], mask=valid[:, None], other=0)
        score = tl.dot(qm, tl.trans(latent))
        if ROPE:
            kr = tl.load(kv + base[:, None] + 512 + tail[None, :],
                         mask=valid[:, None], other=0)
            score = tl.dot(qr, tl.trans(kr), score)
        score = tl.where(valid[None, :], score * SCALE, -float("inf"))
        mx = tl.maximum(m, tl.max(score, axis=1))
        mx = tl.where(mx == -float("inf"), 0.0, mx)
        p = tl.exp(score - mx[:, None])
        last = tl.exp(m - mx)
        z = z * last + tl.sum(p, axis=1)
        acc = acc * last[:, None] + tl.dot(p.to(tl.bfloat16), latent)
        m = mx
    out = acc / tl.maximum(z, 1.e-30)[:, None]
    tl.store(output + ((row * HEADS + head) * 512)[:, None] + dim[None, :], out)


def index_inputs(shape, fp4):
    if fp4:
        data = torch.randint(0, 256, (*shape, 64), device="cuda", dtype=torch.uint8)
        exp = torch.randint(126, 129, (*shape, 4), device="cuda", dtype=torch.uint8)
        return data, exp.view(torch.int32).squeeze(-1)
    data = torch.randint(-7, 8, (*shape, 128), device="cuda", dtype=torch.int8)
    return data.to(torch.float8_e4m3fn), None


def paired_index_inputs(shape, fp4, seed):
    """Quantize one format-independent dyadic source; allocate no dense logits."""
    rows = math.prod(shape)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    width = 64 if fp4 else 128
    dtype = torch.uint8 if fp4 else torch.float8_e4m3fn
    data = torch.empty((rows, width), dtype=dtype, device="cuda")
    scales = torch.empty(rows, dtype=torch.int32 if fp4 else torch.float32, device="cuda")
    cut = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5., float("inf")], device="cuda")
    sampled = hashlib.sha256()
    for start in range(0, rows, 8192):
        count = min(8192, rows-start)
        raw = torch.randint(-32, 33, (count, 4, 32), device="cuda", generator=gen,
                            dtype=torch.int8)
        exponents = torch.randint(-1, 2, (count, 4), device="cuda", generator=gen,
                                  dtype=torch.int8)
        operands = raw.float() * torch.exp2(exponents.float() - 3)[..., None]
        if start == 0 or start+count == rows:
            sampled.update(operands[[0, -1]].cpu().numpy().tobytes())
        if fp4:
            amax = operands.abs().amax(-1)
            exponent = torch.ceil(torch.log2(amax.clamp_min(2**-120) / 6))
            normalized = operands * torch.exp2(-exponent)[..., None]
            mag = normalized.abs().contiguous()
            # Round to nearest E2M1, ties to the even code.
            codes = torch.bucketize(mag, cut, out_int32=True)
            codes += ((codes & 1) != 0) & (mag == cut[codes.long()])
            codes = (codes | ((normalized < 0).int() << 3)).to(torch.uint8).view(count, 128)
            data[start:start+count] = codes[:, ::2] | (codes[:, 1::2] << 4)
            scales[start:start+count] = (exponent + 127).to(torch.uint8).view(torch.int32).view(-1)
        else:
            raw_row = operands.view(count, 128)
            exponent = torch.ceil(torch.log2(raw_row.abs().amax(-1).clamp_min(2**-120) / 448))
            scale = torch.exp2(exponent)
            data[start:start+count] = (raw_row / scale[:, None]).to(torch.float8_e4m3fn)
            scales[start:start+count] = scale
    return data.view(*shape, width), scales.view(*shape), sampled.hexdigest()


def unpack(data, scale, fp4):
    if not fp4:
        return data.float() if scale is None else data.float() * scale[..., None]
    code = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2)
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=data.device)
    sign = torch.where(code >= 8, -1., 1.)
    # Unsqueeze keeps a contiguous byte view for both row and query-head slices.
    exp = scale.unsqueeze(-1).view(torch.uint8).reshape(*scale.shape, 4)
    return (lut[(code & 7).long()] * sign
            * torch.exp2(exp.float() - 127).repeat_interleave(32, dim=-1))

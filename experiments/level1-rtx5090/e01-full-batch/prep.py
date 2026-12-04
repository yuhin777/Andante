"""Full-sized V4-Flash CSA projections and overlapping learned compression on SM120."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _normalize_rotate(x, weight, cosine, sine, output, width: tl.constexpr,
                      heads: tl.constexpr, rows: tl.constexpr, norm: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, width)
    ptr = x + row * width
    value = tl.load(ptr + lane).to(tl.float32)
    if norm:
        scale = tl.rsqrt(tl.sum(value * value, axis=0) / width + 1e-6)
        factor = tl.load(weight + lane).to(tl.float32) * scale
        value = (value * factor).to(tl.bfloat16).to(tl.float32)
    partner = tl.gather(value, lane ^ 1, axis=0)
    angle = (row // heads % rows) * 32 + (lane % 64) // 2
    rotated = value * tl.load(cosine + angle) + tl.where(lane % 2 == 0, -partner, partner) * tl.load(sine + angle)
    tl.store(output + row * width + lane, tl.where(lane >= width - 64, rotated, value))


@triton.jit
def _pool(projected, previous, bias, output, groups: tl.constexpr, width: tl.constexpr):
    # Each gate is normalized over eight tokens independently for each feature.
    group = tl.program_id(0)
    batch = tl.program_id(1)
    token = tl.arange(0, 8)[:, None]
    lane = tl.program_id(2) * 32 + tl.arange(0, 32)[None, :]
    half = tl.where(token < 4, 0, width)
    position = group * 4 + token - 4
    offset = ((batch * groups * 4 + position) * 4 * width + half + lane)
    prior = (batch * 4 + token % 4) * 4 * width + half + lane
    kv = tl.load(projected + offset, position >= 0, 0.) + tl.load(previous + prior, position < 0, 0.)
    gate = tl.load(projected + offset + 2 * width, position >= 0, 0.) + tl.load(previous + prior + 2 * width, position < 0, 0.)
    gate += tl.load(bias + (token % 4) * 2 * width + half + lane)
    p = tl.exp(gate - tl.max(gate, axis=0)[None, :])
    result = tl.sum(p * kv, axis=0) / tl.sum(p, axis=0)
    tl.store(output + (batch * groups + group) * width + lane, result)


def angles(positions):
    base, original, factor = 160000., 65536, 16.
    def correction(rotations):
        return 64 * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))
    low, high = math.floor(correction(32)), math.ceil(correction(1))
    index = torch.arange(32, device="cuda", dtype=torch.float32)
    ramp = ((index - low) / (high - low)).clamp(0, 1)
    frequency = (1 - ramp + ramp / factor) / base ** (index / 32)
    phase = positions[:, None] * frequency
    return phase.cos().contiguous(), phase.sin().contiguous()


class Prepared:
    """Seeded single-layer workload with resident history and shared model weights."""

    def __init__(self, batch, rows, first, seed, *, model_seed=None):
        if rows % 4 or first < 4 or first % 4:
            raise ValueError("The cached chunk must start and end on four-token boundaries")
        self.batch, self.rows = batch, rows
        self.tokens = batch * rows
        rng = torch.Generator(device="cuda").manual_seed(seed if model_seed is None else model_seed)

        def random(shape, dtype=torch.bfloat16, generator=rng):
            return torch.randn(shape, device="cuda", dtype=torch.float32, generator=generator).to(dtype)

        def matrix(input_dim, output_dim):
            return (random((output_dim, input_dim)) * input_dim ** -0.5).contiguous()

        if model_seed is None:
            self.hidden = random((self.tokens, 4096))
            previous = random((batch * 4, 4096))
        else:
            self.hidden = torch.empty((self.tokens, 4096), device="cuda", dtype=torch.bfloat16)
            previous = torch.empty((batch * 4, 4096), device="cuda", dtype=torch.bfloat16)
            for request in range(batch):
                stream = torch.Generator(device="cuda").manual_seed(seed + 97 * request)
                self.hidden[request * rows:(request + 1) * rows] = random((rows, 4096), generator=stream)
                previous[request * 4:(request + 1) * 4] = random((4, 4096), generator=stream)
            self.request0_previous_hidden = previous[:4].clone()

        self.q_a, self.q_b = matrix(4096, 1024), matrix(1024, 64 * 512)
        self.kv, self.q_index = matrix(4096, 512), matrix(1024, 64 * 128)
        self.head_weights = matrix(4096, 64)
        self.sink = random((64,), torch.float32)
        self.gains = {width: torch.ones(width, device="cuda") for width in (128, 512, 1024)}
        self.positions = torch.arange(first, first + rows, device="cuda")
        self.rope = angles(self.positions)
        self.group_rope = angles(self.positions[::4])
        h = torch.ones((1, 1), device="cuda")
        for _ in range(7):
            h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
        self.hadamard = (h / math.sqrt(128)).bfloat16()
        self.compressors = {}
        for width in (128, 512):
            weights = matrix(4096, 4 * width)
            previous_kv_gate = torch.mm(previous, weights.T, out_dtype=torch.float32)
            self.compressors[width] = weights, previous_kv_gate, random((4, 2 * width), torch.float32)

    def _rotate(self, value, width, heads, rows, rope, norm):
        out = torch.empty_like(value)
        _normalize_rotate[(value.numel() // width,)](
            value, self.gains[width], *rope, out, width, heads, rows, norm)
        return out

    def _compress(self, width):
        weights, previous, bias = self.compressors[width]
        values = torch.mm(self.hidden, weights.T, out_dtype=torch.float32)
        out = torch.empty((self.batch, self.rows // 4, width), device="cuda", dtype=torch.bfloat16)
        _pool[(self.rows // 4, self.batch, width // 32)](
            values, previous, bias, out, self.rows // 4, width)
        return self._rotate(out, width, 1, self.rows // 4, self.group_rope, True)

    def run(self):
        latent = torch.nn.functional.rms_norm(self.hidden @ self.q_a.T, (1024,), eps=1e-6)
        q = self._rotate(latent @ self.q_b.T, 512, 64, self.rows, self.rope, True)
        local = self._rotate(self.hidden @ self.kv.T, 512, 1, self.rows, self.rope, True)
        index = self._rotate(latent @ self.q_index.T, 128, 64, self.rows, self.rope, False)
        index = index.reshape(-1, 128) @ self.hadamard
        weights = ((self.hidden @ self.head_weights.T) * (128 * 64) ** -0.5).float()
        return (q.view(self.tokens, 1, 64, 512), local.view(self.batch, self.rows, 512),
                self._compress(512), index.view(self.tokens, 64, 128),
                self._compress(128) @ self.hadamard, weights)

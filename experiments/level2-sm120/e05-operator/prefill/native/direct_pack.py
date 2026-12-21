"""Write sixteen MXFP4 vectors per program, straight to their final addresses."""

import triton
import triton.language as tl


@triton.jit
def pack16(source, values, scales, projected, weights,
           heads: tl.constexpr, weight_stride: tl.constexpr, factor: tl.constexpr,
           round_bf16: tl.constexpr, blocked: tl.constexpr):
    # Keep the exact scale equation and native E2M1 conversion of batch.pack_index.
    block = tl.program_id(0)
    lane = tl.arange(0, 2048)
    x = tl.load(source + block * 2048 + lane).to(tl.float32)
    group = tl.reshape(x, (64, 32))
    maximum = tl.max(tl.abs(group), 1)
    exponent = tl.ceil(tl.log2(tl.maximum(maximum, 6. * (2. ** -126)) / 6.0))
    value = tl.reshape(group * tl.exp2(-exponent[:, None]), (2048,))
    lo, hi = tl.split(tl.reshape(value, (1024, 2)))
    byte = tl.inline_asm_elementwise(
        asm="{ .reg .b8 a; cvt.rn.satfinite.e2m1x2.f32 a, $2, $1; mov.b32 $0, {a,0,0,0}; }",
        constraints="=r,f,f", args=[lo, hi], dtype=tl.int32, is_pure=True, pack=1)

    # For blocked output all pointers alias disjoint fields of one allocation.
    stride: tl.constexpr = 1152 if heads else 1088
    data = block * stride if blocked else block * 1024
    meta = data + 1024 if blocked else block * 64
    tl.store(values + data + tl.arange(0, 1024), byte.to(tl.uint8))
    tl.store(scales + meta + tl.arange(0, 64), (exponent + 127).to(tl.uint8))
    if heads:
        j = tl.arange(0, 16)
        row = block // (heads // 16)
        first = block % (heads // 16) * 16
        w = tl.load(projected + row * weight_stride + first + j).to(tl.float32) * factor
        if round_bf16:
            # CSA multiplies in BF16 before promotion. DSA promotes first.
            w = w.to(tl.bfloat16).to(tl.float32)
        dst = (data + 1088) // 4 if blocked else block * 16
        tl.store(weights + dst + j, w)

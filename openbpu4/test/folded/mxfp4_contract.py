"""CPU reference for OpenBPU4 grouped MXFP4 scoring through KV visits.

The version 2 descriptor and selection examples remain for historical tests.
Use folded.py for the two-row descriptor, selection and group schedule.
"""

import ctypes
import importlib.util
import math
import struct
from ctypes.util import find_library
from pathlib import Path
from typing import NamedTuple

_spec = importlib.util.spec_from_file_location(
    "dot_reference", Path(__file__).resolve().parents[1] / "vortex_blackwell/reference.py"
)
_dot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dot)
_HALF_UNITS = _dot.E2M1_Q + tuple(-x for x in _dot.E2M1_Q)

_fma = ctypes.CDLL(find_library("m")).fmaf
_fma.argtypes = [ctypes.c_float] * 3
_fma.restype = ctypes.c_float

DDR = 1 << 32
PROFILES = {
    "glm": (32, 512),
    "ernie": (64, 2048),
    "kimi": (32, 2048),
    "mistral": (32, 2048),
    "csa": (64, 512),
}


class Row(NamedTuple):
    heads: int
    k: int
    bound: int


def row(profile, n, prepared=None):
    """n counts visible original tokens, including the current query."""
    if not 0 <= n <= 524288:
        raise ValueError("original length")
    bound = n
    if profile == "glm":
        bound = n // 4
    elif profile == "ernie":
        bound = max(0, n - 128)
    elif profile == "csa":
        if prepared is None or prepared < 0:
            raise ValueError("compressed entry count")
        bound = min(prepared, n // 4)
    return Row(*PROFILES[profile], bound)


def visits(profile, n, ids):
    """Keep domains separate until software translates each live entry."""
    if profile == "csa":
        for token in range(max(0, n - 128), n):
            yield "local", token
    for key in ids:
        if key == -1:
            break
        if profile == "glm":
            for token in range(4 * key, 4 * key + 4):
                yield "token", token
        else:
            yield ("compressed" if profile == "csa" else "token"), key
    if profile == "glm":
        for token in range(n - n % 4, n):
            yield "token", token
    elif profile == "ernie":
        for token in range(max(0, n - 128), n):
            yield "local", token


def descriptor(job, q_base, k_base, cookie=0):
    flags = (job.k == 2048) | ((job.heads == 64) << 1)
    if (job.heads, job.k) not in PROFILES.values():
        raise ValueError("shape")
    return struct.pack("<HHIIIQQ96x", 2, flags, job.bound, 0, cookie, q_base, k_base)


def validate(data, ddr_bytes=DDR):
    if ddr_bytes % 64 or not 16 * 1024**2 <= ddr_bytes <= DDR:
        raise ValueError("DDR aperture")
    if len(data) != 128 or any(data[32:]):
        raise ValueError("descriptor size or reserved tail")
    version, flags, bound, reserved, _, q, k = struct.unpack_from("<HHIIIQQ", data)
    if version != 2 or flags > 3 or bound > 524288 or reserved:
        raise ValueError("descriptor header")
    job = Row(64 if flags & 2 else 32, 2048 if flags & 1 else 512, bound)
    if not bound:
        if q or k:
            raise ValueError("empty operand bases")
        return job
    for base, size in ((q, 72 * job.heads), (k, 1088 * ((bound + 15) // 16))):
        if base % 64 or base < DDR or base + size > DDR + ddr_bytes:
            raise ValueError("DDR span")
    return job


def half_planes(block):
    """Convert one canonical SM120 block, keeping scales and weights intact."""
    if len(block) not in (1088, 1152):
        raise ValueError("block size")
    out = bytearray(block)
    for i in range(16):
        for z in range(2):
            src = 64 * i + 32 * z
            dst = 512 * z + 32 * i
            out[dst:dst + 32] = block[src:src + 32]
    return bytes(out)


def _finite(x):
    if not math.isfinite(x):
        raise ValueError("nonfinite live arithmetic")
    return x


def _round(x):
    return _finite(ctypes.c_float(x).value)


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _grouped_k64(a, b, sa, sb, c):
    """Align four signed 16-product sums and a finite FP32 accumulator."""
    _, negative, mantissa, exponent = _dot.decode_fp32_c(c)
    # Keep the exponent floor of -126 for zero and subnormal C.
    terms = [((-mantissa if negative else mantissa) << 12, exponent)]
    for group in range(4):
        shift = 8 * (group // 2)
        scale_a, scale_b = (sa >> shift) & 255, (sb >> shift) & 255
        if 255 in (scale_a, scale_b):
            raise ValueError("illegal scale")
        subtotal = 0
        active = False
        for i in range(16 * group, 16 * (group + 1)):
            word, nibble = divmod(i, 8)
            x = _HALF_UNITS[(a[word] >> (4 * nibble)) & 15]
            y = _HALF_UNITS[(b[word] >> (4 * nibble)) & 15]
            product = x * y
            active |= product != 0
            subtotal += product
        # Both groups in a 32-element block share the same exponent. Even
        # one active group that cancels keeps this exponent in the maximum.
        if active:
            terms.append((subtotal << 33, scale_a + scale_b - 254))
    common = max(e for _, e in terms)
    total = 0
    for value, e in terms:
        magnitude = abs(value) >> (common - e)
        total += -magnitude if value < 0 else magnitude
    return _dot.pack_fp32(total, common - 35, canonical_zero=False)


def dot_halves(q, h, k, t, *, legacy=False):
    """Return low and high K64 bits. Set legacy for the original Allegro leaf."""
    partial = 0
    result = []
    for z in range(2):
        a = struct.unpack_from("<8I", k, 512 * z + 32 * t)
        b = struct.unpack_from("<8I", q, 512 * z + 32 * h)
        sa = struct.unpack_from("<H", k, 1024 + 4 * t + 2 * z)[0]
        sb = struct.unpack_from("<H", q, 1024 + 4 * h + 2 * z)[0]
        if legacy:
            partial = _dot.mxfp4_dot64_fp32(a, b, sa, sb, partial, z == 1)
        else:
            partial = _grouped_k64(a, b, sa, sb, partial)
        if ((partial >> 23) & 255) == 255:
            raise ValueError("illegal scale or nonfinite dot")
        result.append(partial)
    return tuple(result)


def score(q_blocks, key_block, t):
    """Score a live key. Callers skip masked keys before accessing operands."""
    if len(q_blocks) not in (2, 4):
        raise ValueError("head count")
    sums = [0.0] * 4

    def relu(q, h):
        _, high = dot_halves(q, h, key_block, t)
        return max(0.0, struct.unpack("<f", struct.pack("<I", high))[0])

    for q in q_blocks:
        weights = [_finite(w) for w in struct.unpack_from("<16f", q, 1088)]
        for x in range(0, 16, 2):
            odd = _round(relu(q, x + 1) * weights[x + 1])
            pair = _finite(_fma(relu(q, x), weights[x], odd))
            lane = (x // 2) % 4
            sums[lane] = _round(sums[lane] + pair)
    s0, s1, s2, s3 = sums
    return _round(_round(s0 + s1) + _round(s2 + s3)) or 0.0


def rank(value):
    x = bits(_round(value) or 0.0)
    return x ^ (0xffffffff if x >> 31 else 0x80000000)


def _merge(entries, k, width):
    if len(entries) <= k:
        return entries
    need = k
    cutoff = 0
    for shift in range(32 - width, -1, -width):
        bins = [0] * (1 << width)
        for value, _ in entries:
            if value >> (shift + width) == cutoff:
                bins[(value >> shift) % len(bins)] += 1
        for digit in reversed(range(len(bins))):
            if bins[digit] >= need:
                cutoff = (cutoff << width) | digit
                break
            need -= bins[digit]
    skip = bins[digit] - need
    kept = []
    for value, key in entries:
        if value == cutoff and skip:
            skip -= 1
        elif value >= cutoff:
            kept.append((value, key))
    assert not skip and len(kept) == k
    return kept


def select(scores, k, width):
    """Use width 8 for native, 4 for offload. Retain one prefix and one run."""
    if width not in (4, 8) or k not in (512, 2048):
        raise ValueError("selection mode")
    winners = []
    run = []
    for key, value in enumerate(scores):
        run.append((rank(value), key))
        if len(run) == 2048:
            winners = _merge(winners + run, k, width)
            run = []
    winners = _merge(winners + run, k, width)
    return [key for _, key in winners] + [-1] * (k - len(winners))


def scan(job, q_blocks, k_blocks, width):
    """Read the prepared half planes through V only, even on a partial block."""
    if not job.bound:
        return [-1] * job.k
    if len(q_blocks) != job.heads // 16:
        raise ValueError("query block count")

    def scores():
        for group in range((job.bound + 15) // 16):
            keys = k_blocks[group]
            for t in range(min(16, job.bound - 16 * group)):
                yield score(q_blocks, keys, t)

    return select(scores(), job.k, width)

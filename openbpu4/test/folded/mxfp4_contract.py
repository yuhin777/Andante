"""CPU reference for grouped scan arithmetic, heap ordering and KV visits."""

import ctypes
import heapq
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
    "dots3": (64, 2048),
    "axk2": (64, 2048),
}


class Row(NamedTuple):
    heads: int
    k: int
    bound: int


def row(profile, n, prepared=None):
    """n counts visible original tokens, including the current query."""
    if not 0 <= n <= 1048576:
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


def dot_halves(q, h, k, t):
    """Saturate each scanner dot before feedback or ReLU."""
    partial = 0
    result = []
    for z in range(2):
        a = struct.unpack_from("<8I", k, 512 * z + 32 * t)
        b = struct.unpack_from("<8I", q, 512 * z + 32 * h)
        sa = struct.unpack_from("<H", k, 1024 + 4 * t + 2 * z)[0]
        sb = struct.unpack_from("<H", q, 1024 + 4 * h + 2 * z)[0]
        partial = _grouped_k64(a, b, sa, sb, partial)
        if partial & 0x7fffffff == 0x7f800000:
            partial -= 1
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


def select(scores, k):
    """Check every live score and keep the greatest (rank, ID) records."""
    if k not in (512, 2048):
        raise ValueError("selection mode")
    winners = heapq.nlargest(k, ((rank(value), key) for key, value in enumerate(scores)))
    return sorted(key for _, key in winners) + [-1] * (k - len(winners))


def scan(job, q_blocks, k_blocks):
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

    return select(scores(), job.k)

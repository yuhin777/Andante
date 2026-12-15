#!/usr/bin/env python3
"""Independent bit-exact FP32 arithmetic reference and vector generator for
the Vortex Blackwell-style Tensor Core standalone acceptance suite.

Implements exact integer-significand semantics matching:
  - doc/allegro/rtl_specs/dot/blackwell_f16tf32_dot.md  (BF16 K16, CANONICAL_ZERO=1)
  - doc/allegro/rtl_specs/dot/blackwell_fp4_dot.md      (MXFP4 K64 + E8M0, CANONICAL_ZERO=0)
  - doc/vortex_blackwell/supported_instructions.md      (SMEM/TMEM/scale layouts)
"""

import argparse
import os
import random
from typing import List, Sequence, Tuple

QNAN = 0x7FFFFFFF
PINF = 0x7F800000
NINF = 0xFF800000

E2M1_Q = (0, 1, 2, 3, 4, 6, 8, 12)


def decode_bf16(bits16: int) -> Tuple[str, bool, int, int]:
    """Decode a 16-bit BF16 element into (cls, sign, sig11, exp)."""
    sign = bool((bits16 >> 15) & 1)
    exp = (bits16 >> 7) & 0xFF
    frac = bits16 & 0x7F
    if exp == 0xFF:
        return ("nan" if frac else "inf", sign, 0, 0)
    sig = (((1 << 7) if exp else 0) | frac) << 3
    e = (exp - 127) if exp else -126
    if sig == 0:
        return ("zero", sign, 0, -126)
    return ("finite", sign, sig, e)


def decode_fp32_c(c32: int) -> Tuple[str, bool, int, int]:
    """Decode a 32-bit FP32 accumulator into (cls, sign, sig24, exp)."""
    sign = bool((c32 >> 31) & 1)
    exp = (c32 >> 23) & 0xFF
    frac = c32 & 0x7FFFFF
    if exp == 0xFF:
        return ("nan" if frac else "inf", sign, 0, -126)
    sig = ((1 << 23) if exp else 0) | frac
    e = (exp - 127) if exp else -126
    if sig == 0:
        return ("zero", sign, 0, -126)
    return ("finite", sign, sig, e)


def decode_ue8m0(byte: int) -> Tuple[bool, int, int]:
    """Decode an 8-bit UE8M0 scale into (is_nan, sig4, exp)."""
    byte &= 0xFF
    if byte == 0:
        return (False, 4, -129)
    if byte == 0xFF:
        return (True, 8, 125)
    return (False, 8, byte - 130)


def pack_fp32(total: int, base_exp: int, canonical_zero: bool) -> int:
    """Normalize and pack an exact signed integer sum with base_exp into FP32 (RZ)."""
    if total == 0:
        return 0
    sign_bit = (1 << 31) if total < 0 else 0
    mag = abs(total)
    high = mag.bit_length() - 1
    e = high + base_exp
    if e > 127:
        return sign_bit | PINF
    if e < -149:
        return 0 if canonical_zero else sign_bit
    if e < -126:
        shift = -149 - base_exp
        frac = (mag >> shift) if shift >= 0 else (mag << (-shift))
        return sign_bit | (frac & 0x7FFFFF)
    frac = (mag >> (high - 23)) if high >= 23 else (mag << (23 - high))
    return sign_bit | ((e + 127) << 23) | (frac & 0x7FFFFF)


def bf16_dot16_fp32(
    a_words8: Sequence[int],
    b_words8: Sequence[int],
    c32: int,
    acc_en: bool,
) -> int:
    """Bit-exact BF16 x BF16 K16 + FP32 C (CANONICAL_ZERO=1)."""
    c_eff = (c32 & 0xFFFFFFFF) if acc_en else 0
    flags = set()
    terms: List[Tuple[bool, int, int]] = []

    cc, cs, cmag, cexp = decode_fp32_c(c_eff)
    if cc == "nan":
        flags.add("nan")
    elif cc == "inf":
        flags.add(cs)
    elif cc == "finite":
        terms.append((cs, cmag << 2, cexp))

    for k in range(16):
        a16 = (a_words8[k // 2] >> (16 * (k % 2))) & 0xFFFF
        b16 = (b_words8[k // 2] >> (16 * (k % 2))) & 0xFFFF
        ac, an, am, ae = decode_bf16(a16)
        bc, bn, bm, be = decode_bf16(b16)
        if "nan" in (ac, bc) or {ac, bc} == {"zero", "inf"}:
            flags.add("nan")
        elif "inf" in (ac, bc):
            flags.add(an ^ bn)
        elif ac == "finite" and bc == "finite":
            terms.append((an ^ bn, (am * bm) << 5, ae + be))

    if "nan" in flags or len(flags) > 1:
        return QNAN
    if flags:
        return NINF if next(iter(flags)) else PINF
    if not terms:
        return 0

    emax = max(exp for _, _, exp in terms)
    total = 0
    for neg, mag, exp in terms:
        aligned = mag >> (emax - exp)
        total += -aligned if neg else aligned
    return pack_fp32(total, emax - 25, canonical_zero=True)


def mxfp4_dot64_fp32(
    a_words8: Sequence[int],
    b_words8: Sequence[int],
    sa16: int,
    sb16: int,
    c32: int,
    acc_en: bool,
) -> int:
    """Bit-exact MXFP4 (E2M1) K64 + two UE8M0 scales + FP32 C (CANONICAL_ZERO=0)."""
    c_eff = (c32 & 0xFFFFFFFF) if acc_en else 0
    flags = set()
    terms: List[Tuple[bool, int, int]] = []

    cc, cs, cmag, cexp = decode_fp32_c(c_eff)
    if cc == "nan":
        flags.add("nan")
    elif cc == "inf":
        flags.add(cs)
    elif cc == "finite":
        terms.append((cs, cmag << 12, cexp - 6))

    for h in range(4):
        sigma = 0
        for l_idx in range(16):
            k = 16 * h + l_idx
            a_nib = (a_words8[k // 8] >> (4 * (k % 8))) & 0xF
            b_nib = (b_words8[k // 8] >> (4 * (k % 8))) & 0xF
            neg = bool((a_nib ^ b_nib) & 8)
            prod = E2M1_Q[a_nib & 7] * E2M1_Q[b_nib & 7]
            sigma += -prod if neg else prod
        g = h // 2
        an, am, ae = decode_ue8m0((sa16 >> (8 * g)) & 0xFF)
        bn, bm, be = decode_ue8m0((sb16 >> (8 * g)) & 0xFF)
        if an or bn:
            flags.add("nan")
        gamma_mag = abs(sigma) * am * bm
        if gamma_mag != 0:
            terms.append((sigma < 0, gamma_mag << 27, ae + be))

    if "nan" in flags:
        return QNAN
    if flags:
        return NINF if next(iter(flags)) else PINF
    if not terms:
        return 0

    emax = max(exp for _, _, exp in terms)
    total = 0
    for neg, mag, exp in terms:
        aligned = mag >> (emax - exp)
        total += -aligned if neg else aligned
    return pack_fp32(total, emax - 29, canonical_zero=False)


def tile_bf16_mma(
    a_panel: List[List[int]],
    b_panel: List[List[int]],
    c_tile: List[List[int]],
    acc_en: bool,
) -> List[List[int]]:
    """Compute a 32x64 BF16 M32N64K16 tile."""
    d_tile = [[0] * 64 for _ in range(32)]
    for r in range(32):
        for c in range(64):
            d_tile[r][c] = bf16_dot16_fp32(a_panel[r], b_panel[c], c_tile[r][c], acc_en)
    return d_tile


def tile_mxfp4_mma(
    a_panel: List[List[int]],
    b_panel: List[List[int]],
    sa_cells: Sequence[int],
    sb_cells: Sequence[int],
    c_tile: List[List[int]],
    acc_en: bool,
) -> List[List[int]]:
    """Compute a 32x64 MXFP4 M32N64K64 tile with two UE8M0 scales per row/col."""
    d_tile = [[0] * 64 for _ in range(32)]
    for r in range(32):
        sa16 = sa_cells[r] & 0xFFFF
        for c in range(64):
            sb16 = sb_cells[c] & 0xFFFF
            d_tile[r][c] = mxfp4_dot64_fp32(
                a_panel[r], b_panel[c], sa16, sb16, c_tile[r][c], acc_en
            )
    return d_tile


def pack_bf16_row(vals16: Sequence[int]) -> List[int]:
    """Pack 16 BF16 halfwords into 8 32-bit words (low bits = lower K)."""
    return [((vals16[2 * w + 1] & 0xFFFF) << 16) | (vals16[2 * w] & 0xFFFF) for w in range(8)]


def pack_fp4_row(nibs64: Sequence[int]) -> List[int]:
    """Pack 64 E2M1 nibbles into 8 32-bit words (low bits = lower K)."""
    words = []
    for w in range(8):
        val = 0
        for i in range(8):
            val |= (nibs64[8 * w + i] & 0xF) << (4 * i)
        words.append(val)
    return words


def rand_bf16(rng: random.Random, exp_lo: int = 118, exp_hi: int = 136) -> int:
    """Generate a varied signed BF16 value including zeros, subnormals, and normals."""
    kind = rng.randrange(20)
    sign = rng.randrange(2) << 15
    if kind == 0:
        return sign  # +/-0.0
    if kind == 1:
        return sign | rng.randrange(1, 128)  # subnormal
    exp = rng.randint(exp_lo, exp_hi)
    frac = rng.randrange(128)
    return sign | (exp << 7) | frac


def rand_fp32_c(rng: random.Random, exp_lo: int = 116, exp_hi: int = 138) -> int:
    """Generate a varied signed FP32 accumulator including zeros and subnormals."""
    kind = rng.randrange(16)
    sign = rng.randrange(2) << 31
    if kind == 0:
        return sign
    if kind == 1:
        return sign | rng.randrange(1, 1 << 20)  # subnormal
    exp = rng.randint(exp_lo, exp_hi)
    frac = rng.randrange(1 << 23)
    return sign | (exp << 23) | frac


def make_bf16_panel(rng: random.Random, count: int, exp_lo: int = 118, exp_hi: int = 136) -> List[List[int]]:
    panel = []
    for _ in range(count):
        vals = [rand_bf16(rng, exp_lo, exp_hi) for _ in range(16)]
        panel.append(pack_bf16_row(vals))
    return panel


def make_fp4_panel(rng: random.Random, count: int) -> List[List[int]]:
    panel = []
    for _ in range(count):
        nibs = [rng.randrange(16) for _ in range(64)]
        panel.append(pack_fp4_row(nibs))
    return panel


def make_c_tile(rng: random.Random, exp_lo: int = 116, exp_hi: int = 138) -> List[List[int]]:
    return [[rand_fp32_c(rng, exp_lo, exp_hi) for _ in range(64)] for _ in range(32)]


def make_unequal_scales(rng: random.Random, count: int, tag_hi: int) -> List[int]:
    """Generate 32-bit scale cells with distinct K0..31 and K32..63 UE8M0 bytes
    and non-zero canary upper 16 bits to verify upper-half masking."""
    choices = [0, 1, 80, 118, 121, 124, 126, 127, 128, 129, 131, 134, 140]
    cells = []
    for idx in range(count):
        lo = choices[(idx + rng.randrange(len(choices))) % len(choices)]
        hi = choices[(idx + 3 + rng.randrange(len(choices) - 1)) % len(choices)]
        if hi == lo:
            hi = choices[(choices.index(lo) + 1) % len(choices)]
        upper = ((tag_hi & 0xFF) << 24) | ((idx & 0xFF) << 16)
        cells.append(upper | (hi << 8) | lo)
    return cells


def write_hex(path: str, words: Sequence[int]) -> None:
    with open(path, "w", encoding="ascii") as fh:
        for w in words:
            fh.write(f"{w & 0xFFFFFFFF:08x}\n")


def flatten_2d(mat: Sequence[Sequence[int]]) -> List[int]:
    return [w for row in mat for w in row]


def self_test() -> None:
    """Verify arithmetic edge cases against published Blackwell dot specs."""
    z8 = [0] * 8

    # BF16: +1, -1, +2^-25 survives alignment; +2^-26 truncates to +0
    a_surv = pack_bf16_row([0x3F80, 0xBF80, 0x3300] + [0] * 13)
    b_ones = pack_bf16_row([0x3F80, 0x3F80, 0x3F80] + [0] * 13)
    assert bf16_dot16_fp32(a_surv, b_ones, 0, False) == 0x33000000
    a_trunc = pack_bf16_row([0x3F80, 0xBF80, 0x3280] + [0] * 13)
    assert bf16_dot16_fp32(a_trunc, b_ones, 0, False) == 0x00000000

    # BF16: zero * large finite leaves small C intact
    a_zero_prod = pack_bf16_row([0x0000] + [0] * 15)
    b_large = pack_bf16_row([0x7F00] + [0] * 15)
    assert bf16_dot16_fp32(a_zero_prod, b_large, 0x2B800000, True) == 0x2B800000

    # BF16: negative underflow below -2^-149 packs to +0 (CANONICAL_ZERO=1)
    a_tiny_neg = pack_bf16_row([0x8080] + [0] * 15)  # -2^-126
    b_tiny_pos = pack_bf16_row([0x0080] + [0] * 15)  # +2^-126 -> product -2^-252
    assert bf16_dot16_fp32(a_tiny_neg, b_tiny_pos, 0, False) == 0x00000000

    # BF16: Inf * 0 -> QNAN; opposing infinities -> QNAN
    a_inf = pack_bf16_row([0x7F80] + [0] * 15)
    assert bf16_dot16_fp32(a_inf, z8, 0, False) == QNAN
    assert bf16_dot16_fp32(a_inf, b_ones, NINF, True) == QNAN
    assert bf16_dot16_fp32(a_inf, b_ones, PINF, True) == PINF

    # MXFP4: negative nonzero result at -2^-150 packs to -0 (CANONICAL_ZERO=0),
    # at -2^-149 packs to smallest negative subnormal, cancellation packs to +0.
    a_neg1 = pack_fp4_row([0xA] + [0] * 63)  # -1.0 at k=0
    b_pos1 = pack_fp4_row([0x2] + [0] * 63)  # +1.0 at k=0
    assert mxfp4_dot64_fp32(a_neg1, b_pos1, 0x3434, 0x3434, 0, False) == 0x80000000
    assert mxfp4_dot64_fp32(a_neg1, b_pos1, 0x3434, 0x3535, 0, False) == 0x80000001
    a_cancel = pack_fp4_row([0x2, 0xA] + [0] * 62)
    b_cancel = pack_fp4_row([0x2, 0x2] + [0] * 62)
    assert mxfp4_dot64_fp32(a_cancel, b_cancel, 0x3434, 0x3434, 0, False) == 0x00000000

    # MXFP4: zero-sum huge-scale K0..31 group does not swamp K32..63 unit group
    a_grp = pack_fp4_row([0x2, 0xA] + [0] * 30 + [0x2] + [0] * 31)
    b_grp = pack_fp4_row([0x2, 0x2] + [0] * 30 + [0x2] + [0] * 31)
    assert mxfp4_dot64_fp32(a_grp, b_grp, 0x7FFE, 0x7FFE, 0, False) == 0x3F800000

    # MXFP4: unequal K0..31 and K32..63 scales (1.0 * 2^1 + 1.0 * 2^3 = 10.0 = 0x41200000)
    a_two = pack_fp4_row([0x2] + [0] * 31 + [0x2] + [0] * 31)
    b_two = pack_fp4_row([0x2] + [0] * 31 + [0x2] + [0] * 31)
    assert mxfp4_dot64_fp32(a_two, b_two, 0x8280, 0x7F7F, 0, False) == 0x41200000

    # MXFP4: NaN scale (0xFF) forces QNAN even with +/-Inf C
    assert mxfp4_dot64_fp32(z8, z8, 0x7FFF, 0x7F7F, PINF, True) == QNAN


def generate_vectors(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(0x56425731)  # Deterministic seed "VBW1"

    # ------------------------------------------------------------------
    # Test 1: BF16 TMEM A accumulate (row-group transition)
    # ------------------------------------------------------------------
    t1_a = make_bf16_panel(rng, 32)
    t1_b = make_bf16_panel(rng, 64)
    t1_c = make_c_tile(rng)
    t1_d = tile_bf16_mma(t1_a, t1_b, t1_c, acc_en=True)
    write_hex(os.path.join(out_dir, "t1_a.hex"), flatten_2d(t1_a))
    write_hex(os.path.join(out_dir, "t1_b.hex"), flatten_2d(t1_b))
    write_hex(os.path.join(out_dir, "t1_c.hex"), flatten_2d(t1_c))
    write_hex(os.path.join(out_dir, "t1_d.hex"), flatten_2d(t1_d))

    # ------------------------------------------------------------------
    # Test 2: BF16 SMEM/TMEM overwrite & accumulate with corner cases
    # ------------------------------------------------------------------
    bf16_a = make_bf16_panel(rng, 32)
    bf16_b = make_bf16_panel(rng, 64)
    bf16_c = make_c_tile(rng)
    # Inject deterministic numerical corner cases into specific rows/cols:
    # Row 0, col 0: +1, -1, +2^-25 (survives alignment)
    # Row 0, col 1: +1, -1, +2^-26 (truncates to +0)
    # Row 1, col 0: negative subnormal product underflow -> +0 (CANONICAL_ZERO=1)
    # Row 2, col 2: K-dependent alternating signs so any K/lane permutation fails loudly
    bf16_a[0] = pack_bf16_row([0x3F80, 0xBF80, 0x3300] + [0] * 13)
    bf16_b[0] = pack_bf16_row([0x3F80, 0x3F80, 0x3F80] + [0] * 13)
    bf16_a[1] = pack_bf16_row([0x8080] + [0] * 15)
    bf16_b[1] = pack_bf16_row([0x0080] + [0] * 15)
    bf16_a[2] = pack_bf16_row(
        [((k & 1) << 15) | ((124 + (k % 7)) << 7) | ((k * 9 + 3) & 0x7F) for k in range(16)]
    )
    bf16_b[2] = pack_bf16_row(
        [(((k >> 1) & 1) << 15) | ((123 + (k % 5)) << 7) | ((k * 11 + 5) & 0x7F) for k in range(16)]
    )
    bf16_a[3] = pack_bf16_row([0x3F80, 0xBF80, 0x3280] + [0] * 13)
    bf16_c[0][0] = 0x00000000
    bf16_c[1][1] = 0x00000001  # smallest positive FP32 subnormal

    # Rows 4..7: BF16 Inf, -Inf, Inf*0, +Inf+-Inf, qNaN/sNaN, and FP32 overflow
    bf16_a[4] = pack_bf16_row([0x7F80] + [0] * 15)  # +Inf
    bf16_b[4] = pack_bf16_row([0x3F80] + [0] * 15)  # +1.0 -> +Inf
    bf16_b[5] = pack_bf16_row([0x0000] + [0] * 15)  # 0.0  -> Inf*0 = QNAN
    bf16_b[6] = pack_bf16_row([0xBF80] + [0] * 15)  # -1.0 -> -Inf
    bf16_c[4][4] = NINF                             # +Inf + -Inf = QNAN in acc
    bf16_c[4][6] = PINF                             # -Inf + +Inf = QNAN in acc
    bf16_a[5] = pack_bf16_row([0x7FC1] + [0] * 15)  # qNaN in A
    bf16_b[7] = pack_bf16_row([0x7F81] + [0] * 15)  # sNaN in B
    bf16_a[6] = pack_bf16_row([0x7F00] * 16)        # 16 * 2^127
    bf16_b[8] = pack_bf16_row([0x4080] * 16)        # +4.0 -> positive overflow -> +Inf
    bf16_b[9] = pack_bf16_row([0xC080] * 16)        # -4.0 -> negative overflow -> -Inf
    bf16_c[7][0] = 0x7FC00001                       # qNaN C
    bf16_c[7][1] = 0x7F800001                       # sNaN C

    bf16_d_ovw = tile_bf16_mma(bf16_a, bf16_b, bf16_c, acc_en=False)
    bf16_d_acc = tile_bf16_mma(bf16_a, bf16_b, bf16_c, acc_en=True)
    assert bf16_d_ovw[0][0] == 0x33000000
    assert bf16_d_ovw[3][0] == 0x00000000
    assert bf16_d_ovw[1][1] == 0x00000000
    assert bf16_d_acc[1][1] == 0x00000001
    assert bf16_d_ovw[4][4] == PINF
    assert bf16_d_acc[4][4] == QNAN
    assert bf16_d_ovw[4][5] == QNAN
    assert bf16_d_ovw[4][6] == NINF
    assert bf16_d_acc[4][6] == QNAN
    assert bf16_d_ovw[5][0] == QNAN
    assert bf16_d_ovw[0][7] == QNAN
    assert bf16_d_ovw[6][8] == PINF
    assert bf16_d_ovw[6][9] == NINF
    assert bf16_d_acc[7][0] == QNAN
    assert bf16_d_acc[7][1] == QNAN
    write_hex(os.path.join(out_dir, "t2_bf16_a.hex"), flatten_2d(bf16_a))
    write_hex(os.path.join(out_dir, "t2_bf16_b.hex"), flatten_2d(bf16_b))
    write_hex(os.path.join(out_dir, "t2_bf16_c.hex"), flatten_2d(bf16_c))
    write_hex(os.path.join(out_dir, "t2_bf16_d_ovw.hex"), flatten_2d(bf16_d_ovw))
    write_hex(os.path.join(out_dir, "t2_bf16_d_acc.hex"), flatten_2d(bf16_d_acc))

    # Distinct TMEM A dataset so SMEM A and TMEM A tests cannot mask each other
    bf16_ta = make_bf16_panel(rng, 32)
    bf16_tb = make_bf16_panel(rng, 64)
    bf16_tc = make_c_tile(rng)
    bf16_td_ovw = tile_bf16_mma(bf16_ta, bf16_tb, bf16_tc, acc_en=False)
    bf16_td_acc = tile_bf16_mma(bf16_ta, bf16_tb, bf16_tc, acc_en=True)
    write_hex(os.path.join(out_dir, "t2_bf16_ta.hex"), flatten_2d(bf16_ta))
    write_hex(os.path.join(out_dir, "t2_bf16_tb.hex"), flatten_2d(bf16_tb))
    write_hex(os.path.join(out_dir, "t2_bf16_tc.hex"), flatten_2d(bf16_tc))
    write_hex(os.path.join(out_dir, "t2_bf16_td_ovw.hex"), flatten_2d(bf16_td_ovw))
    write_hex(os.path.join(out_dir, "t2_bf16_td_acc.hex"), flatten_2d(bf16_td_acc))

    # ------------------------------------------------------------------
    # Test 2: MXFP4 SMEM/TMEM overwrite & accumulate with unequal K32 scales
    # ------------------------------------------------------------------
    fp4_a = make_fp4_panel(rng, 32)
    fp4_b = make_fp4_panel(rng, 64)
    fp4_sa = make_unequal_scales(rng, 32, tag_hi=0xA5)
    fp4_sb = make_unequal_scales(rng, 64, tag_hi=0x5A)
    fp4_c = make_c_tile(rng, exp_lo=118, exp_hi=136)

    # Row 0, col 0: -2^-150 negative nonzero underflow -> -0.0 (0x80000000, CANONICAL_ZERO=0)
    # Row 0, col 1: -2^-149 -> 0x80000001
    # Row 1, col 0: exact cancellation -> +0.0 (0x00000000)
    # Row 2, col 2: K0..31 and K32..63 have strongly unequal scales (lo=0x7F, hi=0x85)
    fp4_a[0] = pack_fp4_row([0xA] + [0] * 63)
    fp4_b[0] = pack_fp4_row([0x2, 0x2] + [0] * 62)
    fp4_b[1] = pack_fp4_row([0x2] + [0] * 63)
    fp4_sa[0] = 0xA5000000 | 0x3634  # lo=0x34, hi=0x36 (unequal!)
    fp4_sb[0] = 0x5A000000 | 0x3834  # lo=0x34 -> -2^-150 -> -0.0
    fp4_sb[1] = 0x5A010000 | 0x3935  # lo=0x35 -> -2^-149 -> 0x80000001
    fp4_a[1] = pack_fp4_row([0x2, 0xA] + [0] * 62)
    fp4_sa[1] = 0xA5010000 | 0x827F  # unit scale lo=0x7F so cancellation (+1-1=0) is exact
    fp4_a[2] = pack_fp4_row([0x2] + [0] * 31 + [0x7] + [0] * 31)
    fp4_b[2] = pack_fp4_row([0x3] + [0] * 31 + [0xD] + [0] * 31)
    fp4_sa[2] = 0xA5020000 | 0x857F
    fp4_sb[2] = 0x5A020000 | 0x7C81
    fp4_c[0][0] = 0x00000000
    fp4_c[0][1] = 0x00000000

    # Rows 4..7: MXFP4 0xFF NaN scale, FP32 overflow, +/-Inf C, and NaN C
    fp4_sa[4] = 0xA5040000 | 0x7FFF  # K0..31 NaN scale -> QNAN even with +/-Inf C
    fp4_c[4][0] = PINF
    fp4_c[4][1] = NINF
    fp4_sb[4] = 0x5A040000 | 0xFF7F  # K32..63 NaN scale -> QNAN across all rows at col 4
    fp4_a[5] = pack_fp4_row([0x7] * 64)  # +6.0
    fp4_b[5] = pack_fp4_row([0x7] * 64)  # +6.0
    fp4_sa[5] = 0xA5050000 | 0xFCFC      # large scale -> positive FP32 overflow -> +Inf
    fp4_sb[5] = 0x5A050000 | 0xFCFC
    fp4_a[6] = pack_fp4_row([0xF] * 64)  # -6.0
    fp4_b[6] = pack_fp4_row([0x7] * 64)  # +6.0
    fp4_sa[6] = 0xA5060000 | 0xFCFC      # large scale -> negative FP32 overflow -> -Inf
    fp4_sb[6] = 0x5A060000 | 0xFCFC
    fp4_c[7][0] = PINF
    fp4_c[7][1] = NINF
    fp4_c[7][2] = 0x7FC00001             # qNaN C

    fp4_d_ovw = tile_mxfp4_mma(fp4_a, fp4_b, fp4_sa, fp4_sb, fp4_c, acc_en=False)
    fp4_d_acc = tile_mxfp4_mma(fp4_a, fp4_b, fp4_sa, fp4_sb, fp4_c, acc_en=True)
    assert fp4_d_ovw[0][0] == 0x80000000
    assert fp4_d_ovw[0][1] == 0x80000001
    assert fp4_d_ovw[1][0] == 0x00000000
    assert fp4_d_ovw[4][0] == QNAN
    assert fp4_d_acc[4][0] == QNAN
    assert fp4_d_acc[4][1] == QNAN
    assert fp4_d_ovw[0][4] == QNAN
    assert fp4_d_ovw[5][5] == PINF
    assert fp4_d_ovw[6][6] == NINF
    assert fp4_d_acc[7][0] == PINF
    assert fp4_d_acc[7][1] == NINF
    assert fp4_d_acc[7][2] == QNAN

    write_hex(os.path.join(out_dir, "t2_fp4_a.hex"), flatten_2d(fp4_a))
    write_hex(os.path.join(out_dir, "t2_fp4_b.hex"), flatten_2d(fp4_b))
    write_hex(os.path.join(out_dir, "t2_fp4_sa.hex"), fp4_sa)
    write_hex(os.path.join(out_dir, "t2_fp4_sb.hex"), fp4_sb)
    write_hex(os.path.join(out_dir, "t2_fp4_c.hex"), flatten_2d(fp4_c))
    write_hex(os.path.join(out_dir, "t2_fp4_d_ovw.hex"), flatten_2d(fp4_d_ovw))
    write_hex(os.path.join(out_dir, "t2_fp4_d_acc.hex"), flatten_2d(fp4_d_acc))

    # Distinct MXFP4 TMEM A dataset (also reused by Test 3 Sub-test A)
    fp4_ta = make_fp4_panel(rng, 32)
    fp4_tb = make_fp4_panel(rng, 64)
    fp4_tsa = make_unequal_scales(rng, 32, tag_hi=0xC3)
    fp4_tsb = make_unequal_scales(rng, 64, tag_hi=0x3C)
    fp4_tc = make_c_tile(rng, exp_lo=118, exp_hi=136)
    fp4_td_ovw = tile_mxfp4_mma(fp4_ta, fp4_tb, fp4_tsa, fp4_tsb, fp4_tc, acc_en=False)
    fp4_td_acc = tile_mxfp4_mma(fp4_ta, fp4_tb, fp4_tsa, fp4_tsb, fp4_tc, acc_en=True)
    write_hex(os.path.join(out_dir, "t2_fp4_ta.hex"), flatten_2d(fp4_ta))
    write_hex(os.path.join(out_dir, "t2_fp4_tb.hex"), flatten_2d(fp4_tb))
    write_hex(os.path.join(out_dir, "t2_fp4_tsa.hex"), fp4_tsa)
    write_hex(os.path.join(out_dir, "t2_fp4_tsb.hex"), fp4_tsb)
    write_hex(os.path.join(out_dir, "t2_fp4_tc.hex"), flatten_2d(fp4_tc))
    write_hex(os.path.join(out_dir, "t2_fp4_td_ovw.hex"), flatten_2d(fp4_td_ovw))
    write_hex(os.path.join(out_dir, "t2_fp4_td_acc.hex"), flatten_2d(fp4_td_acc))

    # ------------------------------------------------------------------
    # Test 4 Sub-test D1/D2: Chained delta=0 accumulate (X -> Y on same D)
    # ------------------------------------------------------------------
    d0_ax = make_bf16_panel(rng, 32)
    d0_bx = make_bf16_panel(rng, 64)
    d0_ay = make_bf16_panel(rng, 32)
    d0_by = make_bf16_panel(rng, 64)
    d0_c0 = make_c_tile(rng)
    d0_dx = tile_bf16_mma(d0_ax, d0_bx, d0_c0, acc_en=True)
    d0_dy = tile_bf16_mma(d0_ay, d0_by, d0_dx, acc_en=True)
    d0_dx_ovw = tile_bf16_mma(d0_ax, d0_bx, [[0] * 64 for _ in range(32)], acc_en=False)
    d0_ovw_dy = tile_bf16_mma(d0_ay, d0_by, d0_dx_ovw, acc_en=True)
    write_hex(os.path.join(out_dir, "t4_d0_ax.hex"), flatten_2d(d0_ax))
    write_hex(os.path.join(out_dir, "t4_d0_bx.hex"), flatten_2d(d0_bx))
    write_hex(os.path.join(out_dir, "t4_d0_ay.hex"), flatten_2d(d0_ay))
    write_hex(os.path.join(out_dir, "t4_d0_by.hex"), flatten_2d(d0_by))
    write_hex(os.path.join(out_dir, "t4_d0_c0.hex"), flatten_2d(d0_c0))
    write_hex(os.path.join(out_dir, "t4_d0_dx.hex"), flatten_2d(d0_dx))
    write_hex(os.path.join(out_dir, "t4_d0_dy.hex"), flatten_2d(d0_dy))
    write_hex(os.path.join(out_dir, "t4_d0_ovw_dy.hex"), flatten_2d(d0_ovw_dy))

    # ------------------------------------------------------------------
    # Test 4 Sub-test D2: Offset-delta accumulate (delta=+16: d_x=64, d_y=80)
    # X overwrites [64, 128); C_ext occupies [128, 144); Y accumulates [80, 144).
    # ------------------------------------------------------------------
    off_ax = make_bf16_panel(rng, 32)
    off_bx = make_bf16_panel(rng, 64)
    off_ay = make_bf16_panel(rng, 32)
    off_by = make_bf16_panel(rng, 64)
    off_cext = [[rand_fp32_c(rng) for _ in range(16)] for _ in range(32)]
    off_dx = tile_bf16_mma(off_ax, off_bx, [[0] * 64 for _ in range(32)], acc_en=False)
    off_cy = [off_dx[r][16:64] + off_cext[r][0:16] for r in range(32)]
    off_dy = tile_bf16_mma(off_ay, off_by, off_cy, acc_en=True)
    write_hex(os.path.join(out_dir, "t4_off_ax.hex"), flatten_2d(off_ax))
    write_hex(os.path.join(out_dir, "t4_off_bx.hex"), flatten_2d(off_bx))
    write_hex(os.path.join(out_dir, "t4_off_ay.hex"), flatten_2d(off_ay))
    write_hex(os.path.join(out_dir, "t4_off_by.hex"), flatten_2d(off_by))
    write_hex(os.path.join(out_dir, "t4_off_cext.hex"), flatten_2d(off_cext))
    write_hex(os.path.join(out_dir, "t4_off_dx.hex"), flatten_2d(off_dx))
    write_hex(os.path.join(out_dir, "t4_off_dy.hex"), flatten_2d(off_dy))

    # ------------------------------------------------------------------
    # Test 4 Sub-test D3: Younger TMEM A overlapping older D (a_y = d_x + 8)
    # X overwrites [64, 128); Y reads TMEM A from [72, 80) = D_X[:, 8:16].
    # ------------------------------------------------------------------
    tma_ax = make_bf16_panel(rng, 32, exp_lo=122, exp_hi=130)
    tma_bx = make_bf16_panel(rng, 64, exp_lo=122, exp_hi=130)
    tma_by = make_bf16_panel(rng, 64, exp_lo=122, exp_hi=130)
    tma_dx = tile_bf16_mma(tma_ax, tma_bx, [[0] * 64 for _ in range(32)], acc_en=False)
    tma_ay_from_dx = [tma_dx[r][8:16] for r in range(32)]
    tma_dy = tile_bf16_mma(tma_ay_from_dx, tma_by, [[0] * 64 for _ in range(32)], acc_en=False)
    tma_ay_from_dx_b = [tma_dx[r][56:64] for r in range(32)]
    tma_dy_b = tile_bf16_mma(tma_ay_from_dx_b, tma_by, [[0] * 64 for _ in range(32)], acc_en=False)
    write_hex(os.path.join(out_dir, "t4_tma_ax.hex"), flatten_2d(tma_ax))
    write_hex(os.path.join(out_dir, "t4_tma_bx.hex"), flatten_2d(tma_bx))
    write_hex(os.path.join(out_dir, "t4_tma_by.hex"), flatten_2d(tma_by))
    write_hex(os.path.join(out_dir, "t4_tma_dx.hex"), flatten_2d(tma_dx))
    write_hex(os.path.join(out_dir, "t4_tma_dy.hex"), flatten_2d(tma_dy))
    write_hex(os.path.join(out_dir, "t4_tma_dy_b.hex"), flatten_2d(tma_dy_b))

    # ------------------------------------------------------------------
    # Test 4 Sub-test E: MXFP4 scale_a in older D (scale_a = d_x = 64)
    # Ensure D_X[r][0] yields non-NaN unequal low/high E8M0 scale bytes.
    # ------------------------------------------------------------------
    sc_bx = make_bf16_panel(rng, 64, exp_lo=122, exp_hi=130)
    sc_ax: List[List[int]] = []
    for _ in range(32):
        while True:
            cand = pack_bf16_row([rand_bf16(rng, 122, 130) for _ in range(16)])
            d0 = bf16_dot16_fp32(cand, sc_bx[0], 0, False)
            lo = d0 & 0xFF
            hi = (d0 >> 8) & 0xFF
            if lo != 0xFF and hi != 0xFF and lo != hi and 100 <= lo <= 145 and 100 <= hi <= 145:
                sc_ax.append(cand)
                break
    sc_dx = tile_bf16_mma(sc_ax, sc_bx, [[0] * 64 for _ in range(32)], acc_en=False)
    sc_sa_from_dx = [sc_dx[r][0] for r in range(32)]
    sc_ay = make_fp4_panel(rng, 32)
    sc_by = make_fp4_panel(rng, 64)
    sc_sb = make_unequal_scales(rng, 64, tag_hi=0x7E)
    sc_dy = tile_mxfp4_mma(sc_ay, sc_by, sc_sa_from_dx, sc_sb, [[0] * 64 for _ in range(32)], acc_en=False)
    write_hex(os.path.join(out_dir, "t4_sc_ax.hex"), flatten_2d(sc_ax))
    write_hex(os.path.join(out_dir, "t4_sc_bx.hex"), flatten_2d(sc_bx))
    write_hex(os.path.join(out_dir, "t4_sc_ay.hex"), flatten_2d(sc_ay))
    write_hex(os.path.join(out_dir, "t4_sc_by.hex"), flatten_2d(sc_by))
    write_hex(os.path.join(out_dir, "t4_sc_sb.hex"), sc_sb)
    write_hex(os.path.join(out_dir, "t4_sc_dx.hex"), flatten_2d(sc_dx))
    write_hex(os.path.join(out_dir, "t4_sc_dy.hex"), flatten_2d(sc_dy))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Directory where deterministic .hex stimulus and golden output files are written.",
    )
    args = parser.parse_args()
    self_test()
    generate_vectors(args.out_dir)
    print(f"PASS reference.py self-test and vector generation -> {args.out_dir}")


if __name__ == "__main__":
    main()

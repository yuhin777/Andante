"""Bit-exact prepared D128 scoring for one eligible query/key pair.

Each packed record contains 64 E2M1 bytes (even dimension first in the
low nibble) and four UE8M0 scale bytes. Internally, one integer unit is
the least binary32 subnormal, 2**-149. This makes the FMA exact until
the specified rounding point, even across very different exponents.
Both signs of zero have the same representation and rank.
"""

from collections.abc import Sequence
from math import isfinite, ldexp
from numbers import Real
from struct import Struct


_FLOAT = Struct("<f")
_UNIT = 149
_MAX = ((1 << 24) - 1) << 253  # (2**24 - 1) * 2**104 in subnormal units
_HALF_UNITS = (0, 1, 2, 3, 4, 6, 8, 12)


def _weight(value: float) -> int:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("Expected a binary32 weight")
    try:
        (value,) = _FLOAT.unpack(_FLOAT.pack(float(value)))
    except OverflowError as exc:
        raise ValueError("Weight exceeds binary32 range") from exc
    if not isfinite(value):
        raise ValueError("Nonfinite weight")
    numerator, denominator = value.as_integer_ratio()
    return numerator << (_UNIT + 1 - denominator.bit_length())


def _round(value: int, shift: int = 0, *, nearest: bool = True) -> int:
    """Round value * 2**shift units to binary32, returned in integer units."""
    magnitude = abs(value)
    # Drop excess significand bits and fractions of the smallest subnormal
    # together, so that subnormals also receive exactly one rounding.
    drop = max(0, magnitude.bit_length() - 24, -shift)
    kept = magnitude >> drop
    if nearest and drop:
        half = 1 << (drop - 1)
        tail = magnitude - (kept << drop)
        if tail > half or (tail == half and kept & 1):
            kept += 1
    result = kept << (shift + drop)
    if result > _MAX:
        if nearest:
            raise ValueError("Nonfinite binary32 epilogue result")
        result = _MAX  # IEEE round toward zero on finite overflow
    return -result if value < 0 else result


def _cim(q: int, key: int) -> int:
    """Gate a broadcast magnitude with the resident fraction and exponent."""
    m = _HALF_UNITS[key & 7]
    exponent = (q >> 1) & 3
    gated = (m if q & 1 else 0) + (2 * m if exponent else 0)
    product = gated << max(0, exponent - 1)
    return -product if (q ^ key) & 8 else product


# A conventional SRAM path decodes both operands and multiplies signed values.
# Build separate truth tables once, with all products in quarter units.
_SIGNED = _HALF_UNITS + tuple(-v for v in _HALF_UNITS)
_BANKED = tuple(tuple(q * k for k in _SIGNED) for q in _SIGNED)
_GATED = tuple(tuple(_cim(q, k) for k in range(16)) for q in range(16))


def _align(value: int, shift: int) -> int:
    """Truncate toward zero, including negative partials and large shifts."""
    if shift >= 0:
        return value << shift
    return -(abs(value) >> -shift) if value < 0 else value >> -shift


def _k64(
    q: bytes, key: bytes, start: int, carry: int, products: tuple[tuple[int, ...], ...],
) -> int:
    """Align four 16-lane sums independently, then truncate once to FP32."""
    common = max(-126, abs(carry).bit_length() - 1 - _UNIT)
    groups = []
    for group in range(start, start + 64, 16):
        index = 64 + group // 32
        power = q[index] + key[index] - 254
        total = active = 0
        for i in range(group // 2, group // 2 + 8):
            a, b = q[i], key[i]
            lo = products[a & 15][b & 15]
            hi = products[a >> 4][b >> 4]
            total += lo + hi
            active |= lo | hi
        if active:  # Cancellation still contributes the block's exponent.
            common = max(common, power)
            groups.append((total, power))

    # The accumulator's unit is 2**(common - 35). A partial is a signed
    # quarter-unit sum at its own block power, hence the shift by 35 - 2.
    shift = common - 35 + _UNIT
    fixed = _align(carry, -shift)
    for total, power in groups:
        fixed += _align(total, 33 + power - common)
    return _round(fixed, shift, nearest=False)


def _check_record(record: bytes) -> None:
    if not isinstance(record, bytes) or len(record) != 68:
        raise ValueError("Expected a packed 68-byte D128 record")
    if 255 in record[64:]:
        raise ValueError("Reserved UE8M0 scale code")


def score(
    q: Sequence[bytes], weights: Sequence[float], key: bytes, *, banked: bool = False,
) -> float:
    """Apply dependent K64 steps, ReLU, signed weighting and four-lane reduction.

    H8 and H16 are zero-padded to H32. Set banked for the signed multiplier
    control. Call only for eligible positions, since malformed records or
    nonfinite binary32 inputs and results raise ValueError.
    """
    heads = len(q)
    if heads not in (8, 16, 32, 64) or len(weights) != heads:
        raise ValueError("Expected 8, 16, 32 or 64 heads with matching weights")
    if type(banked) is not bool:
        raise ValueError("Expected a boolean banked flag")
    _check_record(key)
    products = _BANKED if banked else _GATED

    def relu(h: int) -> int:
        _check_record(q[h])
        low = _k64(q[h], key, 0, 0, products)
        return max(0, _k64(q[h], key, 64, low, products))

    lanes = [0] * 4
    for h in range(0, max(heads, 32), 2):
        pair = 0
        if h < heads:
            odd = _round(relu(h + 1) * _weight(weights[h + 1]), -_UNIT)
            pair = _round(relu(h) * _weight(weights[h]) + (odd << _UNIT), -_UNIT)
        lane = (h // 2) % 4
        lanes[lane] = _round(lanes[lane] + pair)
    left = _round(lanes[0] + lanes[1])
    right = _round(lanes[2] + lanes[3])
    return ldexp(_round(left + right), -_UNIT)

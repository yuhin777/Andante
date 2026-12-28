"""Prepared MXFP4 prefill for the digital SRAM-CIM indexer.

Selection starts at the ordered scorer's FP32 outputs. Native K64 arithmetic,
page placement and attention remain independent checks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import struct

from ._common import require_nonneg_int

# Original tokens. The last legal token ID fits in 20 bits, the bound needs 21.
MAX_PREFIX = 1 << 20


@dataclass(frozen=True)
class Profile:
    name: str
    heads: int
    k: int
    rows: int = 8
    slots: int = 4

    @property
    def max_entries(self) -> int:
        return MAX_PREFIX // 4 if self.k == 512 else MAX_PREFIX

    def score_tail(self, gap: int | None = None) -> int:
        """Clocks from last low issue to row 7. No follower means a drain.

        The last lane ADD issues at +29. Relative to the following edge s,
        the next key occupies ADD slots [gap + 4, gap + P). The final sum
        takes the first free slot from s+8. Its rows transfer 4..11 later.
        """
        if gap is not None:
            require_nonneg_int(gap, "gap")
        total = 8 if gap is None or gap >= 5 else self.heads // 2 + gap
        return 30 + total + 11

    @property
    def tail_cycles(self) -> int:
        return self.score_tail()


CONTINUOUS_PROFILES = {
    p.name: p for p in (
        Profile("csa", 64, 512),
        Profile("glm", 32, 512),
        Profile("ernie", 64, 2048),
        Profile("kimi", 32, 2048),
        Profile("mistral", 32, 2048),
        Profile("ax", 64, 2048),
        Profile("dots_bf", 64, 2048),
    )
}


def _check_profile(profile: Profile) -> None:
    if not isinstance(profile, Profile) or CONTINUOUS_PROFILES.get(profile.name) != profile:
        raise ValueError(f"Unsupported prefill profile {profile!r}")


def _check_prefix(n: int) -> None:
    if require_nonneg_int(n, "prefix") > MAX_PREFIX:
        raise ValueError(f"Prefix exceeds {MAX_PREFIX} entries")


def visible(profile: Profile, n: int, prepared_entries: int | None = None) -> int:
    """Exclusive index bound for n visible original tokens, including the query."""
    _check_profile(profile)
    _check_prefix(n)
    if profile.name == "csa":
        return min(require_nonneg_int(prepared_entries, "prepared_entries"), n // 4)
    if prepared_entries is not None:
        raise ValueError("Only CSA accepts prepared_entries")
    if profile.name == "glm":
        return n // 4
    if profile.name == "ernie":
        return max(n - 128, 0)
    return n


def mapped_ids(
    profile: Profile, n: int, ids: Sequence[int], prepared_entries: int | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate k output words and return logical (selected, separate local) lists.

    CSA selected IDs address compressed vectors. All other lists address original
    tokens. GLM includes its visible tail in the expanded list.
    """
    bound = visible(profile, n, prepared_entries)
    if len(ids) != profile.k:
        raise ValueError(f"Expected {profile.k} ID words, got {len(ids)}")
    count = min(profile.k, bound)
    previous = -1
    for i, item in enumerate(ids):
        if type(item) is not int:
            raise ValueError(f"Non-integer ID at {i}")
        if i < count:
            if not previous < item < bound:
                raise ValueError(f"Unordered or out-of-range ID {item} at {i}")
            previous = item
        elif item != -1:
            raise ValueError(f"Expected -1 padding at {i}")

    selected = tuple(ids[:count])
    if profile.name == "glm":
        expanded = tuple(4 * group + i for group in selected for i in range(4))
        return expanded + tuple(range(4 * bound, n)), ()
    if profile.name in ("csa", "ernie"):
        return selected, tuple(range(max(n - 128, 0), n))
    return selected, ()


def _rank(score: float) -> int:
    """Order finite binary32 values as unsigned integers, folding both zeros."""
    if type(score) not in (int, float):
        raise ValueError("Expected a numeric score")
    try:
        bits, = struct.unpack("<I", struct.pack("<f", score))
    except (OverflowError, struct.error) as exc:
        raise ValueError("Score outside FP32 range") from exc
    if (bits & 0x7F800000) == 0x7F800000:
        raise ValueError("Nonfinite score on an eligible candidate")
    if bits == 0x80000000:
        bits = 0
    return bits ^ (0xFFFFFFFF if bits >> 31 else 0x80000000)

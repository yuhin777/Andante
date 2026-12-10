"""Shared validation and sector-counting helpers for SM120 workload frontends."""

from __future__ import annotations

from typing import Any

from ..ir.bundle import Bundle, CaptureError


def require_exact_keys(mapping: dict[str, Any], expected: frozenset[str], label: str) -> None:
    keys = set(mapping)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing keys {missing}")
        if extra:
            parts.append(f"unknown keys {extra}")
        raise CaptureError(f"Invalid keys in {label}: {', '.join(parts)}")


def require_pos_int(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise CaptureError(f"Expected positive int for {label}, got {value!r}")
    return value


def require_nonneg_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise CaptureError(f"Expected non-negative int for {label}, got {value!r}")
    return value


def check_array_contract(
    bundle: Bundle,
    name: str,
    *,
    dtype: str,
    shape: tuple[int, ...],
    unit: str,
) -> None:
    arr = bundle.arrays[name]
    if arr.dtype != dtype:
        raise CaptureError(
            f"Array {name!r} has dtype {arr.dtype!r}, expected {dtype!r}"
        )
    if arr.shape != shape:
        raise CaptureError(
            f"Array {name!r} has shape {list(arr.shape)}, expected {list(shape)}"
        )
    if arr.unit != unit:
        raise CaptureError(
            f"Array {name!r} has unit {arr.unit!r}, expected {unit!r}"
        )


def count_distinct_sectors(intervals: list[tuple[int, int]]) -> int:
    """Count distinct integers covered by inclusive [lo, hi] sector intervals."""
    if not intervals:
        return 0
    intervals.sort()
    total = 0
    cur_lo, cur_hi = intervals[0]
    for lo, hi in intervals[1:]:
        if lo <= cur_hi + 1:
            if hi > cur_hi:
                cur_hi = hi
        else:
            total += cur_hi - cur_lo + 1
            cur_lo, cur_hi = lo, hi
    total += cur_hi - cur_lo + 1
    return total

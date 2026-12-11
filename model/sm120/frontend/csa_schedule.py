"""Untimed SM120 CSA consumer schedule compiler emitting andante.sm120.plan.v4.

Compiles validated FlashInfer CSA consumer inputs (physical slot arrays or
validated ``andante.sm120.capture.v1`` bundles) into an ``andante.sm120.plan.v4``
schedule matching::

    sparse_mla_prefill_mg_dual_kernel<
        DSV4, BF16, NUM_HEADS=64, PAGE_BLOCK_SIZE=0,
        PAGE_BLOCK_SIZE_EXTRA=0, MG_N_HG_T=2>

with ``DUAL_CACHE=true`` and ``REPLICATE_H=2``.

All structural constants (warp roles, tile geometry, SMEM layout, register count,
per-phase 100%-conserved compiled SASS instruction counts, and intra-phase
scoreboard chains) come directly from the compiled kernel source
(``prefill_mg.cuh``, ``q_stage.cuh``, ``xv_rope_mma.cuh``) and compiled SM120
SASS inspection (``attention.sass.gz``). This compiler contains no timing
constants, empirical ratios, or grid-size lookups.
"""

from __future__ import annotations

import array
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from ..ir.bundle import CaptureError, read_bundle
from ..ir.plan import (
    BUFFER_ALIGN,
    MAX_ADDR,
    MAX_INT32,
    MAX_PANEL_SLOTS,
    PLAN_SCHEMA_V4,
    PlanError,
    validate_plan,
)
from .csa import check_csa

_BASE_ADDR = 0x100000
_BUF_STEP_ALIGN = 4096

_EXPECTED_NUM_HEADS = 64
_EXPECTED_HEADS_PER_CTA = 32
_EXPECTED_HEAD_DIM = 512
_EXPECTED_NOPE_BYTES = 448
_EXPECTED_ROPE_BYTES = 128
_EXPECTED_SCALE_BYTES = 8
_EXPECTED_TILE_TOKENS = 64
_EXPECTED_THREADS = 384
_WARP_SIZE = 32

_MATH_WARPS = 8
_ACTIVE_IO_WARPS = 2
_BARRIER_IO_WARPS = 2
_TOTAL_IO_WARPS = _ACTIVE_IO_WARPS + _BARRIER_IO_WARPS
_TOTAL_WARPS = _MATH_WARPS + _TOTAL_IO_WARPS

_BARRIER_CTA_INIT = 0
_BARRIER_MATH = 1


def _pick_int32_typecode() -> str:
    for code in ("i", "l"):
        if array.array(code).itemsize == 4:
            return code
    raise RuntimeError("Host Python array module lacks a signed 4-byte integer typecode")


_INT32_CODE = _pick_int32_typecode()

_FULL_IO_TILE = (32, 32)
_ZERO_IO_TILE = (0, 0)
_FULL_MATH_TILE = (8, 8, 8, 8, 8, 8, 8, 8)
_ZERO_MATH_TILE = (0, 0, 0, 0, 0, 0, 0, 0)
_FULL_ROPE_PRE_TILE = (7, 7, 7, 7, 7, 7, 7, 7)
_FULL_ROPE_TAIL_TILE = (1, 1, 1, 1, 1, 1, 1, 1)
_NEG1_ROPE_TILE = (-1, -1, -1, -1, -1, -1, -1, -1)


def _ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den


def _align_up(value: int, align: int) -> int:
    return _ceil_div(value, align) * align


def _require_int(value: Any, name: str, *, minimum: int, maximum: int = MAX_INT32) -> int:
    if type(value) is not int or value < minimum or value > maximum:
        raise PlanError(f"Expected integer in [{minimum}, {maximum}] for {name}, got {value!r}")
    return value


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise PlanError(f"Expected non-empty string for {name}, got {value!r}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise PlanError(f"Expected boolean for {name}, got {value!r}")
    return value


@dataclass(frozen=True)
class CSAConsumerConfig:
    """Verified compiled-kernel parameters for SM120 FlashInfer CSA consumer.

    Contains only compiled kernel geometry, resource usage, and profile unit
    names - never device timings or grid-size lookups.
    """

    num_heads: int = _EXPECTED_NUM_HEADS
    heads_per_cta: int = _EXPECTED_HEADS_PER_CTA
    head_dim: int = _EXPECTED_HEAD_DIM
    nope_bytes: int = _EXPECTED_NOPE_BYTES
    rope_bytes: int = _EXPECTED_ROPE_BYTES
    scale_bytes: int = _EXPECTED_SCALE_BYTES
    page_tokens: int = 64
    tile_tokens: int = _EXPECTED_TILE_TOKENS
    panel_slots: int = 2
    threads: int = _EXPECTED_THREADS
    regs_per_thread: int = 168  # ptxas compiled register count (0 spills)
    static_smem: int = 0
    dynamic_smem: int = 97936  # SmemLayoutMG<DSV4, BF16, 64, 8>
    lsu_unit: str = "lsu"
    fma_unit: str = "fma"
    imad_unit: str = "imad"
    sfu_unit: str = "sfu"
    tensor_bf16_unit: str = "tensor_bf16"
    tensor_fp8_unit: str = "tensor_fp8"
    uniform_unit: str = "uniform"
    branch_unit: str = "branch"
    graph_launch: bool = False

    def __post_init__(self) -> None:
        num_heads = _require_int(self.num_heads, "config.num_heads", minimum=1)
        heads_per_cta = _require_int(self.heads_per_cta, "config.heads_per_cta", minimum=1)
        head_dim = _require_int(self.head_dim, "config.head_dim", minimum=1)
        nope_bytes = _require_int(self.nope_bytes, "config.nope_bytes", minimum=32)
        rope_bytes = _require_int(self.rope_bytes, "config.rope_bytes", minimum=16)
        scale_bytes = _require_int(self.scale_bytes, "config.scale_bytes", minimum=1)
        page_tokens = _require_int(self.page_tokens, "config.page_tokens", minimum=1)
        tile_tokens = _require_int(self.tile_tokens, "config.tile_tokens", minimum=1)
        panel_slots = _require_int(
            self.panel_slots, "config.panel_slots", minimum=2, maximum=MAX_PANEL_SLOTS
        )
        threads = _require_int(self.threads, "config.threads", minimum=_WARP_SIZE)
        _require_int(self.regs_per_thread, "config.regs_per_thread", minimum=1)
        _require_int(self.static_smem, "config.static_smem", minimum=0)
        _require_int(self.dynamic_smem, "config.dynamic_smem", minimum=0)
        _require_bool(self.graph_launch, "config.graph_launch")

        for uname in (
            "lsu_unit",
            "fma_unit",
            "imad_unit",
            "sfu_unit",
            "tensor_bf16_unit",
            "tensor_fp8_unit",
            "uniform_unit",
            "branch_unit",
        ):
            _require_nonempty_str(getattr(self, uname), f"config.{uname}")

        if num_heads != _EXPECTED_NUM_HEADS or heads_per_cta != _EXPECTED_HEADS_PER_CTA:
            raise PlanError(
                f"CSAConsumerConfig models NUM_HEADS={_EXPECTED_NUM_HEADS}, "
                f"heads_per_cta={_EXPECTED_HEADS_PER_CTA} (REPLICATE_H=2); "
                f"got num_heads={num_heads}, heads_per_cta={heads_per_cta}"
            )
        if head_dim != _EXPECTED_HEAD_DIM:
            raise PlanError(
                f"CSAConsumerConfig models DSV4 head_dim={_EXPECTED_HEAD_DIM}, got {head_dim}"
            )
        if nope_bytes != _EXPECTED_NOPE_BYTES or rope_bytes != _EXPECTED_ROPE_BYTES:
            raise PlanError(
                f"CSAConsumerConfig models nope_bytes={_EXPECTED_NOPE_BYTES}, "
                f"rope_bytes={_EXPECTED_ROPE_BYTES}; got ({nope_bytes}, {rope_bytes})"
            )
        if scale_bytes != _EXPECTED_SCALE_BYTES:
            raise PlanError(
                f"CSAConsumerConfig models scale_bytes={_EXPECTED_SCALE_BYTES}, got {scale_bytes}"
            )
        if tile_tokens != _EXPECTED_TILE_TOKENS:
            raise PlanError(
                f"CSAConsumerConfig models BI={_EXPECTED_TILE_TOKENS}, got {tile_tokens}"
            )
        if threads != _EXPECTED_THREADS:
            raise PlanError(
                f"CSAConsumerConfig models threads={_EXPECTED_THREADS} (12 warps), got {threads}"
            )
        if self.page_bytes % 32 != 0:
            raise PlanError(
                f"page_bytes ({self.page_bytes} = page_tokens {page_tokens} * "
                f"{self.slot_bytes + scale_bytes}) must be 32-byte aligned for bulk cp_async "
                f"(page_tokens must be divisible by 4)"
            )
        if panel_slots < 2:
            raise PlanError(f"panel_slots must be >= 2 for 2-stage SMEM ring, got {panel_slots}")

    @property
    def replicate_h(self) -> int:
        return self.num_heads // self.heads_per_cta

    @property
    def slot_bytes(self) -> int:
        return self.nope_bytes + self.rope_bytes

    @property
    def footer_offset(self) -> int:
        return self.page_tokens * self.slot_bytes

    @property
    def page_bytes(self) -> int:
        return self.page_tokens * (self.slot_bytes + self.scale_bytes)

    @property
    def warps(self) -> int:
        return self.threads // _WARP_SIZE


def _to_int32_array(values: Sequence[int] | array.array, name: str) -> array.array:
    if isinstance(values, array.array) and values.typecode == _INT32_CODE:
        return values
    arr = array.array(_INT32_CODE)
    try:
        for idx, val in enumerate(values):
            if type(val) is not int or val < -(1 << 31) or val > MAX_INT32:
                raise PlanError(
                    f"{name}[{idx}] must be a 32-bit signed integer, got {val!r}"
                )
            arr.append(val)
    except TypeError as exc:
        raise PlanError(f"Expected sequence of int32 values for {name}: {exc}") from exc
    return arr


def _validate_arrays_subdir(subdir: str) -> str:
    if not isinstance(subdir, str):
        raise PlanError(f"Expected string for arrays_subdir, got {type(subdir).__name__}")
    if subdir == "":
        return ""
    if not subdir.isascii() or subdir.startswith("/") or "\\" in subdir:
        raise PlanError(f"Invalid relative POSIX path for arrays_subdir: {subdir!r}")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in subdir):
        raise PlanError(f"arrays_subdir must not contain whitespace or control chars: {subdir!r}")
    segs = subdir.split("/")
    if any(seg in ("", ".", "..") for seg in segs):
        raise PlanError(f"arrays_subdir contains empty, '.' or '..' segment: {subdir!r}")
    return subdir


def _write_i32_array(
    out_arrays_dir: Path,
    arrays_subdir: str,
    filename: str,
    shape: list[int],
    data: array.array,
) -> dict[str, Any]:
    relpath = f"{arrays_subdir}/{filename}" if arrays_subdir else filename
    target = out_arrays_dir / relpath
    target.parent.mkdir(parents=True, exist_ok=True)
    if sys.byteorder != "little":
        le = array.array(_INT32_CODE, data)
        le.byteswap()
        raw = le.tobytes()
    else:
        raw = data.tobytes()
    digest = hashlib.sha256(raw).hexdigest()
    target.write_bytes(raw)
    return {
        "file": relpath,
        "dtype": "int32",
        "shape": shape,
        "sha256": digest,
    }


def _validate_counts_and_slots(
    *,
    slots_arr: array.array,
    counts_arr: array.array,
    num_rows: int,
    width: int,
    max_slots: int,
    slots_name: str,
    counts_name: str,
) -> None:
    if len(counts_arr) != num_rows:
        raise PlanError(
            f"{counts_name} length ({len(counts_arr)}) must equal num_rows ({num_rows})"
        )
    expected_len = num_rows * width
    if len(slots_arr) != expected_len:
        raise PlanError(
            f"{slots_name} length ({len(slots_arr)}) must equal num_rows * width ({expected_len})"
        )

    all_full = True
    for r, cnt in enumerate(counts_arr):
        if cnt < 0 or cnt > width:
            raise PlanError(
                f"{counts_name}[{r}]={cnt} out of valid range [0, {width}]"
            )
        if cnt != width:
            all_full = False

    if expected_len == 0:
        return

    if all_full:
        lo = min(slots_arr)
        hi = max(slots_arr)
        if lo < 0 or hi >= max_slots:
            for idx, val in enumerate(slots_arr):
                if val < 0 or val >= max_slots:
                    r, col = divmod(idx, width)
                    raise PlanError(
                        f"Active slot {slots_name}[{r}, {col}]={val} out of pool range "
                        f"[0, {max_slots})"
                    )
        return

    for r in range(num_rows):
        cnt = counts_arr[r]
        base = r * width
        if cnt > 0:
            active = slots_arr[base : base + cnt]
            if min(active) < 0 or max(active) >= max_slots:
                for col, val in enumerate(active):
                    if val < 0 or val >= max_slots:
                        raise PlanError(
                            f"Active slot {slots_name}[{r}, {col}]={val} out of pool range "
                            f"[0, {max_slots})"
                        )
        if cnt < width:
            padded = slots_arr[base + cnt : base + width]
            if min(padded) != -1 or max(padded) != -1:
                for offset, val in enumerate(padded):
                    if val != -1:
                        raise PlanError(
                            f"Padded slot {slots_name}[{r}, {cnt + offset}]={val} must be -1 "
                            f"(beyond {counts_name}[{r}]={cnt})"
                        )


def _pad_slots_to_tile_multiple(
    slots_arr: array.array,
    num_rows: int,
    width: int,
    width_padded: int,
) -> array.array:
    if width == width_padded:
        return slots_arr
    pad_tail = array.array(_INT32_CODE, [-1] * (width_padded - width))
    out = array.array(_INT32_CODE)
    for r in range(num_rows):
        base = r * width
        out.extend(slots_arr[base : base + width])
        out.extend(pad_tail)
    return out


def _build_tile_token_tables(
    counts_arr: array.array,
    slots_padded: array.array,
    num_rows: int,
    width_padded: int,
    tile_tokens: int,
) -> tuple[
    array.array,
    array.array,
    array.array,
    array.array,
    array.array,
    array.array,
    int,
]:
    """Build per-row tile counts, IO/math valid token tables, and pipelined RoPE tail tables.

    For each ``(row, tile, math_warp)`` with ``tok in [0, 8]`` valid tokens:
      - ``rope_pre`` is ``max(0, tok - 1)`` (pipelined leading RoPE loads).
      - ``rope_tail`` is ``min(1, tok)`` (final RoPE load carrying the &req wait).
      - ``rope_last_slots`` holds the exact physical slot of token ``tok - 1``
        when ``tok > 0``, or ``-1`` when ``tok == 0`` (never accessed because
        ``rope_tail == 0`` skips the tail loop).
    """
    tiles_arr = array.array(_INT32_CODE)
    max_tiles = 0
    for cnt in counts_arr:
        t = _ceil_div(cnt, tile_tokens) if cnt > 0 else 0
        tiles_arr.append(t)
        if t > max_tiles:
            max_tiles = t

    max_tiles_arr = max(1, max_tiles)
    io_tokens = array.array(_INT32_CODE)
    math_tokens = array.array(_INT32_CODE)
    rope_pre = array.array(_INT32_CODE)
    rope_tail = array.array(_INT32_CODE)
    rope_last_slots = array.array(_INT32_CODE)

    for r in range(num_rows):
        cnt = counts_arr[r]
        full_tiles = cnt // tile_tokens
        rem = cnt - full_tiles * tile_tokens
        row_base = r * width_padded

        for t in range(full_tiles):
            tile_base = row_base + t * tile_tokens
            io_tokens.extend(_FULL_IO_TILE)
            math_tokens.extend(_FULL_MATH_TILE)
            rope_pre.extend(_FULL_ROPE_PRE_TILE)
            rope_tail.extend(_FULL_ROPE_TAIL_TILE)
            rope_last_slots.extend(slots_padded[tile_base + 7 : tile_base + tile_tokens : 8])

        written = full_tiles
        if rem > 0:
            tile_base = row_base + full_tiles * tile_tokens
            io_0 = 32 if rem >= 32 else rem
            io_1 = rem - 32 if rem > 32 else 0
            io_tokens.append(io_0)
            io_tokens.append(io_1)
            for m in range(_MATH_WARPS):
                left = rem - m * 8
                tok = 8 if left >= 8 else (left if left > 0 else 0)
                math_tokens.append(tok)
                if tok > 0:
                    rope_pre.append(tok - 1)
                    rope_tail.append(1)
                    rope_last_slots.append(slots_padded[tile_base + m * 8 + (tok - 1)])
                else:
                    rope_pre.append(0)
                    rope_tail.append(0)
                    rope_last_slots.append(-1)
            written += 1

        for _ in range(max_tiles_arr - written):
            io_tokens.extend(_ZERO_IO_TILE)
            math_tokens.extend(_ZERO_MATH_TILE)
            rope_pre.extend(_ZERO_MATH_TILE)
            rope_tail.extend(_ZERO_MATH_TILE)
            rope_last_slots.extend(_NEG1_ROPE_TILE)

    return (
        tiles_arr,
        io_tokens,
        math_tokens,
        rope_pre,
        rope_tail,
        rope_last_slots,
        max_tiles_arr,
    )


def _index_spec(
    array_id: str,
    *,
    offset: int = 0,
    cta: int = 0,
    cta_div: int = 1,
    warp: int = 0,
    lane: int = 0,
    loop: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "array": array_id,
        "offset": offset,
        "cta": cta,
        "cta_div": cta_div,
        "warp": warp,
        "lane": lane,
        "loop": [] if loop is None else list(loop),
    }


def _slot_spec(
    *,
    base: int = 0,
    warp: int = 0,
    loop: int = 0,
    offset: int = 0,
    mod: int = 2,
) -> dict[str, Any]:
    return {
        "base": base,
        "warp": warp,
        "loop": loop,
        "offset": offset,
        "mod": mod,
    }


def _issue(
    unit: str,
    n: int,
    *,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "issue",
        "unit": unit,
        "n": n,
        "after": [] if after is None else list(after),
        "token": token,
    }


def _wait(tokens: list[str]) -> dict[str, Any]:
    return {"op": "wait", "tokens": list(tokens)}


def _barrier(barrier_id: int, warps: int) -> dict[str, Any]:
    return {"op": "barrier", "id": barrier_id, "warps": warps}


def _loop(count: int | dict[str, Any], body: list[dict[str, Any]]) -> dict[str, Any]:
    return {"op": "loop", "count": count, "body": body}


def _load(
    unit: str,
    buffer: str,
    *,
    nbytes: int,
    lanes: int | dict[str, Any],
    offset: int = 0,
    cta: int = 0,
    warp: int = 0,
    lane: int = 0,
    loop: list[int] | None = None,
    gather: dict[str, Any] | None = None,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "load",
        "unit": unit,
        "buffer": buffer,
        "bytes": nbytes,
        "lanes": lanes,
        "address": {
            "offset": offset,
            "cta": cta,
            "warp": warp,
            "lane": lane,
            "loop": [] if loop is None else list(loop),
            "gather": gather,
        },
        "after": [] if after is None else list(after),
        "token": token,
    }


def _store(
    unit: str,
    buffer: str,
    *,
    nbytes: int,
    lanes: int | dict[str, Any],
    offset: int = 0,
    cta: int = 0,
    warp: int = 0,
    lane: int = 0,
    loop: list[int] | None = None,
    gather: dict[str, Any] | None = None,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "store",
        "unit": unit,
        "buffer": buffer,
        "bytes": nbytes,
        "lanes": lanes,
        "address": {
            "offset": offset,
            "cta": cta,
            "warp": warp,
            "lane": lane,
            "loop": [] if loop is None else list(loop),
            "gather": gather,
        },
        "after": [] if after is None else list(after),
        "token": token,
    }


def _cp_async(
    unit: str,
    buffer: str,
    *,
    nbytes: int,
    lanes: int | dict[str, Any],
    slot: dict[str, Any],
    offset: int = 0,
    cta: int = 0,
    warp: int = 0,
    lane: int = 0,
    loop: list[int] | None = None,
    gather: dict[str, Any] | None = None,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "cp_async",
        "unit": unit,
        "buffer": buffer,
        "bytes": nbytes,
        "lanes": lanes,
        "address": {
            "offset": offset,
            "cta": cta,
            "warp": warp,
            "lane": lane,
            "loop": [] if loop is None else list(loop),
            "gather": gather,
        },
        "slot": slot,
        "after": [] if after is None else list(after),
        "token": token,
    }


def _prologue_init_ops(config: CSAConsumerConfig) -> list[dict[str, Any]]:
    """01 Prologue Init (all 12 warps): load lens/counts, uniform/imad/branch/lsu init, CTA_INIT."""
    row_gather = {
        "div": 1,
        "mul_q": 4,
        "mul_r": 0,
        "index": _index_spec("row_ids", cta=1, cta_div=config.replicate_h),
    }
    return [
        _load(
            config.lsu_unit,
            "lens",
            nbytes=4,
            lanes=1,
            gather=row_gather,
            token="p_len",
        ),
        _load(
            config.lsu_unit,
            "counts",
            nbytes=4,
            lanes=1,
            gather=row_gather,
            token="p_cnt",
        ),
        _wait(["p_len", "p_cnt"]),
        # Compiled SASS Phase 01 (attention.sass.gz): 14 imad + 38 uniform + 2 branch + 4 lsu.
        _issue(config.imad_unit, 14),
        _issue(config.uniform_unit, 38),
        _issue(config.branch_unit, 2),
        _issue(config.lsu_unit, 4),  # 2 smem + 1 arv + 1 extra gmem/const
        _barrier(_BARRIER_CTA_INIT, _TOTAL_WARPS),
    ]


def _prologue_math_q_ops(config: CSAConsumerConfig) -> list[dict[str, Any]]:
    """03 Prologue MathQ (warps 0..7): Q staging GMEM->SMEM + preload_q_rope_regs (q_stage.cuh).

    Each of the 8 math warps loads 64 x 32 x 2 B = 4,096 B (32,768 B/CTA = 1,024 sectors).
    Compiled SASS Phase 03 per math warp: 64 Q loads + 89 lsu (64 sts + 17 meta + 8 LDSM)
    + 760 imad (63*11 + 67) + 24 fma + 14 uniform + 40 branch + 3 math barriers (24 arrivals).
    """
    cta_q_bytes = config.heads_per_cta * config.head_dim * 2  # 32,768 B
    warp_q_bytes = cta_q_bytes // _MATH_WARPS  # 4,096 B
    return [
        _loop(
            63,
            [
                _load(
                    config.lsu_unit,
                    "q",
                    nbytes=2,
                    lanes=32,
                    offset=0,
                    cta=cta_q_bytes,
                    warp=warp_q_bytes,
                    lane=2,
                    loop=[64],
                    gather=None,
                    token=None,
                ),
                _issue(config.lsu_unit, 1),  # st.shared
                _issue(config.imad_unit, 11),  # Q swizzle / address arithmetic per iter
            ],
        ),
        _load(
            config.lsu_unit,
            "q",
            nbytes=2,
            lanes=32,
            offset=63 * 64,
            cta=cta_q_bytes,
            warp=warp_q_bytes,
            lane=2,
            loop=[],
            gather=None,
            token="q_last",
        ),
        _wait(["q_last"]),
        _issue(config.lsu_unit, 1),  # 64th st.shared
        # Remaining Phase 03 Q-stage compute and metadata (63*11 + 67 = 760 imad/warp).
        _issue(config.imad_unit, 67),
        _issue(config.fma_unit, 24),
        _issue(config.uniform_unit, 14),
        _issue(config.branch_unit, 40),
        _issue(config.lsu_unit, 17),
        _barrier(_BARRIER_MATH, _MATH_WARPS),
        _issue(config.lsu_unit, 8),  # preload_q_rope_regs LDSM
        _barrier(_BARRIER_MATH, _MATH_WARPS),
        _barrier(_BARRIER_MATH, _MATH_WARPS),
    ]


def _active_io_tile_loop(
    config: CSAConsumerConfig,
    *,
    tiles_arr: str,
    io_tok_arr: str,
    io_stride: int,
    slots_arr: str,
    slots_stride: int,
    idx_buf: str,
    idx_row_bytes: int,
    pool_buf: str,
    slot_offset: int = 0,
) -> dict[str, Any]:
    """02 IO_Load for Role 2 (active IO warps 8..9): index/scale gather + 32-iter UBLKCP loop."""
    slot = _slot_spec(base=0, warp=0, loop=0, offset=slot_offset, mod=config.panel_slots)
    row_gather_d1 = {
        "div": 1,
        "mul_q": idx_row_bytes,
        "mul_r": 0,
        "index": _index_spec("row_ids", cta=1, cta_div=config.replicate_h, loop=[0]),
    }
    scale_gather_d1 = {
        "div": config.page_tokens,
        "mul_q": config.page_bytes,
        "mul_r": config.scale_bytes,
        "index": _index_spec(
            slots_arr,
            offset=-_MATH_WARPS * 32,
            cta=slots_stride,
            cta_div=config.replicate_h,
            warp=32,
            lane=1,
            loop=[config.tile_tokens],
        ),
    }
    nope_gather_d2 = {
        "div": config.page_tokens,
        "mul_q": config.page_bytes,
        "mul_r": config.slot_bytes,
        "index": _index_spec(
            slots_arr,
            offset=-_MATH_WARPS * 32,
            cta=slots_stride,
            cta_div=config.replicate_h,
            warp=32,
            lane=0,
            loop=[config.tile_tokens, 1],
        ),
    }

    def _make_io_lanes() -> dict[str, Any]:
        return _index_spec(
            io_tok_arr,
            offset=-_MATH_WARPS,
            cta=io_stride,
            cta_div=config.replicate_h,
            warp=1,
            lane=0,
            loop=[_ACTIVE_IO_WARPS],
        )

    body: list[dict[str, Any]] = [
        {"op": "panel_acquire", "slot": dict(slot)},
        # Load up to 32 int32 physical slot indices per active IO warp (prefill_mg.cuh).
        _load(
            config.lsu_unit,
            idx_buf,
            nbytes=4,
            lanes=_make_io_lanes(),
            offset=-_MATH_WARPS * 128,
            cta=0,
            warp=128,
            lane=4,
            loop=[config.tile_tokens * 4],
            gather=row_gather_d1,
            token="t_idx",
        ),
        _wait(["t_idx"]),
        # Compiled SASS Phase 02 pre-peeling: 76 imad + 15 uniform + 16 branch + 5 lsu.
        _issue(config.imad_unit, 76),
        _issue(config.uniform_unit, 15),
        _issue(config.branch_unit, 16),
        _issue(config.lsu_unit, 5),
        # Load 8-byte UE8M0 scale footers from paged KV pool.
        _load(
            config.lsu_unit,
            pool_buf,
            nbytes=config.scale_bytes,
            lanes=_make_io_lanes(),
            offset=config.footer_offset,
            cta=0,
            warp=0,
            lane=0,
            loop=[0],
            gather=scale_gather_d1,
            token="t_sc",
        ),
        # Compiled ptxas 32-iter UBLKCP warp-peeling loop: 448 B TMA copy + 7 imad + 2 branch.
        _loop(
            _make_io_lanes(),
            [
                _cp_async(
                    config.lsu_unit,
                    pool_buf,
                    nbytes=config.nope_bytes,
                    lanes=1,
                    slot=dict(slot),
                    offset=0,
                    cta=0,
                    warp=0,
                    lane=0,
                    loop=[0, 0],
                    gather=nope_gather_d2,
                    token=None,
                ),
                _issue(config.imad_unit, 7),
                _issue(config.branch_unit, 2),
            ],
        ),
        _wait(["t_sc"]),
        {
            "op": "panel_commit",
            "slot": dict(slot),
            "producers": _TOTAL_IO_WARPS,
            "readers": _MATH_WARPS,
        },
    ]
    return _loop(
        _index_spec(tiles_arr, cta=1, cta_div=config.replicate_h),
        body,
    )


def _barrier_io_tile_loop(
    config: CSAConsumerConfig,
    *,
    tiles_arr: str,
    slot_offset: int = 0,
) -> dict[str, Any]:
    """02 IO_Load for Role 3 (barrier-only IO warps 10..11): participate in panel sync only."""
    slot = _slot_spec(base=0, warp=0, loop=0, offset=slot_offset, mod=config.panel_slots)
    return _loop(
        _index_spec(tiles_arr, cta=1, cta_div=config.replicate_h),
        [
            {"op": "panel_acquire", "slot": dict(slot)},
            {
                "op": "panel_commit",
                "slot": dict(slot),
                "producers": _TOTAL_IO_WARPS,
                "readers": _MATH_WARPS,
            },
        ],
    )


def _math_tile_loop(
    config: CSAConsumerConfig,
    *,
    is_warp0: bool,
    tiles_arr: str,
    math_tok_arr: str,
    rope_pre_arr: str,
    rope_tail_arr: str,
    rope_last_slots_arr: str,
    math_stride: int,
    slots_arr: str,
    slots_stride: int,
    idx_buf: str,
    idx_row_bytes: int,
    pool_buf: str,
    slot_offset: int = 0,
) -> dict[str, Any]:
    """Phases 04..09 per tile for math warps (Role 0 = warp 0, Role 1 = warps 1..7).

    Matches 100%-conserved compiled SM120 SASS instruction counts and intra-phase
    scoreboard chains (``attention.sass.gz`` / ``prefill_mg.cuh`` / ``xv_rope_mma.cuh``):
      - 04 WaitMeta: panel_wait + idx load + 59 imad + 28 uniform + 3 branch + 2 lsu
      - 05 QK: overlapped QK_RoPE pre-loads + 28-step QK_NoPE chain + QK_RoPE tail &req + 8 HMMA
      - 06 Softmax: pre-bar + Warp-0 9-deep serial FMNMX reduction + post-bar exp/rescale
      - 07 PV_NoPE: 7 V-chunks (4 sfu->8 fma->14 imad->4 lsu->bar->28 lsu->14 imad->4 QMMA) + 2 bars
      - 08 PV_RoPE+FFMA: 8 LDS.128 + 16 LD.E.U16 with &req wait + 4 chained LDSM->HMMA + 65 FFMA/FADD
      - 09 RelNextWait: 3 imad + 5 uniform + 3 branch + 3 lsu + panel_release
    """
    slot = _slot_spec(base=0, warp=0, loop=0, offset=slot_offset, mod=config.panel_slots)

    def _make_math_idx(arr_name: str) -> dict[str, Any]:
        return _index_spec(
            arr_name,
            offset=0,
            cta=math_stride,
            cta_div=config.replicate_h,
            warp=1,
            lane=0,
            loop=[_MATH_WARPS],
        )

    def _make_pre_rope_gather() -> dict[str, Any]:
        return {
            "div": config.page_tokens,
            "mul_q": config.page_bytes,
            "mul_r": config.slot_bytes,
            "index": _index_spec(
                slots_arr,
                offset=0,
                cta=slots_stride,
                cta_div=config.replicate_h,
                warp=8,
                lane=0,
                loop=[config.tile_tokens, 1],
            ),
        }

    def _make_tail_rope_gather() -> dict[str, Any]:
        return {
            "div": config.page_tokens,
            "mul_q": config.page_bytes,
            "mul_r": config.slot_bytes,
            "index": _index_spec(
                rope_last_slots_arr,
                offset=0,
                cta=math_stride,
                cta_div=config.replicate_h,
                warp=1,
                lane=0,
                loop=[_MATH_WARPS, 0],
            ),
        }

    row_gather_d1 = {
        "div": 1,
        "mul_q": idx_row_bytes,
        "mul_r": 0,
        "index": _index_spec("row_ids", cta=1, cta_div=config.replicate_h, loop=[0]),
    }

    body: list[dict[str, Any]] = [
        # 04 WaitMeta
        {"op": "panel_wait", "slot": dict(slot)},
        _load(
            config.lsu_unit,
            idx_buf,
            nbytes=4,
            lanes=_make_math_idx(math_tok_arr),
            offset=0,
            cta=0,
            warp=32,
            lane=4,
            loop=[config.tile_tokens * 4],
            gather=row_gather_d1,
            token="m_idx",
        ),
        _wait(["m_idx"]),
        _issue(config.imad_unit, 59),
        _issue(config.uniform_unit, 28),
        _issue(config.branch_unit, 3),
        _issue(config.lsu_unit, 2),
        # 05 QK: QK_RoPE leading tokens prefetch overlapped with QK_NoPE (#1242..1294).
        _loop(
            _make_math_idx(rope_pre_arr),
            [
                _load(
                    config.lsu_unit,
                    pool_buf,
                    nbytes=16,
                    lanes=8,
                    offset=config.nope_bytes,
                    cta=0,
                    warp=0,
                    lane=16,
                    loop=[0, 0],
                    gather=_make_pre_rope_gather(),
                    token=None,
                )
            ],
        ),
        # QK_NoPE 28-step k16 scoreboard chain: 4 lsu -> 4 imad (F2FP) -> 8 fma -> 2 bf16 HMMA.
        _loop(
            28,
            [
                _issue(config.lsu_unit, 4, token="qk_lds"),
                _issue(config.imad_unit, 4, after=["qk_lds"], token="qk_u"),
                _issue(config.fma_unit, 8, after=["qk_u"], token="qk_f"),
                _issue(config.tensor_bf16_unit, 2, after=["qk_f"]),
            ],
        ),
        # Post-loop QK_NoPE remainder (112+7=119 lsu, 112+18=130 imad, 4 uniform).
        _issue(config.lsu_unit, 7),
        _issue(config.imad_unit, 18),
        _issue(config.uniform_unit, 4),
        # Final QK_RoPE token + &req wait before QK_RoPE HMMA (64 HMMA/tile = 8/warp).
        _loop(
            _make_math_idx(rope_tail_arr),
            [
                _load(
                    config.lsu_unit,
                    pool_buf,
                    nbytes=16,
                    lanes=8,
                    offset=config.nope_bytes,
                    cta=0,
                    warp=0,
                    lane=16,
                    loop=[0, 0],
                    gather=_make_tail_rope_gather(),
                    token="qkr_ld",
                ),
                _wait(["qkr_ld"]),
            ],
        ),
        _issue(config.tensor_bf16_unit, 8),
        # 06 Softmax: pre-barrier warp reduction (8 SHFL + 4 STS).
        _issue(config.fma_unit, 24),
        _issue(config.imad_unit, 16),
        _issue(config.lsu_unit, 12),
        _barrier(_BARRIER_MATH, _MATH_WARPS),
    ]

    if is_warp0:
        # Warp 0 exclusive serial FMNMX reduction chain (#1525..1554).
        body.extend(
            [
                _issue(config.lsu_unit, 10, token="m0_l"),
                _wait(["m0_l"]),
                _loop(
                    9,
                    [
                        _issue(config.fma_unit, 1, token="m0_m"),
                        _wait(["m0_m"]),
                    ],
                ),
                _issue(config.fma_unit, 1, token="m0_sub"),
                _issue(config.sfu_unit, 1, after=["m0_sub"], token="m0_ex"),
                _issue(config.lsu_unit, 3, after=["m0_ex"]),
            ]
        )

    body.extend(
        [
            _barrier(_BARRIER_MATH, _MATH_WARPS),  # #1554
            _issue(config.fma_unit, 139),
            _issue(config.sfu_unit, 8),  # 64 MUFU.EX2 / 8 warps
            _issue(config.imad_unit, 55),
            _issue(config.uniform_unit, 6),
            _issue(config.branch_unit, 9),
            _issue(config.lsu_unit, 43),
            _barrier(_BARRIER_MATH, _MATH_WARPS),
            _issue(config.fma_unit, 2),
            _issue(config.lsu_unit, 2),
            _barrier(_BARRIER_MATH, _MATH_WARPS),
            # 07 PV_NoPE: 7 V-chunks + 2 post-chunk barriers (9 barriers total).
            _loop(
                7,
                [
                    _issue(config.sfu_unit, 4, token="pv_rcp"),  # MUFU.RCP
                    _issue(config.fma_unit, 8, after=["pv_rcp"], token="pv_fma"),  # FMUL
                    _issue(config.imad_unit, 14, after=["pv_fma"], token="pv_f2fp"),  # F2FP+PRMT
                    _issue(config.lsu_unit, 4, after=["pv_f2fp"]),  # STS.U16
                    _barrier(_BARRIER_MATH, _MATH_WARPS),
                    _issue(config.lsu_unit, 28, token="pv_lds"),  # LDS + LDSM
                    _issue(config.imad_unit, 14, after=["pv_lds"], token="pv_prmt"),  # V PRMT
                    _issue(config.tensor_fp8_unit, 4, after=["pv_prmt"]),  # 4 x QMMA
                ],
            ),
            # Post-chunk PV_NoPE (#2391..2402).
            _issue(config.fma_unit, 3),
            _issue(config.imad_unit, 3),
            _issue(config.uniform_unit, 5),
            _barrier(_BARRIER_MATH, _MATH_WARPS),  # #2391
            _issue(config.lsu_unit, 6),
            _barrier(_BARRIER_MATH, _MATH_WARPS),  # #2402
            # 08 PV_RoPE + FFMA: 8 LDS.128 + 16 LD.E.U16 (2 x 64B/tok) with &req={5} wait.
            _issue(config.lsu_unit, 8),
            _loop(
                _make_math_idx(rope_pre_arr),
                [
                    _load(
                        config.lsu_unit,
                        pool_buf,
                        nbytes=8,
                        lanes=8,
                        offset=config.nope_bytes,
                        cta=0,
                        warp=0,
                        lane=8,
                        loop=[0, 0],
                        gather=_make_pre_rope_gather(),
                        token=None,
                    ),
                    _load(
                        config.lsu_unit,
                        pool_buf,
                        nbytes=8,
                        lanes=8,
                        offset=config.nope_bytes + 64,
                        cta=0,
                        warp=0,
                        lane=8,
                        loop=[0, 0],
                        gather=_make_pre_rope_gather(),
                        token=None,
                    ),
                ],
            ),
            _loop(
                _make_math_idx(rope_tail_arr),
                [
                    _load(
                        config.lsu_unit,
                        pool_buf,
                        nbytes=8,
                        lanes=8,
                        offset=config.nope_bytes,
                        cta=0,
                        warp=0,
                        lane=8,
                        loop=[0, 0],
                        gather=_make_tail_rope_gather(),
                        token="pvr_a",
                    ),
                    _load(
                        config.lsu_unit,
                        pool_buf,
                        nbytes=8,
                        lanes=8,
                        offset=config.nope_bytes + 64,
                        cta=0,
                        warp=0,
                        lane=8,
                        loop=[0, 0],
                        gather=_make_tail_rope_gather(),
                        token="pvr_b",
                    ),
                    _wait(["pvr_a", "pvr_b"]),
                ],
            ),
            # 4 chained k-steps (#2518..2772): 8 PRMT -> 2 LDSM -> 2 HMMA -> wait.
            _loop(
                4,
                [
                    _issue(config.imad_unit, 8, token="pvr_p"),
                    _issue(config.lsu_unit, 2, after=["pvr_p"], token="pvr_ldsm"),
                    _issue(config.tensor_bf16_unit, 2, after=["pvr_ldsm"], token="pvr_hmma"),
                    _wait(["pvr_hmma"]),
                ],
            ),
            # Post-HMMA PV_RoPE accumulation (#2717..2783: 65 FFMA/FADD per warp = 5,200/CTA).
            _issue(config.lsu_unit, 2),
            _issue(config.fma_unit, 65),
            _issue(config.uniform_unit, 4),
            _issue(config.branch_unit, 4),
            # 09 RelNextWait
            _issue(config.imad_unit, 3),
            _issue(config.uniform_unit, 5),
            _issue(config.branch_unit, 3),
            _issue(config.lsu_unit, 3),
            {"op": "panel_release", "slot": dict(slot)},
        ]
    )
    return _loop(
        _index_spec(tiles_arr, cta=1, cta_div=config.replicate_h),
        body,
    )


def _epilogue_math_ops(config: CSAConsumerConfig, *, is_warp0: bool) -> list[dict[str, Any]]:
    """10 Epilogue (warps 0..7): Warp-0 serial reduction, attn_sink, normalize, store out/out_lse."""
    cta_out_bytes = config.heads_per_cta * config.head_dim * 2  # 32,768 B
    warp_out_bytes = cta_out_bytes // _MATH_WARPS  # 4,096 B
    sink_half_bytes = config.heads_per_cta * 4  # 128 B
    sink_gather = {
        "div": 1,
        "mul_q": sink_half_bytes,
        "mul_r": 0,
        "index": _index_spec("cta_half", cta=1, cta_div=1),
    }

    ops: list[dict[str, Any]] = [
        _barrier(_BARRIER_MATH, _MATH_WARPS),
    ]
    if is_warp0:
        # Warp 0 exclusive epilogue reduction before broadcast barrier.
        ops.extend(
            [
                _issue(config.lsu_unit, 8, token="ep_l"),
                _wait(["ep_l"]),
                _loop(
                    8,
                    [
                        _issue(config.fma_unit, 1, token="ep_a"),
                        _wait(["ep_a"]),
                    ],
                ),
                _issue(config.lsu_unit, 1),
            ]
        )
    ops.extend(
        [
            _barrier(_BARRIER_MATH, _MATH_WARPS),
            _load(
                config.lsu_unit,
                "attn_sink",
                nbytes=4,
                lanes=32,
                offset=0,
                cta=0,
                warp=0,
                lane=4,
                loop=[],
                gather=sink_gather,
                token="ep_sink",
            ),
            _wait(["ep_sink"]),
            _issue(config.sfu_unit, 8),
        ]
    )
    if is_warp0:
        # 8 * 8 + 6 = 70 SFU total in Epilogue (exact SASS count).
        ops.append(_issue(config.sfu_unit, 6))
    ops.extend(
        [
            _issue(config.fma_unit, 107),
            _issue(config.imad_unit, 168),
            _issue(config.uniform_unit, 19),
            _issue(config.branch_unit, 59),
            _issue(config.lsu_unit, 50),
            _barrier(_BARRIER_MATH, _MATH_WARPS),
            _barrier(_BARRIER_MATH, _MATH_WARPS),
            _barrier(_BARRIER_MATH, _MATH_WARPS),
            # Store BF16 output: 8 warps x 8 iters x 32 lanes x 16 B = 32,768 B/CTA (1,024 sectors).
            _loop(
                8,
                [
                    _store(
                        config.lsu_unit,
                        "out",
                        nbytes=16,
                        lanes=32,
                        offset=0,
                        cta=cta_out_bytes,
                        warp=warp_out_bytes,
                        lane=16,
                        loop=[512],
                        gather=None,
                        token=None,
                    )
                ],
            ),
        ]
    )
    if is_warp0:
        # Store FP32 log-sum-exp: 32 lanes x 4 B = 128 B/CTA (4 sectors).
        ops.append(
            _store(
                config.lsu_unit,
                "out_lse",
                nbytes=4,
                lanes=32,
                offset=0,
                cta=sink_half_bytes,
                warp=0,
                lane=4,
                loop=[],
                gather=None,
                token=None,
            )
        )
    return ops


def _place_buffers(
    *,
    capacity_rows: int,
    window_padded: int,
    top_k_padded: int,
    pool_main_pages: int,
    pool_extra_pages: int,
    config: CSAConsumerConfig,
) -> dict[str, dict[str, int]]:
    specs = (
        ("q", capacity_rows * config.num_heads * config.head_dim * 2),
        ("local_idx", capacity_rows * window_padded * 4),
        ("extra_idx", capacity_rows * top_k_padded * 4),
        ("lens", capacity_rows * 4),
        ("counts", capacity_rows * 4),
        ("pool_main", pool_main_pages * config.page_bytes),
        ("pool_extra", pool_extra_pages * config.page_bytes),
        ("attn_sink", config.num_heads * 4),
        ("out", capacity_rows * config.num_heads * config.head_dim * 2),
        ("out_lse", capacity_rows * config.num_heads * 4),
    )
    buffers: dict[str, dict[str, int]] = {}
    cursor = _BASE_ADDR
    for name, nbytes in specs:
        if nbytes < 1 or cursor + nbytes > MAX_ADDR:
            raise PlanError(
                f"Buffer {name!r} placement [{cursor}, {cursor + nbytes}) exceeds 2^47 ({MAX_ADDR})"
            )
        if cursor % BUFFER_ALIGN != 0:
            raise PlanError(f"Internal error: buffer {name!r} base {cursor} is unaligned")
        buffers[name] = {"base": cursor, "bytes": nbytes}
        cursor = _align_up(cursor + nbytes, _BUF_STEP_ALIGN)
    return buffers


def build_csa_consumer_plan(
    *,
    local_slots: Sequence[int] | array.array,
    extra_slots: Sequence[int] | array.array,
    lens: Sequence[int] | array.array,
    counts: Sequence[int] | array.array,
    num_rows: int,
    window: int,
    top_k: int,
    pool_main_pages: int,
    pool_extra_pages: int,
    out_arrays_dir: str | Path,
    arrays_subdir: str = "arrays",
    capacity_rows: int | None = None,
    config: CSAConsumerConfig = CSAConsumerConfig(),
    labels: Mapping[str, Any] | None = None,
    stream: int = 0,
    template_id: str = "csa_consumer",
    grid_id: str = "csa_attend",
) -> dict[str, Any]:
    """Write v4 binary arrays and return an ``andante.sm120.plan.v4`` CSA consumer plan."""
    if not isinstance(config, CSAConsumerConfig):
        raise PlanError(f"Expected CSAConsumerConfig, got {type(config).__name__}")

    n_rows = _require_int(num_rows, "num_rows", minimum=1, maximum=MAX_INT32 // config.replicate_h)
    cap_rows = (
        n_rows
        if capacity_rows is None
        else _require_int(capacity_rows, "capacity_rows", minimum=n_rows)
    )
    win = _require_int(window, "window", minimum=1)
    tk = _require_int(top_k, "top_k", minimum=1)
    main_pages = _require_int(pool_main_pages, "pool_main_pages", minimum=1)
    extra_pages = _require_int(pool_extra_pages, "pool_extra_pages", minimum=1)
    g_stream = _require_int(stream, "stream", minimum=0)
    tmpl_id = _require_nonempty_str(template_id, "template_id")
    g_id = _require_nonempty_str(grid_id, "grid_id")
    subdir = _validate_arrays_subdir(arrays_subdir)
    arrays_root = Path(out_arrays_dir)

    lens_arr = _to_int32_array(lens, "lens")
    counts_arr = _to_int32_array(counts, "counts")
    local_arr = _to_int32_array(local_slots, "local_slots")
    extra_arr = _to_int32_array(extra_slots, "extra_slots")

    max_main_slots = main_pages * config.page_tokens
    max_extra_slots = extra_pages * config.page_tokens

    _validate_counts_and_slots(
        slots_arr=local_arr,
        counts_arr=lens_arr,
        num_rows=n_rows,
        width=win,
        max_slots=max_main_slots,
        slots_name="local_slots",
        counts_name="lens",
    )
    _validate_counts_and_slots(
        slots_arr=extra_arr,
        counts_arr=counts_arr,
        num_rows=n_rows,
        width=tk,
        max_slots=max_extra_slots,
        slots_name="extra_slots",
        counts_name="counts",
    )

    # Pad index rows and slot arrays to multiples of tile_tokens (64) so static
    # bounds checks pass for partial final tiles when window or top_k is not a
    # multiple of 64; padded -1 entries are never accessed at runtime because
    # per-(row, tile) valid token arrays bound lanes and loop iterations.
    window_padded = _align_up(win, config.tile_tokens)
    top_k_padded = _align_up(tk, config.tile_tokens)

    local_slots_padded = _pad_slots_to_tile_multiple(local_arr, n_rows, win, window_padded)
    extra_slots_padded = _pad_slots_to_tile_multiple(extra_arr, n_rows, tk, top_k_padded)

    (
        local_tiles_arr,
        local_io_arr,
        local_math_arr,
        local_rope_pre_arr,
        local_rope_tail_arr,
        local_rope_last_arr,
        max_local_tiles_arr,
    ) = _build_tile_token_tables(
        lens_arr, local_slots_padded, n_rows, window_padded, config.tile_tokens
    )
    (
        extra_tiles_arr,
        extra_io_arr,
        extra_math_arr,
        extra_rope_pre_arr,
        extra_rope_tail_arr,
        extra_rope_last_arr,
        max_extra_tiles_arr,
    ) = _build_tile_token_tables(
        counts_arr, extra_slots_padded, n_rows, top_k_padded, config.tile_tokens
    )

    ctas = config.replicate_h * n_rows
    row_ids_arr = array.array(_INT32_CODE, range(n_rows))
    cta_half_arr = array.array(_INT32_CODE, (c % config.replicate_h for c in range(ctas)))

    arrays_manifest = {
        "row_ids": _write_i32_array(
            arrays_root, subdir, "row_ids.bin", [n_rows], row_ids_arr
        ),
        "cta_half": _write_i32_array(
            arrays_root, subdir, "cta_half.bin", [ctas], cta_half_arr
        ),
        "local_slots": _write_i32_array(
            arrays_root,
            subdir,
            "local_slots.bin",
            [n_rows, window_padded],
            local_slots_padded,
        ),
        "extra_slots": _write_i32_array(
            arrays_root,
            subdir,
            "extra_slots.bin",
            [n_rows, top_k_padded],
            extra_slots_padded,
        ),
        "local_tiles": _write_i32_array(
            arrays_root, subdir, "local_tiles.bin", [n_rows], local_tiles_arr
        ),
        "extra_tiles": _write_i32_array(
            arrays_root, subdir, "extra_tiles.bin", [n_rows], extra_tiles_arr
        ),
        "local_io_tokens": _write_i32_array(
            arrays_root,
            subdir,
            "local_io_tokens.bin",
            [n_rows, max_local_tiles_arr, _ACTIVE_IO_WARPS],
            local_io_arr,
        ),
        "extra_io_tokens": _write_i32_array(
            arrays_root,
            subdir,
            "extra_io_tokens.bin",
            [n_rows, max_extra_tiles_arr, _ACTIVE_IO_WARPS],
            extra_io_arr,
        ),
        "local_math_tokens": _write_i32_array(
            arrays_root,
            subdir,
            "local_math_tokens.bin",
            [n_rows, max_local_tiles_arr, _MATH_WARPS],
            local_math_arr,
        ),
        "extra_math_tokens": _write_i32_array(
            arrays_root,
            subdir,
            "extra_math_tokens.bin",
            [n_rows, max_extra_tiles_arr, _MATH_WARPS],
            extra_math_arr,
        ),
        "local_math_rope_pre": _write_i32_array(
            arrays_root,
            subdir,
            "local_math_rope_pre.bin",
            [n_rows, max_local_tiles_arr, _MATH_WARPS],
            local_rope_pre_arr,
        ),
        "extra_math_rope_pre": _write_i32_array(
            arrays_root,
            subdir,
            "extra_math_rope_pre.bin",
            [n_rows, max_extra_tiles_arr, _MATH_WARPS],
            extra_rope_pre_arr,
        ),
        "local_math_rope_tail": _write_i32_array(
            arrays_root,
            subdir,
            "local_math_rope_tail.bin",
            [n_rows, max_local_tiles_arr, _MATH_WARPS],
            local_rope_tail_arr,
        ),
        "extra_math_rope_tail": _write_i32_array(
            arrays_root,
            subdir,
            "extra_math_rope_tail.bin",
            [n_rows, max_extra_tiles_arr, _MATH_WARPS],
            extra_rope_tail_arr,
        ),
        "local_math_rope_last_slots": _write_i32_array(
            arrays_root,
            subdir,
            "local_math_rope_last_slots.bin",
            [n_rows, max_local_tiles_arr, _MATH_WARPS],
            local_rope_last_arr,
        ),
        "extra_math_rope_last_slots": _write_i32_array(
            arrays_root,
            subdir,
            "extra_math_rope_last_slots.bin",
            [n_rows, max_extra_tiles_arr, _MATH_WARPS],
            extra_rope_last_arr,
        ),
    }

    buffers = _place_buffers(
        capacity_rows=cap_rows,
        window_padded=window_padded,
        top_k_padded=top_k_padded,
        pool_main_pages=main_pages,
        pool_extra_pages=extra_pages,
        config=config,
    )

    local_io_stride = max_local_tiles_arr * _ACTIVE_IO_WARPS
    extra_io_stride = max_extra_tiles_arr * _ACTIVE_IO_WARPS
    local_math_stride = max_local_tiles_arr * _MATH_WARPS
    extra_math_stride = max_extra_tiles_arr * _MATH_WARPS
    local_idx_row_bytes = window_padded * 4
    extra_idx_row_bytes = top_k_padded * 4

    # When all rows finish Loop 1 at the same panel-ring phase (local_tiles[r] % panel_slots),
    # start Loop 2 at that phase so IO warps prefetch Loop 2 tile 0 continuously into the next
    # free panel slot without stalling on Loop 1's final tile. When rows have mixed Loop 1
    # parities, a single static SlotSpec.offset cannot match both phases, so Loop 2 resets to
    # offset=0 (still deadlock-free via per-slot generation tracking).
    local_parities = {t % config.panel_slots for t in local_tiles_arr}
    extra_slot_offset = next(iter(local_parities)) if len(local_parities) == 1 else 0

    role0_program = (
        _prologue_init_ops(config)
        + _prologue_math_q_ops(config)
        + [
            _math_tile_loop(
                config,
                is_warp0=True,
                tiles_arr="local_tiles",
                math_tok_arr="local_math_tokens",
                rope_pre_arr="local_math_rope_pre",
                rope_tail_arr="local_math_rope_tail",
                rope_last_slots_arr="local_math_rope_last_slots",
                math_stride=local_math_stride,
                slots_arr="local_slots",
                slots_stride=window_padded,
                idx_buf="local_idx",
                idx_row_bytes=local_idx_row_bytes,
                pool_buf="pool_main",
                slot_offset=0,
            ),
            _math_tile_loop(
                config,
                is_warp0=True,
                tiles_arr="extra_tiles",
                math_tok_arr="extra_math_tokens",
                rope_pre_arr="extra_math_rope_pre",
                rope_tail_arr="extra_math_rope_tail",
                rope_last_slots_arr="extra_math_rope_last_slots",
                math_stride=extra_math_stride,
                slots_arr="extra_slots",
                slots_stride=top_k_padded,
                idx_buf="extra_idx",
                idx_row_bytes=extra_idx_row_bytes,
                pool_buf="pool_extra",
                slot_offset=extra_slot_offset,
            ),
        ]
        + _epilogue_math_ops(config, is_warp0=True)
    )

    role1_program = (
        _prologue_init_ops(config)
        + _prologue_math_q_ops(config)
        + [
            _math_tile_loop(
                config,
                is_warp0=False,
                tiles_arr="local_tiles",
                math_tok_arr="local_math_tokens",
                rope_pre_arr="local_math_rope_pre",
                rope_tail_arr="local_math_rope_tail",
                rope_last_slots_arr="local_math_rope_last_slots",
                math_stride=local_math_stride,
                slots_arr="local_slots",
                slots_stride=window_padded,
                idx_buf="local_idx",
                idx_row_bytes=local_idx_row_bytes,
                pool_buf="pool_main",
                slot_offset=0,
            ),
            _math_tile_loop(
                config,
                is_warp0=False,
                tiles_arr="extra_tiles",
                math_tok_arr="extra_math_tokens",
                rope_pre_arr="extra_math_rope_pre",
                rope_tail_arr="extra_math_rope_tail",
                rope_last_slots_arr="extra_math_rope_last_slots",
                math_stride=extra_math_stride,
                slots_arr="extra_slots",
                slots_stride=top_k_padded,
                idx_buf="extra_idx",
                idx_row_bytes=extra_idx_row_bytes,
                pool_buf="pool_extra",
                slot_offset=extra_slot_offset,
            ),
        ]
        + _epilogue_math_ops(config, is_warp0=False)
    )

    role2_program = _prologue_init_ops(config) + [
        _active_io_tile_loop(
            config,
            tiles_arr="local_tiles",
            io_tok_arr="local_io_tokens",
            io_stride=local_io_stride,
            slots_arr="local_slots",
            slots_stride=window_padded,
            idx_buf="local_idx",
            idx_row_bytes=local_idx_row_bytes,
            pool_buf="pool_main",
            slot_offset=0,
        ),
        _active_io_tile_loop(
            config,
            tiles_arr="extra_tiles",
            io_tok_arr="extra_io_tokens",
            io_stride=extra_io_stride,
            slots_arr="extra_slots",
            slots_stride=top_k_padded,
            idx_buf="extra_idx",
            idx_row_bytes=extra_idx_row_bytes,
            pool_buf="pool_extra",
            slot_offset=extra_slot_offset,
        ),
    ]

    role3_program = _prologue_init_ops(config) + [
        _barrier_io_tile_loop(config, tiles_arr="local_tiles", slot_offset=0),
        _barrier_io_tile_loop(config, tiles_arr="extra_tiles", slot_offset=extra_slot_offset),
    ]

    plan_labels: dict[str, Any] = {
        "workload": "csa_consumer",
        "kernel": "sparse_mla_prefill_mg_dual_kernel",
        "num_rows": n_rows,
        "capacity_rows": cap_rows,
        "ctas": ctas,
        "window": win,
        "top_k": tk,
        "page_tokens": config.page_tokens,
        "pool_main_pages": main_pages,
        "pool_extra_pages": extra_pages,
        "total_local_tokens": int(sum(lens_arr)),
        "total_extra_tokens": int(sum(counts_arr)),
    }
    if labels is not None:
        if not isinstance(labels, Mapping):
            raise PlanError(f"Expected mapping for labels, got {type(labels).__name__}")
        plan_labels.update(labels)

    return {
        "schema": PLAN_SCHEMA_V4,
        "labels": plan_labels,
        "interval": {"graph_launch": config.graph_launch},
        "arrays": arrays_manifest,
        "buffers": buffers,
        "templates": {
            tmpl_id: {
                "threads": config.threads,
                "regs_per_thread": config.regs_per_thread,
                "static_smem": config.static_smem,
                "dynamic_smem": config.dynamic_smem,
                "panel_slots": config.panel_slots,
                "roles": [
                    {"warps": 1, "program": role0_program},
                    {"warps": _MATH_WARPS - 1, "program": role1_program},
                    {"warps": _ACTIVE_IO_WARPS, "program": role2_program},
                    {"warps": _BARRIER_IO_WARPS, "program": role3_program},
                ],
            }
        },
        "grids": [
            {
                "id": g_id,
                "stream": g_stream,
                "after": [],
                "template": tmpl_id,
                "ctas": ctas,
            }
        ],
    }


def _infer_pool_pages(
    table: array.array,
    slots: array.array,
    page_tokens: int,
) -> int:
    max_page = -1
    if len(table) > 0:
        t_max = max(table)
        if t_max > max_page:
            max_page = t_max
    if len(slots) > 0:
        s_max = max(slots)
        if s_max >= 0:
            s_page = s_max // page_tokens
            if s_page > max_page:
                max_page = s_page
    return max(1, max_page + 1)


def _require_bundle_pos_int(mapping: Mapping[str, Any], key: str, section: str) -> int:
    if key not in mapping:
        raise CaptureError(f"CSA bundle {section} missing required key {key!r}")
    val = mapping[key]
    if type(val) is not int or val < 1 or val > MAX_INT32:
        raise CaptureError(
            f"CSA bundle {section}.{key} must be a positive int32, got {val!r}"
        )
    return val


def validate_csa_bundle_geometry(
    bundle: Any,
    config: CSAConsumerConfig,
) -> tuple[int, int, int, int]:
    """Validate CSA bundle case/layout/out geometry against CSAConsumerConfig.

    Runs even when ``validate_bundle=False`` so missing keys or incompatible
    head/dimension shapes fail cleanly with ``CaptureError`` / ``PlanError``.
    Returns ``(total_rows, page_tokens, window, top_k)``.
    """
    if bundle.workload != "csa":
        raise CaptureError(
            f"CSA consumer compiler expects workload 'csa', got {bundle.workload!r}"
        )

    case = bundle.case
    layout = bundle.layout
    batch = _require_bundle_pos_int(case, "batch", "case")
    rows = _require_bundle_pos_int(case, "rows", "case")
    page_tokens = _require_bundle_pos_int(layout, "page_tokens", "layout")
    window = _require_bundle_pos_int(layout, "window", "layout")
    top_k = _require_bundle_pos_int(layout, "top_k", "layout")
    slot_bytes = _require_bundle_pos_int(layout, "slot_bytes", "layout")
    scale_bytes = _require_bundle_pos_int(layout, "scale_bytes", "layout")

    total_rows = batch * rows
    if total_rows > MAX_INT32 // config.replicate_h:
        raise PlanError(
            f"CSA bundle total_rows ({total_rows}) exceeds limit {MAX_INT32 // config.replicate_h}"
        )

    if page_tokens != config.page_tokens:
        raise PlanError(
            f"Bundle layout page_tokens ({page_tokens}) does not match config.page_tokens "
            f"({config.page_tokens})"
        )
    if slot_bytes != config.slot_bytes:
        raise PlanError(
            f"Bundle layout slot_bytes ({slot_bytes}) does not match config.slot_bytes "
            f"({config.slot_bytes})"
        )
    if scale_bytes != config.scale_bytes:
        raise PlanError(
            f"Bundle layout scale_bytes ({scale_bytes}) does not match config.scale_bytes "
            f"({config.scale_bytes})"
        )

    if "out" in bundle.arrays:
        out_shape = bundle.arrays["out"].shape
        if (
            len(out_shape) != 4
            or out_shape[2] != config.num_heads
            or out_shape[3] != config.head_dim
        ):
            raise PlanError(
                f"Bundle array 'out' shape {list(out_shape)} does not match CSA consumer "
                f"config heads/head_dim ([*, 1, {config.num_heads}, {config.head_dim}])"
            )

    return total_rows, page_tokens, window, top_k


def compile_csa_consumer_bundle(
    bundle_dir: str | Path,
    out_dir: str | Path,
    *,
    num_rows: int | None = None,
    capacity_rows: int | None = None,
    config: CSAConsumerConfig = CSAConsumerConfig(),
    validate_bundle: bool = True,
    pool_main_pages: int | None = None,
    pool_extra_pages: int | None = None,
    stream: int = 0,
    template_id: str = "csa_consumer",
    grid_id: str = "csa_attend",
    overwrite: bool = False,
) -> Path:
    """Compile a validated ``andante.sm120.capture.v1`` CSA bundle into a ``plan.v4`` directory."""
    if not isinstance(config, CSAConsumerConfig):
        raise PlanError(f"Expected CSAConsumerConfig, got {type(config).__name__}")
    _require_bool(overwrite, "overwrite")

    bundle = read_bundle(bundle_dir)
    if bundle.workload != "csa":
        raise CaptureError(
            f"compile_csa_consumer_bundle expects workload 'csa', got {bundle.workload!r}"
        )
    if validate_bundle:
        check_csa(bundle)

    total_rows, page_tokens, window, top_k = validate_csa_bundle_geometry(bundle, config)
    eff_rows = (
        total_rows
        if num_rows is None
        else _require_int(num_rows, "num_rows", minimum=1, maximum=total_rows)
    )

    out_path = Path(out_dir)
    plan_path = out_path / "plan.json"
    if not overwrite and plan_path.exists():
        raise FileExistsError(
            f"Plan file already exists: {plan_path} (pass overwrite=True to replace)"
        )

    table_main = bundle.array("table_main")
    table_extra = bundle.array("table_extra")
    local_all = bundle.array("local")
    extra_all = bundle.array("extra")
    lens_all = bundle.array("lens")
    counts_all = bundle.array("counts")

    local_slice = local_all if eff_rows == total_rows else local_all[: eff_rows * window]
    extra_slice = extra_all if eff_rows == total_rows else extra_all[: eff_rows * top_k]
    lens_slice = lens_all if eff_rows == total_rows else lens_all[:eff_rows]
    counts_slice = counts_all if eff_rows == total_rows else counts_all[:eff_rows]

    inferred_main = _infer_pool_pages(table_main, local_slice, page_tokens)
    inferred_extra = _infer_pool_pages(table_extra, extra_slice, page_tokens)
    eff_main_pages = inferred_main if pool_main_pages is None else pool_main_pages
    eff_extra_pages = inferred_extra if pool_extra_pages is None else pool_extra_pages

    out_path.mkdir(parents=True, exist_ok=True)
    plan = build_csa_consumer_plan(
        local_slots=local_slice,
        extra_slots=extra_slice,
        lens=lens_slice,
        counts=counts_slice,
        num_rows=eff_rows,
        window=window,
        top_k=top_k,
        pool_main_pages=eff_main_pages,
        pool_extra_pages=eff_extra_pages,
        out_arrays_dir=out_path,
        arrays_subdir="arrays",
        capacity_rows=capacity_rows,
        config=config,
        labels={
            "bundle_manifest_sha256": bundle.manifest_sha256,
            "bundle_endpoint": bundle.endpoint,
            "bundle_total_rows": total_rows,
        },
        stream=stream,
        template_id=template_id,
        grid_id=grid_id,
    )
    validate_plan(plan, arrays_dir=out_path)

    plan_text = json.dumps(plan, indent=2, allow_nan=False) + "\n"
    if overwrite:
        plan_path.write_text(plan_text, encoding="utf-8")
    else:
        with plan_path.open("x", encoding="utf-8") as handle:
            handle.write(plan_text)
    return plan_path


__all__ = [
    "CSAConsumerConfig",
    "build_csa_consumer_plan",
    "compile_csa_consumer_bundle",
    "validate_csa_bundle_geometry",
]

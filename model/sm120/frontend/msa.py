"""Independent MSA capture validation, union reconstruction and traffic accounting."""

from __future__ import annotations

import array
import math
from typing import Any

from ..ir.bundle import Bundle, CaptureError
from ._common import (
    check_array_contract,
    count_distinct_sectors,
    require_exact_keys,
    require_nonneg_int,
    require_pos_int,
)

_MSA_CASE_KEYS = frozenset({"queries", "history"})
_MSA_LAYOUT_KEYS = frozenset({
    "block_tokens",
    "top_k",
    "force_begin",
    "force_end",
    "q_heads",
    "kv_heads",
    "head_dim",
    "elem_bytes",
    "kv_layout",
})
_UNION_ARRAYS = ("union_blocks", "union_masks", "union_count")


def _resolve_tile_tokens(group: int) -> int:
    for m_block in (128, 64, 32):
        if m_block % group == 0 and m_block // group <= 32:
            return m_block // group
    raise CaptureError(
        f"Unsupported MSA GQA group size {group}: no m_block in (128, 64, 32) "
        f"is divisible by {group} with m_block // group <= 32"
    )


def _check_query_row_ids(
    ids: array.array,
    q2k: array.array,
    q: int,
    h: int,
    queries: int,
    kv_heads: int,
    top_k: int,
    exp_vis: int,
    exp_valid: int,
    fb: int,
    fe: int,
) -> list[int]:
    ids_base = (q * kv_heads + h) * top_k
    q2k_base = (h * queries + q) * top_k
    valid_ids: list[int] = []
    prev_id = -1

    for k in range(exp_valid):
        blk = ids[ids_base + k]
        if blk < 0 or blk >= exp_vis:
            raise CaptureError(
                f"Array 'ids' out of range at query {q} head {h} slot {k}: "
                f"expected in [0, {exp_vis}), got {blk}"
            )
        if k > 0 and blk <= prev_id:
            raise CaptureError(
                f"Array 'ids' is not strictly ascending at query {q} head {h} slot {k}: "
                f"previous {prev_id}, got {blk}"
            )
        prev_id = blk
        valid_ids.append(blk)

        q2k_val = q2k[q2k_base + k]
        if q2k_val != blk:
            raise CaptureError(
                f"Array 'q2k' mismatch at head {h} query {q} slot {k}: "
                f"expected {blk}, got {q2k_val}"
            )

    for k in range(exp_valid, top_k):
        pad_id = ids[ids_base + k]
        if pad_id != -1:
            raise CaptureError(
                f"Array 'ids' invalid padding at query {q} head {h} slot {k}: "
                f"expected -1, got {pad_id}"
            )
        q2k_pad = q2k[q2k_base + k]
        if q2k_pad != -1:
            raise CaptureError(
                f"Array 'q2k' mismatch at head {h} query {q} slot {k}: "
                f"expected -1, got {q2k_pad}"
            )

    # Since valid_ids is strictly ascending in [0, exp_vis), forced ranges must occupy
    # the exact prefix [0, fb) and exact suffix [exp_vis - fe, exp_vis).
    for expected_blk in range(fb):
        if expected_blk >= exp_valid or valid_ids[expected_blk] != expected_blk:
            raise CaptureError(
                f"Array 'ids' missing forced begin block {expected_blk} at query {q} head {h}"
            )
    end_start = exp_vis - fe
    for offset in range(fe):
        expected_blk = end_start + offset
        slot_idx = exp_valid - fe + offset
        if slot_idx < 0 or valid_ids[slot_idx] != expected_blk:
            raise CaptureError(
                f"Array 'ids' missing forced end block {expected_blk} at query {q} head {h}"
            )

    return valid_ids


def _check_query_scores(
    scores: array.array,
    q: int,
    h: int,
    queries: int,
    nblocks: int,
    valid_ids: list[int],
    fb: int,
    limit: int,
) -> None:
    if fb >= limit:
        return
    head_offset = h * nblocks * queries
    isnan = math.isnan
    non_forced_selected = [b for b in valid_ids if fb <= b < limit]
    if not non_forced_selected:
        for b in range(fb, limit):
            if isnan(scores[head_offset + b * queries + q]):
                raise CaptureError(
                    f"Array 'scores' contains NaN at head {h} block {b} query {q}"
                )
        return

    min_selected = scores[head_offset + non_forced_selected[0] * queries + q]
    min_sel_blk = non_forced_selected[0]
    if isnan(min_selected):
        raise CaptureError(
            f"Array 'scores' contains NaN at head {h} block {min_sel_blk} query {q}"
        )
    for b in non_forced_selected[1:]:
        s = scores[head_offset + b * queries + q]
        if isnan(s):
            raise CaptureError(
                f"Array 'scores' contains NaN at head {h} block {b} query {q}"
            )
        if s < min_selected:
            min_selected = s
            min_sel_blk = b

    selected_set = set(non_forced_selected)
    for b in range(fb, limit):
        s = scores[head_offset + b * queries + q]
        if isnan(s):
            raise CaptureError(
                f"Array 'scores' contains NaN at head {h} block {b} query {q}"
            )
        if b not in selected_set and s > min_selected:
            raise CaptureError(
                f"Array 'scores' selection mismatch at head {h} query {q}: "
                f"unselected block {b} score {s!r} exceeds lowest selected non-forced "
                f"block {min_sel_blk} score {min_selected!r}"
            )


def check_msa(bundle: Bundle) -> dict[str, Any]:
    """Validate MSA arrays against the contract and reconstruct union/traffic totals."""
    case = bundle.case
    layout = bundle.layout
    require_exact_keys(case, _MSA_CASE_KEYS, "case")
    require_exact_keys(layout, _MSA_LAYOUT_KEYS, "layout")

    queries = require_pos_int(case["queries"], "case.queries")
    history = require_pos_int(case["history"], "case.history")
    if queries > history:
        raise CaptureError(f"MSA case.queries={queries} cannot exceed case.history={history}")

    block_tokens = require_pos_int(layout["block_tokens"], "layout.block_tokens")
    top_k = require_pos_int(layout["top_k"], "layout.top_k")
    force_begin = require_nonneg_int(layout["force_begin"], "layout.force_begin")
    force_end = require_nonneg_int(layout["force_end"], "layout.force_end")
    q_heads = require_pos_int(layout["q_heads"], "layout.q_heads")
    kv_heads = require_pos_int(layout["kv_heads"], "layout.kv_heads")
    head_dim = require_pos_int(layout["head_dim"], "layout.head_dim")
    elem_bytes = require_pos_int(layout["elem_bytes"], "layout.elem_bytes")
    kv_layout = layout["kv_layout"]
    if kv_layout != "flat":
        raise CaptureError(f"Unsupported MSA layout.kv_layout={kv_layout!r}, expected 'flat'")
    if q_heads % kv_heads != 0:
        raise CaptureError(
            f"MSA layout.q_heads={q_heads} must be divisible by layout.kv_heads={kv_heads}"
        )
    if force_begin + force_end > top_k:
        raise CaptureError(
            f"MSA forced blocks (force_begin={force_begin} + force_end={force_end}) exceed layout.top_k={top_k}"
        )

    group = q_heads // kv_heads
    tile_tokens = _resolve_tile_tokens(group)
    tiles = (queries + tile_tokens - 1) // tile_tokens
    nblocks = (history + block_tokens - 1) // block_tokens
    q_offset = history - queries

    check_array_contract(bundle, "visible", dtype="int32", shape=(queries,), unit="count")
    check_array_contract(bundle, "ids", dtype="int32", shape=(queries, kv_heads, top_k), unit="kv_block")
    check_array_contract(bundle, "q2k", dtype="int32", shape=(kv_heads, queries, top_k), unit="kv_block")

    has_scores = "scores" in bundle.arrays
    if has_scores:
        check_array_contract(
            bundle, "scores", dtype="float32", shape=(kv_heads, nblocks, queries), unit="score"
        )
    if "out" in bundle.arrays:
        check_array_contract(
            bundle, "out", dtype="bfloat16", shape=(queries, q_heads, head_dim), unit="value"
        )

    union_present = [name for name in _UNION_ARRAYS if name in bundle.arrays]
    if union_present and len(union_present) != len(_UNION_ARRAYS):
        missing = sorted(set(_UNION_ARRAYS) - set(union_present))
        raise CaptureError(
            f"Incomplete MSA union arrays: present {union_present}, missing {missing}"
        )

    has_unions = len(union_present) == len(_UNION_ARRAYS)
    union_slots = 0
    if has_unions:
        ub_shape = bundle.arrays["union_blocks"].shape
        if len(ub_shape) != 2 or ub_shape[1] <= 0:
            raise CaptureError(
                f"Array 'union_blocks' has shape {list(ub_shape)}, expected [{tiles * kv_heads}, slots (> 0)]"
            )
        union_slots = ub_shape[1]
        check_array_contract(
            bundle,
            "union_blocks",
            dtype="int32",
            shape=(tiles * kv_heads, union_slots),
            unit="kv_block",
        )
        check_array_contract(
            bundle,
            "union_masks",
            dtype="int32",
            shape=(tiles * kv_heads, union_slots),
            unit="query_mask",
        )
        check_array_contract(
            bundle,
            "union_count",
            dtype="int32",
            shape=(tiles * kv_heads,),
            unit="count",
        )

    visible_arr = bundle.array("visible")
    ids_arr = bundle.array("ids")
    q2k_arr = bundle.array("q2k")
    scores_arr = bundle.array("scores") if has_scores else None
    union_blocks_arr = bundle.array("union_blocks") if has_unions else None
    union_masks_arr = bundle.array("union_masks") if has_unions else None
    union_count_arr = bundle.array("union_count") if has_unions else None

    # Validate visible counts, per-row IDs, q2k transpose, scores, and keep per-tile selections.
    per_row_valid: list[list[list[int]]] = [[[] for _ in range(kv_heads)] for _ in range(queries)]
    valid_row_blocks = 0

    for q in range(queries):
        exp_vis = (q_offset + q) // block_tokens + 1
        obs_vis = visible_arr[q]
        if obs_vis != exp_vis:
            raise CaptureError(
                f"Array 'visible' mismatch at query {q}: expected {exp_vis}, got {obs_vis}"
            )
        fb = min(force_begin, exp_vis)
        fe = min(force_end, exp_vis - fb)
        exp_valid = min(top_k, exp_vis)
        valid_row_blocks += exp_valid * kv_heads

        for h in range(kv_heads):
            valid_ids = _check_query_row_ids(
                ids_arr,
                q2k_arr,
                q,
                h,
                queries,
                kv_heads,
                top_k,
                exp_vis,
                exp_valid,
                fb,
                fe,
            )
            per_row_valid[q][h] = valid_ids
            if scores_arr is not None:
                _check_query_scores(
                    scores_arr,
                    q,
                    h,
                    queries,
                    nblocks,
                    valid_ids,
                    fb,
                    exp_vis - fe,
                )

    union_entries_per_tile: list[int] = [0] * tiles
    union_entries_per_tile_head: list[list[int]] = [[0] * kv_heads for _ in range(tiles)]
    union_entries_total = 0
    total_union_tokens = 0
    accessed_head_blocks: set[tuple[int, int]] = set()

    for t in range(tiles):
        q_start = t * tile_tokens
        q_end = min(queries, q_start + tile_tokens)
        for h in range(kv_heads):
            mask_map: dict[int, int] = {}
            for i, q in enumerate(range(q_start, q_end)):
                bit = 1 << i
                for blk in per_row_valid[q][h]:
                    mask_map[blk] = mask_map.get(blk, 0) | bit
            union_items = sorted(mask_map.items())
            u_count = len(union_items)

            if has_unions:
                assert union_count_arr is not None
                assert union_blocks_arr is not None
                assert union_masks_arr is not None
                w = t * kv_heads + h
                if u_count > union_slots:
                    raise CaptureError(
                        f"Array 'union_blocks' width {union_slots} is smaller than required union count {u_count} "
                        f"at tile {t} head {h} (row {w})"
                    )
                obs_ucount = union_count_arr[w]
                if obs_ucount != u_count:
                    raise CaptureError(
                        f"Array 'union_count' mismatch at tile {t} head {h} (row {w}): "
                        f"expected {u_count}, got {obs_ucount}"
                    )
                row_base = w * union_slots
                for s, (exp_blk, exp_mask) in enumerate(union_items):
                    obs_blk = union_blocks_arr[row_base + s]
                    if obs_blk != exp_blk:
                        raise CaptureError(
                            f"Array 'union_blocks' mismatch at tile {t} head {h} (row {w}, slot {s}): "
                            f"expected {exp_blk}, got {obs_blk}"
                        )
                    obs_mask = union_masks_arr[row_base + s] & 0xFFFFFFFF
                    if obs_mask != exp_mask:
                        raise CaptureError(
                            f"Array 'union_masks' mismatch at tile {t} head {h} (row {w}, slot {s}): "
                            f"expected 0x{exp_mask:08x}, got 0x{obs_mask:08x}"
                        )
                # Slots beyond union_count[w] may be left uninitialized by the native builder.

            union_entries_per_tile[t] += u_count
            union_entries_per_tile_head[t][h] = u_count
            union_entries_total += u_count

            for blk, _ in union_items:
                blen = min(block_tokens, history - blk * block_tokens)
                total_union_tokens += blen
                accessed_head_blocks.add((h, blk))

    token_bytes = head_dim * elem_bytes
    if token_bytes % 32 == 0:
        sectors_per_token = token_bytes // 32
        distinct_sectors = sum(
            min(block_tokens, history - blk * block_tokens) for _, blk in accessed_head_blocks
        ) * sectors_per_token
    else:
        intervals: list[tuple[int, int]] = []
        for h, blk in accessed_head_blocks:
            tok_start = blk * block_tokens
            blen = min(block_tokens, history - tok_start)
            for j in range(tok_start, tok_start + blen):
                addr = (j * kv_heads + h) * token_bytes
                intervals.append((addr // 32, (addr + token_bytes - 1) // 32))
        distinct_sectors = count_distinct_sectors(intervals)

    kv_bytes = total_union_tokens * token_bytes
    return {
        "queries": queries,
        "kv_heads": kv_heads,
        "tiles": tiles,
        "tile_tokens": tile_tokens,
        "valid_row_blocks": valid_row_blocks,
        "union_entries_total": union_entries_total,
        "union_entries_per_tile": union_entries_per_tile,
        "union_entries_per_tile_head": union_entries_per_tile_head,
        "k_bytes": kv_bytes,
        "v_bytes": kv_bytes,
        "sectors_32b": {
            "k": distinct_sectors,
            "v": distinct_sectors,
        },
    }

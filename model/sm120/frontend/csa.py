"""Independent CSA capture validation and address-stream reconstruction."""

from __future__ import annotations

import array
from typing import Any

from ..ir.bundle import Bundle, CaptureError
from ._common import (
    check_array_contract,
    count_distinct_sectors,
    require_exact_keys,
    require_nonneg_int,
    require_pos_int,
)

_CSA_CASE_KEYS = frozenset({"batch", "rows", "first"})
_CSA_LAYOUT_KEYS = frozenset({"page_tokens", "window", "top_k", "ratio", "slot_bytes", "scale_bytes"})


def _check_page_table(
    table: array.array,
    name: str,
    batch: int,
    num_pages: int,
) -> int:
    seen: dict[int, tuple[int, int]] = {}
    for req in range(batch):
        row_base = req * num_pages
        for lp in range(num_pages):
            page = table[row_base + lp]
            if page < -1:
                raise CaptureError(
                    f"Array {name!r} at request {req} logical_page {lp} has invalid page {page} (< -1)"
                )
            if page >= 0:
                prev = seen.get(page)
                if prev is not None:
                    raise CaptureError(
                        f"Duplicate resident physical page {page} in {name!r}: "
                        f"first seen at request {prev[0]} logical_page {prev[1]}, "
                        f"repeated at request {req} logical_page {lp}"
                    )
                seen[page] = (req, lp)
    return len(seen)


def _pool_sectors(
    slots: set[int],
    page_tokens: int,
    slot_bytes: int,
    scale_bytes: int,
) -> tuple[int, int]:
    page_bytes = page_tokens * (slot_bytes + scale_bytes)
    footer_base = page_tokens * slot_bytes
    payload_intervals: list[tuple[int, int]] = []
    footer_intervals: list[tuple[int, int]] = []
    for slot in slots:
        page, offset = divmod(slot, page_tokens)
        p_addr = page * page_bytes + offset * slot_bytes
        f_addr = page * page_bytes + footer_base + offset * scale_bytes
        payload_intervals.append((p_addr // 32, (p_addr + slot_bytes - 1) // 32))
        footer_intervals.append((f_addr // 32, (f_addr + scale_bytes - 1) // 32))
    return count_distinct_sectors(payload_intervals), count_distinct_sectors(footer_intervals)


def check_csa(bundle: Bundle) -> dict[str, Any]:
    """Validate CSA arrays against the contract and reconstruct traffic totals."""
    case = bundle.case
    layout = bundle.layout
    require_exact_keys(case, _CSA_CASE_KEYS, "case")
    require_exact_keys(layout, _CSA_LAYOUT_KEYS, "layout")

    batch = require_pos_int(case["batch"], "case.batch")
    rows = require_pos_int(case["rows"], "case.rows")
    first = require_nonneg_int(case["first"], "case.first")

    page_tokens = require_pos_int(layout["page_tokens"], "layout.page_tokens")
    window = require_pos_int(layout["window"], "layout.window")
    top_k = require_pos_int(layout["top_k"], "layout.top_k")
    ratio = require_pos_int(layout["ratio"], "layout.ratio")
    slot_bytes = require_pos_int(layout["slot_bytes"], "layout.slot_bytes")
    scale_bytes = require_pos_int(layout["scale_bytes"], "layout.scale_bytes")

    if rows % ratio != 0:
        raise CaptureError(f"CSA case.rows={rows} must be divisible by layout.ratio={ratio}")
    if first % ratio != 0:
        raise CaptureError(f"CSA case.first={first} must be divisible by layout.ratio={ratio}")

    length = first + rows
    nkeys = length // ratio
    total_rows = batch * rows
    main_pages = (length + page_tokens - 1) // page_tokens
    extra_pages = (nkeys + page_tokens - 1) // page_tokens

    check_array_contract(bundle, "table_main", dtype="int32", shape=(batch, main_pages), unit="physical_page")
    check_array_contract(bundle, "table_extra", dtype="int32", shape=(batch, extra_pages), unit="physical_page")
    check_array_contract(bundle, "ids", dtype="int32", shape=(total_rows, top_k), unit="compressed_entry")
    check_array_contract(bundle, "counts", dtype="int32", shape=(total_rows,), unit="count")
    check_array_contract(bundle, "local", dtype="int32", shape=(total_rows, window), unit="physical_slot")
    check_array_contract(bundle, "extra", dtype="int32", shape=(total_rows, top_k), unit="physical_slot")
    check_array_contract(bundle, "lens", dtype="int32", shape=(total_rows,), unit="count")

    if "scores" in bundle.arrays:
        check_array_contract(bundle, "scores", dtype="float32", shape=(total_rows, top_k), unit="score")
    if "out" in bundle.arrays:
        out_arr = bundle.arrays["out"]
        if len(out_arr.shape) != 4 or out_arr.shape[2] <= 0:
            raise CaptureError(
                f"Array 'out' has shape {list(out_arr.shape)}, expected [{total_rows}, 1, heads (> 0), 512]"
            )
        check_array_contract(
            bundle,
            "out",
            dtype="bfloat16",
            shape=(total_rows, 1, out_arr.shape[2], 512),
            unit="value",
        )

    table_main = bundle.array("table_main")
    table_extra = bundle.array("table_extra")
    ids = bundle.array("ids")
    counts = bundle.array("counts")
    local = bundle.array("local")
    extra = bundle.array("extra")
    lens = bundle.array("lens")

    main_resident = _check_page_table(table_main, "table_main", batch, main_pages)
    extra_resident = _check_page_table(table_extra, "table_extra", batch, extra_pages)

    accessed_main_slots: set[int] = set()
    accessed_extra_slots: set[int] = set()
    accessed_main_pages: set[int] = set()
    accessed_extra_pages: set[int] = set()
    total_compressed_ids = 0
    total_local_tokens = 0

    for r in range(total_rows):
        req, local_row = divmod(r, rows)
        end = first + local_row + 1
        visible = min(nkeys, end // ratio)
        exp_count = min(top_k, visible)

        obs_count = counts[r]
        if obs_count != exp_count:
            raise CaptureError(
                f"Array 'counts' mismatch at row {r} (request {req}, local_row {local_row}): "
                f"expected {exp_count}, got {obs_count}"
            )

        id_base = r * top_k
        epage_base = req * extra_pages
        prev_id = -1
        for k in range(exp_count):
            id_k = ids[id_base + k]
            if id_k < 0 or id_k >= visible:
                raise CaptureError(
                    f"Array 'ids' out of range at row {r} (request {req}, local_row {local_row}, slot {k}): "
                    f"expected in [0, {visible}), got {id_k}"
                )
            if k > 0 and id_k <= prev_id:
                raise CaptureError(
                    f"Array 'ids' is not strictly ascending at row {r} (request {req}, local_row {local_row}, slot {k}): "
                    f"previous {prev_id}, got {id_k}"
                )
            prev_id = id_k

        for k in range(exp_count, top_k):
            pad_id = ids[id_base + k]
            if pad_id != -1:
                raise CaptureError(
                    f"Array 'ids' invalid padding at row {r} (request {req}, local_row {local_row}, slot {k}): "
                    f"expected -1, got {pad_id}"
                )

        for k in range(exp_count):
            id_k = ids[id_base + k]
            epage_idx, eoffset = divmod(id_k, page_tokens)
            epage = table_extra[epage_base + epage_idx]
            if epage < 0:
                raise CaptureError(
                    f"Array 'table_extra' non-resident page {epage} at request {req} logical_page {epage_idx} "
                    f"referenced by row {r} (local_row {local_row}, slot {k}, id {id_k})"
                )
            exp_slot = epage * page_tokens + eoffset
            obs_slot = extra[id_base + k]
            if obs_slot != exp_slot:
                raise CaptureError(
                    f"Array 'extra' slot mismatch at row {r} (request {req}, local_row {local_row}, slot {k}): "
                    f"expected {exp_slot}, got {obs_slot}"
                )
            accessed_extra_slots.add(obs_slot)
            accessed_extra_pages.add(epage)

        for k in range(exp_count, top_k):
            pad_slot = extra[id_base + k]
            if pad_slot != -1:
                raise CaptureError(
                    f"Array 'extra' invalid padding at row {r} (request {req}, local_row {local_row}, slot {k}): "
                    f"expected -1, got {pad_slot}"
                )

        exp_len = min(end, window)
        obs_len = lens[r]
        if obs_len != exp_len:
            raise CaptureError(
                f"Array 'lens' mismatch at row {r} (request {req}, local_row {local_row}): "
                f"expected {exp_len}, got {obs_len}"
            )

        local_base = r * window
        mpage_base = req * main_pages
        win_start = end - exp_len
        for w in range(exp_len):
            tok = win_start + w
            mpage_idx, moffset = divmod(tok, page_tokens)
            mpage = table_main[mpage_base + mpage_idx]
            if mpage < 0:
                raise CaptureError(
                    f"Array 'table_main' non-resident page {mpage} at request {req} logical_page {mpage_idx} "
                    f"referenced by row {r} (local_row {local_row}, slot {w}, token {tok})"
                )
            exp_slot = mpage * page_tokens + moffset
            obs_slot = local[local_base + w]
            if obs_slot != exp_slot:
                raise CaptureError(
                    f"Array 'local' slot mismatch at row {r} (request {req}, local_row {local_row}, slot {w}): "
                    f"expected {exp_slot}, got {obs_slot}"
                )
            accessed_main_slots.add(obs_slot)
            accessed_main_pages.add(mpage)

        for w in range(exp_len, window):
            pad_local = local[local_base + w]
            if pad_local != -1:
                raise CaptureError(
                    f"Array 'local' invalid padding at row {r} (request {req}, local_row {local_row}, slot {w}): "
                    f"expected -1, got {pad_local}"
                )

        total_compressed_ids += exp_count
        total_local_tokens += exp_len

    main_payload_sec, main_footer_sec = _pool_sectors(
        accessed_main_slots, page_tokens, slot_bytes, scale_bytes
    )
    extra_payload_sec, extra_footer_sec = _pool_sectors(
        accessed_extra_slots, page_tokens, slot_bytes, scale_bytes
    )

    return {
        "rows": total_rows,
        "valid_compressed_ids": total_compressed_ids,
        "local_tokens": total_local_tokens,
        "distinct_pages": {
            "main": len(accessed_main_pages),
            "extra": len(accessed_extra_pages),
        },
        "resident_pages": {
            "main": main_resident,
            "extra": extra_resident,
        },
        "payload_bytes": {
            "main": total_local_tokens * slot_bytes,
            "extra": total_compressed_ids * slot_bytes,
            "total": (total_local_tokens + total_compressed_ids) * slot_bytes,
        },
        "footer_bytes": {
            "main": total_local_tokens * scale_bytes,
            "extra": total_compressed_ids * scale_bytes,
            "total": (total_local_tokens + total_compressed_ids) * scale_bytes,
        },
        "sectors_32b": {
            "main_payload": main_payload_sec,
            "main_footer": main_footer_sec,
            "extra_payload": extra_payload_sec,
            "extra_footer": extra_footer_sec,
        },
    }

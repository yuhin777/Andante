"""Independent pure-Python capture bundle fixture builders for tests."""

from __future__ import annotations

import array
import math
import random
import struct
from typing import Any

from ..ir.bundle import load_endpoints, write_bundle

_DEFAULT_BACKEND = {"name": "flashinfer-sm120", "revision": "pin-4f3c43cf"}
_DEFAULT_SOURCE = {
    "revision": "dev-head",
    "driver": "experiments/level1-rtx5090/shared-baseline/batch.py",
    "command": "python3 driver.py --untimed",
}
_DEFAULT_DEVICE = {"name": "NVIDIA GeForce RTX 5090", "sms": 170, "uuid": "GPU-fixture"}


def _pack_i32(values: list[int]) -> bytes:
    if not values:
        return b""
    return struct.pack(f"<{len(values)}i", *values)


def _pack_u32_as_i32_bytes(values: list[int]) -> bytes:
    if not values:
        return b""
    return struct.pack(f"<{len(values)}I", *(v & 0xFFFFFFFF for v in values))


def _pack_f32(values: list[float]) -> bytes:
    if not values:
        return b""
    return struct.pack(f"<{len(values)}f", *values)


def _stage_and_producers(
    workload: str,
    endpoint: str,
    present_arrays: set[str],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    ep_doc = load_endpoints()
    wl = ep_doc["workloads"][workload]
    ep = wl["endpoints"][endpoint]
    all_stages = wl["stages"]
    first = ep["first"]
    start_idx = next(idx for idx, s in enumerate(all_stages) if s["name"] == first)
    active_stages = all_stages[start_idx:]

    producers: dict[str, str] = {name: "input" for name in present_arrays}
    stages: list[dict[str, Any]] = []
    for st in active_stages:
        outputs = [name for name in st["writes"] if name in present_arrays]
        for name in outputs:
            producers[name] = st["name"]
        stages.append({"name": st["name"], "outputs": outputs})
    return stages, producers


def build_csa_spec(
    *,
    batch: int,
    rows: int,
    first: int,
    page_tokens: int,
    window: int,
    top_k: int,
    ratio: int,
    slot_bytes: int,
    scale_bytes: int,
    endpoint: str = "index_to_output",
    seed: int = 101,
    include_scores: bool = True,
    include_out: bool = True,
    heads: int = 4,
    backend: dict[str, Any] | None = None,
    source: dict[str, Any] | None = None,
    device: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate an independent valid CSA bundle specification."""
    rng = random.Random(seed)
    length = first + rows
    nkeys = length // ratio
    total_rows = batch * rows
    main_pages = math.ceil(length / page_tokens)
    extra_pages = math.ceil(nkeys / page_tokens)

    # First token potentially accessed in local window across new rows.
    earliest_tok = max(0, first + 1 - window)
    leading_unmapped = earliest_tok // page_tokens
    resident_main_per_req = main_pages - leading_unmapped
    main_pool_pages = list(range(batch * resident_main_per_req))
    rng.shuffle(main_pool_pages)

    table_main: list[list[int]] = []
    for req in range(batch):
        lo = req * resident_main_per_req
        hi = lo + resident_main_per_req
        table_main.append([-1] * leading_unmapped + main_pool_pages[lo:hi])

    extra_pool_pages = list(range(batch * extra_pages))
    rng.shuffle(extra_pool_pages)
    table_extra: list[list[int]] = []
    for req in range(batch):
        lo = req * extra_pages
        table_extra.append(extra_pool_pages[lo : lo + extra_pages])

    # Explicit score table [total_rows][nkeys] -> independent top-k selection.
    ids_flat: list[int] = []
    scores_flat: list[float] = []
    counts_flat: list[int] = []
    local_flat: list[int] = []
    extra_flat: list[int] = []
    lens_flat: list[int] = []

    for r in range(total_rows):
        req = r // rows
        local_row = r % rows
        end = first + local_row + 1
        vis = min(nkeys, end // ratio)
        cnt = min(top_k, vis)
        counts_flat.append(cnt)

        row_scores = [round(rng.uniform(-5.0, 5.0), 4) for _ in range(nkeys)]
        ranked = sorted(range(vis), key=lambda k: (row_scores[k], k), reverse=True)
        chosen = sorted(ranked[:cnt])

        for k in range(top_k):
            if k < cnt:
                cid = chosen[k]
                ids_flat.append(cid)
                scores_flat.append(row_scores[cid])
                ep = table_extra[req][cid // page_tokens]
                extra_flat.append(ep * page_tokens + (cid % page_tokens))
            else:
                ids_flat.append(-1)
                scores_flat.append(0.0)
                extra_flat.append(-1)

        wlen = min(end, window)
        lens_flat.append(wlen)
        wstart = end - wlen
        for w in range(window):
            if w < wlen:
                tok = wstart + w
                mp = table_main[req][tok // page_tokens]
                local_flat.append(mp * page_tokens + (tok % page_tokens))
            else:
                local_flat.append(-1)

    present = {"table_main", "table_extra", "ids", "counts", "local", "extra", "lens"}
    if include_scores:
        present.add("scores")
    if include_out:
        present.add("out")
    stages, producers = _stage_and_producers("csa", endpoint, present)

    arrays: dict[str, dict[str, Any]] = {
        "table_main": {
            "data": _pack_i32([p for row in table_main for p in row]),
            "dtype": "int32",
            "shape": [batch, main_pages],
            "unit": "physical_page",
            "producer": producers["table_main"],
        },
        "table_extra": {
            "data": _pack_i32([p for row in table_extra for p in row]),
            "dtype": "int32",
            "shape": [batch, extra_pages],
            "unit": "physical_page",
            "producer": producers["table_extra"],
        },
        "ids": {
            "data": _pack_i32(ids_flat),
            "dtype": "int32",
            "shape": [total_rows, top_k],
            "unit": "compressed_entry",
            "producer": producers["ids"],
        },
        "counts": {
            "data": _pack_i32(counts_flat),
            "dtype": "int32",
            "shape": [total_rows],
            "unit": "count",
            "producer": producers["counts"],
        },
        "local": {
            "data": _pack_i32(local_flat),
            "dtype": "int32",
            "shape": [total_rows, window],
            "unit": "physical_slot",
            "producer": producers["local"],
        },
        "extra": {
            "data": _pack_i32(extra_flat),
            "dtype": "int32",
            "shape": [total_rows, top_k],
            "unit": "physical_slot",
            "producer": producers["extra"],
        },
        "lens": {
            "data": _pack_i32(lens_flat),
            "dtype": "int32",
            "shape": [total_rows],
            "unit": "count",
            "producer": producers["lens"],
        },
    }
    if include_scores:
        arrays["scores"] = {
            "data": _pack_f32(scores_flat),
            "dtype": "float32",
            "shape": [total_rows, top_k],
            "unit": "score",
            "producer": producers["scores"],
        }
    if include_out:
        out_words = bytes((i & 0xFF for i in range(total_rows * 1 * heads * 512 * 2)))
        arrays["out"] = {
            "data": out_words,
            "dtype": "bfloat16",
            "shape": [total_rows, 1, heads, 512],
            "unit": "value",
            "producer": producers["out"],
        }

    return {
        "workload": "csa",
        "endpoint": endpoint,
        "backend": backend if backend is not None else dict(_DEFAULT_BACKEND),
        "source": source if source is not None else dict(_DEFAULT_SOURCE),
        "device": device if device is not None else dict(_DEFAULT_DEVICE),
        "case": {"batch": batch, "rows": rows, "first": first},
        "layout": {
            "page_tokens": page_tokens,
            "window": window,
            "top_k": top_k,
            "ratio": ratio,
            "slot_bytes": slot_bytes,
            "scale_bytes": scale_bytes,
        },
        "stages": stages,
        "arrays": arrays,
    }


def _fixture_tile_tokens(q_heads: int, kv_heads: int) -> int:
    group = q_heads // kv_heads
    for m_block in (128, 64, 32):
        if m_block % group == 0 and m_block // group <= 32:
            return m_block // group
    raise ValueError(f"Unsupported group={group}")


def build_msa_spec_from_scores(
    *,
    queries: int,
    history: int,
    block_tokens: int = 128,
    top_k: int = 16,
    force_begin: int = 0,
    force_end: int = 1,
    q_heads: int = 64,
    kv_heads: int = 4,
    head_dim: int = 128,
    elem_bytes: int = 2,
    score_matrix: list[list[list[float]]],
    endpoint: str = "index_to_output",
    include_scores: bool = True,
    include_unions: bool = True,
    include_out: bool = False,
    union_slots: int | None = None,
    backend: dict[str, Any] | None = None,
    source: dict[str, Any] | None = None,
    device: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an MSA bundle spec directly from an explicit [kv_heads][nblocks][queries] score table."""
    nblocks = math.ceil(history / block_tokens)
    q_offset = history - queries
    tile_tokens = _fixture_tile_tokens(q_heads, kv_heads)
    tiles = math.ceil(queries / tile_tokens)
    slots = union_slots if union_slots is not None else tile_tokens * top_k

    visible_flat: list[int] = []
    ids_grid: list[list[list[int]]] = [
        [[-1] * top_k for _ in range(kv_heads)] for _ in range(queries)
    ]

    for q in range(queries):
        vis = (q_offset + q) // block_tokens + 1
        visible_flat.append(vis)
        fb = min(force_begin, vis)
        fe = min(force_end, vis - fb)
        valid_total = min(top_k, vis)
        rem_slots = valid_total - fb - fe

        for h in range(kv_heads):
            forced = list(range(fb)) + list(range(vis - fe, vis))
            candidates = list(range(fb, vis - fe))
            ranked = sorted(
                candidates,
                key=lambda b: (score_matrix[h][b][q], b),
                reverse=True,
            )
            chosen = sorted(forced + ranked[:rem_slots])
            for k, blk in enumerate(chosen):
                ids_grid[q][h][k] = blk

    ids_flat = [ids_grid[q][h][k] for q in range(queries) for h in range(kv_heads) for k in range(top_k)]
    q2k_flat = [ids_grid[q][h][k] for h in range(kv_heads) for q in range(queries) for k in range(top_k)]

    union_blocks_flat: list[int] = []
    union_masks_flat: list[int] = []
    union_count_flat: list[int] = []

    for t in range(tiles):
        q_start = t * tile_tokens
        q_end = min(queries, q_start + tile_tokens)
        for h in range(kv_heads):
            blk_to_mask: dict[int, int] = {}
            for i, q in enumerate(range(q_start, q_end)):
                for blk in ids_grid[q][h]:
                    if blk >= 0:
                        blk_to_mask[blk] = blk_to_mask.get(blk, 0) | (1 << i)
            ordered = sorted(blk_to_mask.items())
            union_count_flat.append(len(ordered))
            for s in range(slots):
                if s < len(ordered):
                    union_blocks_flat.append(ordered[s][0])
                    union_masks_flat.append(ordered[s][1])
                else:
                    union_blocks_flat.append(-1)
                    union_masks_flat.append(0)

    present = {"visible", "ids", "q2k"}
    if include_scores:
        present.add("scores")
    if include_unions:
        present.update({"union_blocks", "union_masks", "union_count"})
    if include_out:
        present.add("out")
    stages, producers = _stage_and_producers("msa", endpoint, present)

    arrays: dict[str, dict[str, Any]] = {
        "visible": {
            "data": _pack_i32(visible_flat),
            "dtype": "int32",
            "shape": [queries],
            "unit": "count",
            "producer": producers["visible"],
        },
        "ids": {
            "data": _pack_i32(ids_flat),
            "dtype": "int32",
            "shape": [queries, kv_heads, top_k],
            "unit": "kv_block",
            "producer": producers["ids"],
        },
        "q2k": {
            "data": _pack_i32(q2k_flat),
            "dtype": "int32",
            "shape": [kv_heads, queries, top_k],
            "unit": "kv_block",
            "producer": producers["q2k"],
        },
    }
    if include_scores:
        scores_flat = [
            score_matrix[h][b][q]
            for h in range(kv_heads)
            for b in range(nblocks)
            for q in range(queries)
        ]
        arrays["scores"] = {
            "data": _pack_f32(scores_flat),
            "dtype": "float32",
            "shape": [kv_heads, nblocks, queries],
            "unit": "score",
            "producer": producers["scores"],
        }
    if include_unions:
        arrays["union_blocks"] = {
            "data": _pack_i32(union_blocks_flat),
            "dtype": "int32",
            "shape": [tiles * kv_heads, slots],
            "unit": "kv_block",
            "producer": producers["union_blocks"],
        }
        arrays["union_masks"] = {
            "data": _pack_u32_as_i32_bytes(union_masks_flat),
            "dtype": "int32",
            "shape": [tiles * kv_heads, slots],
            "unit": "query_mask",
            "producer": producers["union_masks"],
        }
        arrays["union_count"] = {
            "data": _pack_i32(union_count_flat),
            "dtype": "int32",
            "shape": [tiles * kv_heads],
            "unit": "count",
            "producer": producers["union_count"],
        }
    if include_out:
        out_words = bytes((i & 0xFF for i in range(queries * q_heads * head_dim * 2)))
        arrays["out"] = {
            "data": out_words,
            "dtype": "bfloat16",
            "shape": [queries, q_heads, head_dim],
            "unit": "value",
            "producer": producers["out"],
        }

    msa_source = source if source is not None else {
        "revision": "dev-head",
        "driver": "experiments/level1-rtx5090/control-minimax-msa/measure.py",
        "command": "python3 measure.py --untimed",
    }
    return {
        "workload": "msa",
        "endpoint": endpoint,
        "backend": backend if backend is not None else dict(_DEFAULT_BACKEND),
        "source": msa_source,
        "device": device if device is not None else dict(_DEFAULT_DEVICE),
        "case": {"queries": queries, "history": history},
        "layout": {
            "block_tokens": block_tokens,
            "top_k": top_k,
            "force_begin": force_begin,
            "force_end": force_end,
            "q_heads": q_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "elem_bytes": elem_bytes,
            "kv_layout": "flat",
        },
        "stages": stages,
        "arrays": arrays,
    }


def build_msa_17block_spec(
    *,
    endpoint: str = "index_to_output",
    include_unions: bool = True,
    include_scores: bool = True,
    include_out: bool = True,
) -> dict[str, Any]:
    """17 visible blocks: tile 0 union = 16 ([1..16]), tile 1 union = 17 ([0..16])."""
    queries = 16
    history = 17 * 128
    kv_heads = 4
    nblocks = 17
    scores = [[[0.0] * queries for _ in range(nblocks)] for _ in range(kv_heads)]
    for h in range(kv_heads):
        for q in range(8):
            scores[h][0][q] = -1.0
            for b in range(1, 16):
                scores[h][b][q] = float(b)
            scores[h][16][q] = 100.0
        for i in range(8):
            q = 8 + i
            for b in range(16):
                scores[h][b][q] = -1.0 if b == i else float(b + 1)
            scores[h][16][q] = 100.0
    return build_msa_spec_from_scores(
        queries=queries,
        history=history,
        score_matrix=scores,
        endpoint=endpoint,
        include_scores=include_scores,
        include_unions=include_unions,
        include_out=include_out,
    )


def build_msa_identical_disjoint_pair(*, include_unions: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """History 32 blocks: identical tile union 16 vs disjoint tile union 31."""
    queries = 16
    history = 32 * 128
    kv_heads = 4
    nblocks = 32

    identical_scores = [[[-1.0] * queries for _ in range(nblocks)] for _ in range(kv_heads)]
    disjoint_scores = [[[-1.0] * queries for _ in range(nblocks)] for _ in range(kv_heads)]
    for h in range(kv_heads):
        for q in range(queries):
            for b in range(15):
                identical_scores[h][b][q] = float(10 + b)
            identical_scores[h][31][q] = 100.0

            if q % 2 == 0:
                for b in range(0, 15):
                    disjoint_scores[h][b][q] = float(10 + b)
            else:
                for b in range(15, 30):
                    disjoint_scores[h][b][q] = float(10 + b)
            disjoint_scores[h][31][q] = 100.0

    identical = build_msa_spec_from_scores(
        queries=queries,
        history=history,
        score_matrix=identical_scores,
        include_unions=include_unions,
    )
    disjoint = build_msa_spec_from_scores(
        queries=queries,
        history=history,
        score_matrix=disjoint_scores,
        include_unions=include_unions,
    )
    return identical, disjoint


def build_msa_short_spec(*, queries: int = 16, history: int = 10 * 128 + 37, force_begin: int = 1) -> dict[str, Any]:
    """Short history (< 16 blocks visible) exercising -1 padding and partial final block."""
    kv_heads = 4
    nblocks = math.ceil(history / 128)
    rng = random.Random(303)
    scores = [
        [[round(rng.uniform(-3.0, 3.0), 3) for _ in range(queries)] for _ in range(nblocks)]
        for _ in range(kv_heads)
    ]
    return build_msa_spec_from_scores(
        queries=queries,
        history=history,
        force_begin=force_begin,
        force_end=1,
        score_matrix=scores,
    )


def build_msa_prod_spec() -> dict[str, Any]:
    """Production-scale MSA fixture: 1024 queries x 4 KV heads x 16 blocks x 128 tokens."""
    queries = 1024
    history = 16 * 128
    kv_heads = 4
    nblocks = 16
    # Deterministic arithmetic pattern without allocating random floats 65k times.
    scores = [
        [[float((b * 17 + q * 3 + h) % 23) for q in range(queries)] for b in range(nblocks)]
        for h in range(kv_heads)
    ]
    return build_msa_spec_from_scores(
        queries=queries,
        history=history,
        score_matrix=scores,
        include_scores=True,
        include_unions=True,
        include_out=False,
    )


def mutate_i32_array(spec: dict[str, Any], name: str, flat_index: int, new_value: int) -> None:
    """Replace one int32 entry in a mutable fixture spec."""
    arr = array.array("i")
    arr.frombytes(spec["arrays"][name]["data"])
    arr[flat_index] = new_value
    spec["arrays"][name]["data"] = _pack_i32(list(arr))


def scale_valid_i32_array(spec: dict[str, Any], name: str, factor: int) -> None:
    """Scale every non-negative entry in an int32 array (leaving -1 padding intact)."""
    arr = array.array("i")
    arr.frombytes(spec["arrays"][name]["data"])
    spec["arrays"][name]["data"] = _pack_i32([v * factor if v >= 0 else v for v in arr])


def write_spec(path: Any, spec: dict[str, Any]) -> dict[str, Any]:
    """Materialize a fixture specification on disk via write_bundle."""
    return write_bundle(path, **spec)

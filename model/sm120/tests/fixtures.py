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

"""Reusable Stage 1 schedule builders emitting validated andante.sm120.plan.v3 dicts."""

from __future__ import annotations

from typing import Any

from ..ir.plan import (
    BUFFER_ALIGN,
    MAX_ADDR,
    MAX_INT32,
    PLAN_SCHEMA,
    VALID_ACCESS_BYTES,
    PlanError,
)


def _require_pos_int(value: Any, name: str, *, maximum: int = MAX_INT32) -> int:
    if type(value) is not int or value < 1 or value > maximum:
        raise PlanError(f"Expected integer in [1, {maximum}] for {name}, got {value!r}")
    return value


def _require_nonneg_int(value: Any, name: str, *, maximum: int = MAX_INT32) -> int:
    if type(value) is not int or value < 0 or value > maximum:
        raise PlanError(f"Expected integer in [0, {maximum}] for {name}, got {value!r}")
    return value


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise PlanError(f"Expected non-empty string for {name}, got {value!r}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise PlanError(f"Expected boolean for {name}, got {value!r}")
    return value


def copy_plan(
    *,
    total_bytes: int,
    ctas: int,
    threads: int,
    vector_bytes: int,
    src_base: int,
    dst_base: int,
    load_unit: str,
    store_unit: str,
    iterations: int | None = None,
    graph_launch: bool = False,
    regs_per_thread: int = 32,
    static_smem: int = 0,
    dynamic_smem: int = 0,
    stream: int = 0,
    template_id: str = "copy",
    grid_id: str = "copy_grid",
) -> dict[str, Any]:
    """Build a grid-stride global memory copy plan (andante.sm120.plan.v3).

    Each thread loads `vector_bytes` from `src` and stores `vector_bytes` to `dst`
    (waiting on the load token) per loop iteration. Requires full 32-lane warps and
    exact divisibility of `total_bytes` so all accesses are full-sector and coalesced.
    """
    n_bytes = _require_pos_int(total_bytes, "total_bytes", maximum=MAX_ADDR)
    n_ctas = _require_pos_int(ctas, "ctas")
    n_threads = _require_pos_int(threads, "threads")
    if n_threads % 32 != 0:
        raise PlanError(
            f"threads ({n_threads}) must be a multiple of 32 for full-sector coalesced copy"
        )
    if type(vector_bytes) is not int or vector_bytes not in VALID_ACCESS_BYTES:
        raise PlanError(
            f"vector_bytes ({vector_bytes!r}) must be one of {sorted(VALID_ACCESS_BYTES)}"
        )

    s_base = _require_nonneg_int(src_base, "src_base", maximum=MAX_ADDR)
    d_base = _require_nonneg_int(dst_base, "dst_base", maximum=MAX_ADDR)
    if s_base % BUFFER_ALIGN != 0:
        raise PlanError(f"src_base ({s_base}) must be aligned to {BUFFER_ALIGN} bytes")
    if d_base % BUFFER_ALIGN != 0:
        raise PlanError(f"dst_base ({d_base}) must be aligned to {BUFFER_ALIGN} bytes")
    if s_base + n_bytes > MAX_ADDR:
        raise PlanError(f"src buffer end ({s_base + n_bytes}) exceeds 2^47 ({MAX_ADDR})")
    if d_base + n_bytes > MAX_ADDR:
        raise PlanError(f"dst buffer end ({d_base + n_bytes}) exceeds 2^47 ({MAX_ADDR})")
    if not (s_base + n_bytes <= d_base or d_base + n_bytes <= s_base):
        raise PlanError(
            f"src [{s_base}, {s_base + n_bytes}) and dst [{d_base}, {d_base + n_bytes}) overlap"
        )

    ld_unit = _require_nonempty_str(load_unit, "load_unit")
    st_unit = _require_nonempty_str(store_unit, "store_unit")
    tmpl_id = _require_nonempty_str(template_id, "template_id")
    g_id = _require_nonempty_str(grid_id, "grid_id")
    regs = _require_pos_int(regs_per_thread, "regs_per_thread")
    s_smem = _require_nonneg_int(static_smem, "static_smem")
    d_smem = _require_nonneg_int(dynamic_smem, "dynamic_smem")
    g_stream = _require_nonneg_int(stream, "stream")
    is_graph_launch = _require_bool(graph_launch, "graph_launch")

    per_iter_bytes = n_ctas * n_threads * vector_bytes
    if per_iter_bytes > MAX_ADDR:
        raise PlanError(
            f"Per-iteration grid stride ({per_iter_bytes}) exceeds 2^47 ({MAX_ADDR})"
        )

    if iterations is None:
        if n_bytes % per_iter_bytes != 0:
            raise PlanError(
                f"total_bytes ({n_bytes}) must be divisible by ctas * threads * vector_bytes "
                f"({per_iter_bytes})"
            )
        iters = n_bytes // per_iter_bytes
        if iters > MAX_INT32:
            raise PlanError(f"Computed iterations ({iters}) exceeds {MAX_INT32}")
    else:
        iters = _require_pos_int(iterations, "iterations")
        expected = per_iter_bytes * iters
        if n_bytes != expected:
            raise PlanError(
                f"total_bytes ({n_bytes}) must equal ctas * threads * vector_bytes * iterations "
                f"({expected})"
            )

    warps = n_threads // 32
    addr = {
        "offset": 0,
        "cta": n_threads * vector_bytes,
        "warp": 32 * vector_bytes,
        "lane": vector_bytes,
        "loop": [per_iter_bytes],
    }

    return {
        "schema": PLAN_SCHEMA,
        "labels": {
            "schedule": "grid_stride_copy",
            "total_bytes": n_bytes,
            "ctas": n_ctas,
            "threads": n_threads,
            "warps": warps,
            "vector_bytes": vector_bytes,
            "iterations": iters,
            "useful_bytes": 2 * n_bytes,
        },
        "interval": {"graph_launch": is_graph_launch},
        "buffers": {
            "src": {"base": s_base, "bytes": n_bytes},
            "dst": {"base": d_base, "bytes": n_bytes},
        },
        "templates": {
            tmpl_id: {
                "threads": n_threads,
                "regs_per_thread": regs,
                "static_smem": s_smem,
                "dynamic_smem": d_smem,
                "roles": [
                    {
                        "warps": warps,
                        "program": [
                            {
                                "op": "loop",
                                "count": iters,
                                "body": [
                                    {
                                        "op": "load",
                                        "unit": ld_unit,
                                        "buffer": "src",
                                        "bytes": vector_bytes,
                                        "lanes": 32,
                                        "address": dict(addr),
                                        "after": [],
                                        "token": "loaded",
                                    },
                                    {
                                        "op": "store",
                                        "unit": st_unit,
                                        "buffer": "dst",
                                        "bytes": vector_bytes,
                                        "lanes": 32,
                                        "address": dict(addr),
                                        "after": ["loaded"],
                                        "token": None,
                                    },
                                ],
                            }
                        ],
                    }
                ],
            }
        },
        "grids": [
            {
                "id": g_id,
                "stream": g_stream,
                "after": [],
                "template": tmpl_id,
                "ctas": n_ctas,
            }
        ],
    }


def mma_tile_plan(
    *,
    ctas: int,
    warps: int,
    k_steps: int,
    mma_unit: str,
    chain_ops: int = 1,
    independent_ops: int = 0,
    groups_per_op: int = 1,
    graph_launch: bool = False,
    regs_per_thread: int = 64,
    static_smem: int = 0,
    dynamic_smem: int = 0,
    stream: int = 0,
    template_id: str = "mma_tile",
    grid_id: str = "mma_grid",
) -> dict[str, Any]:
    """Build a known-tile compute-only MMA schedule (andante.sm120.plan.v3).

    Each of `k_steps` loop iterations issues `chain_ops` dependent MMA `issue` ops
    forming an explicit accumulator token chain ending with a `wait` on the final
    chain token (so the next iteration starts after the chain completes), plus
    `independent_ops` unchained MMA `issue` ops.
    """
    n_ctas = _require_pos_int(ctas, "ctas")
    n_warps = _require_pos_int(warps, "warps")
    n_threads = n_warps * 32
    if n_threads > MAX_INT32:
        raise PlanError(f"warps * 32 ({n_threads}) exceeds {MAX_INT32}")
    steps = _require_pos_int(k_steps, "k_steps")
    unit = _require_nonempty_str(mma_unit, "mma_unit")
    n_chain = _require_pos_int(chain_ops, "chain_ops")
    n_indep = _require_nonneg_int(independent_ops, "independent_ops")
    n_groups = _require_pos_int(groups_per_op, "groups_per_op")
    regs = _require_pos_int(regs_per_thread, "regs_per_thread")
    s_smem = _require_nonneg_int(static_smem, "static_smem")
    d_smem = _require_nonneg_int(dynamic_smem, "dynamic_smem")
    g_stream = _require_nonneg_int(stream, "stream")
    is_graph_launch = _require_bool(graph_launch, "graph_launch")
    tmpl_id = _require_nonempty_str(template_id, "template_id")
    g_id = _require_nonempty_str(grid_id, "grid_id")

    body: list[dict[str, Any]] = []
    for idx in range(n_chain):
        after = [] if idx == 0 else [f"acc_{idx - 1}"]
        body.append(
            {
                "op": "issue",
                "unit": unit,
                "n": n_groups,
                "after": after,
                "token": f"acc_{idx}",
            }
        )
    for _ in range(n_indep):
        body.append(
            {
                "op": "issue",
                "unit": unit,
                "n": n_groups,
                "after": [],
                "token": None,
            }
        )
    body.append({"op": "wait", "tokens": [f"acc_{n_chain - 1}"]})

    return {
        "schema": PLAN_SCHEMA,
        "labels": {
            "schedule": "mma_tile",
            "ctas": n_ctas,
            "warps": n_warps,
            "threads": n_threads,
            "k_steps": steps,
            "chain_ops": n_chain,
            "independent_ops": n_indep,
            "groups_per_op": n_groups,
            "issue_groups_per_warp": steps * (n_chain + n_indep) * n_groups,
        },
        "interval": {"graph_launch": is_graph_launch},
        "buffers": {},
        "templates": {
            tmpl_id: {
                "threads": n_threads,
                "regs_per_thread": regs,
                "static_smem": s_smem,
                "dynamic_smem": d_smem,
                "roles": [
                    {
                        "warps": n_warps,
                        "program": [
                            {
                                "op": "loop",
                                "count": steps,
                                "body": body,
                            }
                        ],
                    }
                ],
            }
        },
        "grids": [
            {
                "id": g_id,
                "stream": g_stream,
                "after": [],
                "template": tmpl_id,
                "ctas": n_ctas,
            }
        ],
    }

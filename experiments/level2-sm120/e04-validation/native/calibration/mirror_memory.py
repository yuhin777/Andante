"""Mirror execution-plan generators for SM120 memory subsystem probes.

Each mirror reproduces the probe kernel's grid geometry, block size, compiled
register allocation (``numRegs``), buffer layout, L2 warm-up / cold-flush state,
and affine global memory access pattern from ``probe_memory.cu`` without reading
any measured timing values.

Configurations that cannot be represented as affine address expressions in
``andante.sm120.plan.v3`` (such as driver-opaque ``cudaMemcpyDeviceToDevice``,
the LCG permutation in ``stride_perm``, and runtime-pointer-filtered ``xor7``
L2 partition/set conflict offset tables) are marked ``unmirrorable`` and excluded
from calibration fits and blind evaluation gates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Mapping

import common
from model.sm120.frontend.templates import copy_plan
from model.sm120.ir.plan import BUFFER_ALIGN, PLAN_SCHEMA

EXPECTED_SMS = 170
L2_CAPACITY_BYTES = 96 * 1024 * 1024
L2_LINE_BYTES = 128
MIB = 1024 * 1024
KIB = 1024

# Footprint scaling thresholds for large DRAM-streaming kernels (> 16M sectors)
# where the probe family itself demonstrates footprint invariance in the DRAM regime.
_SCALED_DRAM_COPY_MIB = 64
_SCALED_DRAM_READ_MIB = 64
_SCALED_DRAM_STORE_MIB = 64
_DIRTY_PREFILL_CAP_MIB = 96  # Floor-aligned (< L2_CAPACITY_BYTES): zero prep evictions, dirty L2 prefill


def _align_up(value: int, align: int = BUFFER_ALIGN) -> int:
    return ((value + align - 1) // align) * align


def _regs_from_row(row: Mapping[str, Any], default: int) -> int:
    raw = row.get("registers", default)
    if isinstance(raw, list):
        raw = raw[0] if raw else default
    val = int(raw) if raw is not None else default
    return max(1, val)


def _local_bytes_from_row(row: Mapping[str, Any]) -> int:
    raw = row.get("local_bytes", 0)
    if isinstance(raw, list):
        return max(int(x) for x in raw) if raw else 0
    return int(raw) if raw is not None else 0


def _unmirrorable(
    row: Mapping[str, Any],
    *,
    reason: str,
) -> dict[str, Any]:
    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "unmirrorable",
        "reason": reason,
        "unsupported_op": None,
        "plans": [],
        "extract": None,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _unsupported(
    row: Mapping[str, Any],
    *,
    reason: str,
    unsupported_op: str | None = None,
) -> dict[str, Any]:
    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "unsupported",
        "reason": reason,
        "unsupported_op": unsupported_op,
        "plans": [],
        "extract": None,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _make_launch_ref_plan(
    *,
    config_id: str,
    subprobe: str,
    ctas: int,
    threads: int,
    warps: int,
    regs: int,
) -> dict[str, Any]:
    """Minimal standalone graph-launch plan to measure graph_launch + grid_launch interval."""
    return _make_plan(
        labels={
            "config_id": config_id,
            "subprobe": subprobe,
            "variant": "launch_ref",
        },
        buffers={},
        templates={
            "launch_ref": {
                "threads": threads,
                "regs_per_thread": regs,
                "static_smem": 0,
                "dynamic_smem": 0,
                "roles": [{"warps": warps, "program": []}],
            }
        },
        grids=[{"id": "launch_grid", "stream": 0, "after": [], "template": "launch_ref", "ctas": ctas}],
        graph_launch=True,
    )


def _wrap_read_cg_loop_body(load_op: dict[str, Any]) -> list[dict[str, Any]]:
    """Mirror read_cg_u4_kernel SASS loop (LEA, LEA.HI.X, LDG, IADD.64, ISETP, 2x IADD3, BRA)."""
    ld = dict(load_op)
    ld["after"] = ["rc_lea1"]
    ld["token"] = "val"
    return [
        {"op": "issue", "unit": "imad", "n": 1, "after": [], "token": "rc_lea0"},
        {"op": "issue", "unit": "imad", "n": 1, "after": ["rc_lea0"], "token": "rc_lea1"},
        ld,
        {"op": "issue", "unit": "imad", "n": 2, "after": [], "token": "rc_iadd64"},
        {"op": "issue", "unit": "imad", "n": 1, "after": ["rc_iadd64"], "token": "rc_setp"},
        {"op": "issue", "unit": "imad", "n": 1, "after": ["val"], "token": "rc_acc0"},
        {"op": "issue", "unit": "imad", "n": 1, "after": ["rc_acc0"], "token": "rc_acc1"},
        {"op": "issue", "unit": "branch", "n": 1, "after": ["rc_setp"], "token": "rc_br"},
        {"op": "wait", "tokens": ["rc_acc1", "rc_br"]},
    ]


def _wrap_copy_loop_body(load_op: dict[str, Any], store_op: dict[str, Any]) -> list[dict[str, Any]]:
    """Mirror copy_vec_kernel SASS loop (SHF, IMAD.SHL, IADD.64, LDG, IADD.64, STG, IADD.64, ISETP, BRA)."""
    ld = dict(load_op)
    ld["after"] = ["cp_sptr"]
    ld["token"] = "loaded"
    st = dict(store_op)
    st["after"] = ["loaded", "cp_dptr"]
    st["token"] = None
    return [
        {"op": "issue", "unit": "imad", "n": 1, "after": [], "token": "cp_shf"},
        {"op": "issue", "unit": "imad", "n": 1, "after": [], "token": "cp_shl"},
        {"op": "issue", "unit": "imad", "n": 2, "after": ["cp_shf", "cp_shl"], "token": "cp_sptr"},
        ld,
        {"op": "issue", "unit": "imad", "n": 2, "after": ["cp_shf", "cp_shl"], "token": "cp_dptr"},
        st,
        {"op": "issue", "unit": "imad", "n": 2, "after": [], "token": "cp_iadd64"},
        {"op": "issue", "unit": "imad", "n": 1, "after": ["cp_iadd64"], "token": "cp_setp"},
        {"op": "issue", "unit": "branch", "n": 1, "after": ["cp_setp"], "token": "cp_br"},
        {"op": "wait", "tokens": ["cp_br"]},
    ]


def _wrap_store_loop_body(store_op: dict[str, Any]) -> list[dict[str, Any]]:
    """Mirror store_stream_kernel SASS loop (LEA, LEA.HI.X, IADD.64, STG, ISETP, BRA)."""
    st = dict(store_op)
    st["after"] = ["st_lea1"]
    st["token"] = None
    return [
        {"op": "issue", "unit": "imad", "n": 1, "after": [], "token": "st_lea0"},
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_lea0"], "token": "st_lea1"},
        {"op": "issue", "unit": "imad", "n": 2, "after": [], "token": "st_iadd64"},
        st,
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_iadd64"], "token": "st_setp"},
        {"op": "issue", "unit": "branch", "n": 1, "after": ["st_setp"], "token": "st_br"},
        {"op": "wait", "tokens": ["st_br"]},
    ]


def _wrap_copy_template(cp_tmpl: Mapping[str, Any], *, warps: int, iters: int) -> dict[str, Any]:
    """Attach compiled copy_vec_kernel SASS loop ops around load/store in a copy_plan template."""
    orig_body = cp_tmpl["roles"][0]["program"][0]["body"]
    return {
        **cp_tmpl,
        "roles": [
            {
                "warps": warps,
                "program": [
                    {
                        "op": "loop",
                        "count": iters,
                        "body": _wrap_copy_loop_body(orig_body[0], orig_body[1]),
                    }
                ],
            }
        ],
    }


def _make_plan(
    *,
    labels: Mapping[str, Any],
    buffers: Mapping[str, dict[str, int]],
    templates: Mapping[str, Any],
    grids: list[dict[str, Any]],
    graph_launch: bool = False,
) -> dict[str, Any]:
    return {
        "schema": PLAN_SCHEMA,
        "labels": dict(labels),
        "interval": {"graph_launch": graph_launch},
        "buffers": {k: dict(v) for k, v in buffers.items()},
        "templates": dict(templates),
        "grids": grids,
    }


def _warm_lines_template_and_grid(
    *,
    buffer_name: str,
    buf_bytes: int,
    regs: int,
    sector0_only: bool,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """Build a fast multi-SM L2 warmup template/grid covering ``buf_bytes``."""
    if sector0_only:
        # Touch sector 0 of every 128 B cache line using 32 lanes * 128 B stride.
        n_lines = max(1, buf_bytes // L2_LINE_BYTES)
        ctas = 128 if n_lines >= 4096 else 1
        warps = 8 if n_lines >= 4096 else 1
        threads = warps * 32
        lines_per_iter = ctas * threads
        iters = max(1, (n_lines + lines_per_iter - 1) // lines_per_iter)
        required_bytes = iters * lines_per_iter * L2_LINE_BYTES
        addr = {
            "offset": 0,
            "cta": threads * L2_LINE_BYTES,
            "warp": 32 * L2_LINE_BYTES,
            "lane": L2_LINE_BYTES,
            "loop": [lines_per_iter * L2_LINE_BYTES],
        }
        op_bytes = 4
    else:
        ctas = EXPECTED_SMS
        warps = 8
        threads = warps * 32
        per_iter = ctas * threads * 16
        iters = max(1, (buf_bytes + per_iter - 1) // per_iter)
        required_bytes = iters * per_iter
        addr = {
            "offset": 0,
            "cta": threads * 16,
            "warp": 32 * 16,
            "lane": 16,
            "loop": [per_iter],
        }
        op_bytes = 16

    tmpl = {
        "threads": threads,
        "regs_per_thread": regs,
        "static_smem": 0,
        "dynamic_smem": 0,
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
                                "unit": "lsu",
                                "buffer": buffer_name,
                                "bytes": op_bytes,
                                "lanes": 32,
                                "address": addr,
                                "after": [],
                                "token": None,
                            }
                        ],
                    }
                ],
            }
        ],
    }
    grid = {
        "id": "warmup_grid",
        "stream": 0,
        "after": [],
        "template": "warmup",
        "ctas": ctas,
    }
    return tmpl, grid, max(buf_bytes, required_bytes)


def _build_ptr_chase_unloaded_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    footprint_kib = int(params["footprint_kib"])
    blocks = int(params["blocks"])
    warps = int(params["warps"])
    threads = warps * 32
    regs = _regs_from_row(row, 16)
    buf_bytes = footprint_kib * KIB
    n_lines = max(1, buf_bytes // L2_LINE_BYTES)
    warm_l2 = footprint_kib <= 96 * 1024

    if n_lines <= 576:
        # 64 KiB = 512 lines: wrap full ring once vs twice for exact reuse.
        steps_short, steps_long = n_lines, 2 * n_lines
        warm_count = n_lines
        step_stride = L2_LINE_BYTES
        short_plan_args = (1, n_lines, step_stride, "short")
        long_plan_args = (2, n_lines, step_stride, "long")
        divisor = n_lines
    else:
        steps_short = 64
        steps_long = 576
        stride_lines = max(1, n_lines // steps_long)
        step_stride = stride_lines * L2_LINE_BYTES
        warm_count = steps_long
        short_plan_args = (1, steps_short, step_stride, "short")
        long_plan_args = (1, steps_long, step_stride, "long")
        divisor = steps_long - steps_short

    def make_plan(outer_count: int, inner_count: int, stride_b: int, tag: str) -> dict[str, Any]:
        templates: dict[str, Any] = {}
        grids: list[dict[str, Any]] = []
        if warm_l2:
            # Warm the exact lines visited by the chase loop so L2 starts hot with minimal engine work.
            templates["warmup"] = {
                "threads": 32,
                "regs_per_thread": regs,
                "static_smem": 0,
                "dynamic_smem": 0,
                "roles": [
                    {
                        "warps": 1,
                        "program": [
                            {
                                "op": "loop",
                                "count": warm_count,
                                "body": [
                                    {
                                        "op": "load",
                                        "unit": "lsu",
                                        "buffer": "ring",
                                        "bytes": 4,
                                        "lanes": 32,
                                        "address": {
                                            "offset": 0,
                                            "cta": 0,
                                            "warp": 0,
                                            "lane": 0,
                                            "loop": [stride_b],
                                        },
                                        "after": [],
                                        "token": None,
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
            grids.append(
                {"id": "warmup_grid", "stream": 0, "after": [], "template": "warmup", "ctas": 1}
            )

        if outer_count == 1:
            prog = [
                {
                    "op": "loop",
                    "count": inner_count,
                    "body": [
                        {
                            "op": "load",
                            "unit": "lsu",
                            "buffer": "ring",
                            "bytes": 4,
                            "lanes": 32,
                            "address": {
                                "offset": 0,
                                "cta": 0,
                                "warp": 0,
                                "lane": 0,
                                "loop": [stride_b],
                            },
                            "after": [],
                            "token": "next_idx",
                        },
                        {"op": "wait", "tokens": ["next_idx"]},
                    ],
                }
            ]
        else:
            prog = [
                {
                    "op": "loop",
                    "count": outer_count,
                    "body": [
                        {
                            "op": "loop",
                            "count": inner_count,
                            "body": [
                                {
                                    "op": "load",
                                    "unit": "lsu",
                                    "buffer": "ring",
                                    "bytes": 4,
                                    "lanes": 32,
                                    "address": {
                                        "offset": 0,
                                        "cta": 0,
                                        "warp": 0,
                                        "lane": 0,
                                        "loop": [0, stride_b],
                                    },
                                    "after": [],
                                    "token": "next_idx",
                                },
                                {"op": "wait", "tokens": ["next_idx"]},
                            ],
                        }
                    ],
                }
            ]

        templates["chase"] = {
            "threads": threads,
            "regs_per_thread": regs,
            "static_smem": 0,
            "dynamic_smem": 0,
            "roles": [{"warps": warps, "program": prog}],
        }
        grids.append(
            {
                "id": "chase_grid",
                "stream": 0,
                "after": [],
                "template": "chase",
                "ctas": blocks,
            }
        )
        return _make_plan(
            labels={
                "config_id": row["config_id"],
                "subprobe": "ptr_chase_unloaded",
                "variant": tag,
                "footprint_kib": footprint_kib,
                "steps": outer_count * inner_count,
            },
            buffers={"ring": {"base": 0, "bytes": buf_bytes}},
            templates=templates,
            grids=grids,
        )

    short_plan = make_plan(*short_plan_args)
    long_plan = make_plan(*long_plan_args)

    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": [short_plan, long_plan],
        "extract": "diff_cycles",
        "divisor": divisor,
        "scale_note": None,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_ptr_chase_loaded_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    footprint_mib = int(params["footprint_mib"])
    blocks = int(params["blocks"])
    warps = int(params["warps"])
    burst = int(params["burst"])
    threads = warps * 32
    regs = _regs_from_row(row, 18)
    buf_bytes = footprint_mib * MIB
    n_lines = buf_bytes // L2_LINE_BYTES
    total_chains = blocks * warps * burst
    warm_l2 = footprint_mib <= 96

    max_inner = max(1, n_lines // total_chains)
    warm_steps = min(max_inner, 24)
    loop_stride = total_chains * L2_LINE_BYTES
    dram_sliced = footprint_mib > 96 and n_lines >= total_chains * 24

    if dram_sliced:
        # Spread burst chains across independent footprint slices so DRAM bank/row locality
        # matches the random permutation ring instead of clustering bursts inside 1024 B.
        slice_lines = n_lines // burst
        chain_lines = slice_lines // (blocks * warps)
        slice_bytes = slice_lines * L2_LINE_BYTES
        chain_bytes = chain_lines * L2_LINE_BYTES
        step_lines = max(1, chain_lines // 24)
        step_bytes = step_lines * L2_LINE_BYTES
        max_inner = max(1, chain_lines // step_lines)
        cta_stride = warps * chain_bytes
        warp_stride = chain_bytes

        def burst_offset(d_idx: int) -> int:
            return d_idx * slice_bytes

        inner_step_stride = step_bytes
    else:
        cta_stride = warps * burst * L2_LINE_BYTES
        warp_stride = burst * L2_LINE_BYTES

        def burst_offset(d_idx: int) -> int:
            return d_idx * L2_LINE_BYTES

        inner_step_stride = loop_stride

    def make_plan(outer_count: int, inner_count: int, tag: str) -> dict[str, Any]:
        templates: dict[str, Any] = {}
        grids: list[dict[str, Any]] = []
        if warm_l2:
            # Warm exactly the unique lines visited across all burst chains and steps.
            warm_body = [
                {
                    "op": "load",
                    "unit": "lsu",
                    "buffer": "ring",
                    "bytes": 4,
                    "lanes": 32,
                    "address": {
                        "offset": burst_offset(d),
                        "cta": cta_stride,
                        "warp": warp_stride,
                        "lane": 0,
                        "loop": [inner_step_stride],
                    },
                    "after": [],
                    "token": None,
                }
                for d in range(burst)
            ]
            templates["warmup"] = {
                "threads": threads,
                "regs_per_thread": regs,
                "static_smem": 0,
                "dynamic_smem": 0,
                "roles": [
                    {
                        "warps": warps,
                        "program": [{"op": "loop", "count": warm_steps, "body": warm_body}],
                    }
                ],
            }
            grids.append(
                {
                    "id": "warmup_grid",
                    "stream": 0,
                    "after": [],
                    "template": "warmup",
                    "ctas": blocks,
                }
            )

        inner_body: list[dict[str, Any]] = []
        tokens: list[str] = []
        for d in range(burst):
            tok = f"c{d}"
            tokens.append(tok)
            addr_loop = [inner_step_stride] if outer_count == 1 else [0, inner_step_stride]
            inner_body.append(
                {
                    "op": "load",
                    "unit": "lsu",
                    "buffer": "ring",
                    "bytes": 4,
                    "lanes": 32,
                    "address": {
                        "offset": burst_offset(d),
                        "cta": cta_stride,
                        "warp": warp_stride,
                        "lane": 0,
                        "loop": addr_loop,
                    },
                    "after": [],
                    "token": tok,
                }
            )
        inner_body.append({"op": "wait", "tokens": tokens})

        if outer_count == 1:
            prog = [{"op": "loop", "count": inner_count, "body": inner_body}]
        else:
            prog = [
                {
                    "op": "loop",
                    "count": outer_count,
                    "body": [{"op": "loop", "count": inner_count, "body": inner_body}],
                }
            ]

        templates["chase"] = {
            "threads": threads,
            "regs_per_thread": regs,
            "static_smem": 0,
            "dynamic_smem": 0,
            "roles": [{"warps": warps, "program": prog}],
        }
        grids.append(
            {
                "id": "chase_grid",
                "stream": 0,
                "after": [],
                "template": "chase",
                "ctas": blocks,
            }
        )
        return _make_plan(
            labels={
                "config_id": row["config_id"],
                "subprobe": "ptr_chase_loaded",
                "variant": tag,
                "footprint_mib": footprint_mib,
                "burst": burst,
                "steps": outer_count * inner_count,
            },
            buffers={"ring": {"base": 0, "bytes": buf_bytes}},
            templates=templates,
            grids=grids,
        )

    if max_inner >= 24:
        steps_short, steps_long = 8, 24
        short_plan = make_plan(1, steps_short, "short")
        long_plan = make_plan(1, steps_long, "long")
        divisor = steps_long - steps_short
    else:
        # e.g. 16 MiB with 21,760 chains -> max_inner = 6: wrap cleanly via outer loop
        outer_short = 1
        outer_long = max(2, (24 + max_inner - 1) // max_inner)
        short_plan = make_plan(outer_short, max_inner, "short")
        long_plan = make_plan(outer_long, max_inner, "long")
        divisor = (outer_long - outer_short) * max_inner

    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": [short_plan, long_plan],
        "extract": "diff_cycles",
        "divisor": divisor,
        "scale_note": None,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_copy_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    size_mib = int(params["size_mib"])
    vec_bytes = int(params["vec_bytes"])
    ctas = int(params["ctas"])
    warps = int(params["warps"])
    threads = warps * 32
    regs = _regs_from_row(row, 18)

    scale_note: str | None = None
    eff_mib = size_mib
    if size_mib >= 256:
        eff_mib = _SCALED_DRAM_COPY_MIB
        scale_note = (
            f"Scaled DRAM copy footprint {size_mib} MiB -> {eff_mib} MiB "
            f"(steady-state DRAM regime; check footprint invariance in the run summary)"
        )

    per_iter = ctas * threads * vec_bytes
    iters = max(1, round((eff_mib * MIB) / per_iter))
    total = iters * per_iter

    if size_mib <= 48:
        # Fits cleanly inside 96 MiB L2: prepare_copy_kernel warms both src and dst with 0 evictions.
        w_per = EXPECTED_SMS * 256 * 16
        w_iters = max(1, round(total / w_per))
        buf_sz = max(total, w_iters * w_per)
        dst_base = _align_up(buf_sz)
        buffers = {
            "src": {"base": 0, "bytes": buf_sz},
            "dst": {"base": dst_base, "bytes": buf_sz},
        }
        prep_body = [
            {
                "op": "store",
                "unit": "lsu",
                "buffer": "src",
                "bytes": 16,
                "lanes": 32,
                "address": {
                    "offset": 0,
                    "cta": 256 * 16,
                    "warp": 32 * 16,
                    "lane": 16,
                    "loop": [w_per],
                },
                "after": [],
                "token": None,
            },
            {
                "op": "store",
                "unit": "lsu",
                "buffer": "dst",
                "bytes": 16,
                "lanes": 32,
                "address": {
                    "offset": 0,
                    "cta": 256 * 16,
                    "warp": 32 * 16,
                    "lane": 16,
                    "loop": [w_per],
                },
                "after": [],
                "token": None,
            },
        ]
        plan = _make_plan(
            labels={
                "config_id": row["config_id"],
                "subprobe": row.get("subprobe"),
                "size_mib": size_mib,
                "effective_mib": eff_mib,
                "warm_mode": "src_and_dst",
            },
            buffers=buffers,
            templates={
                "prep": {
                    "threads": 256,
                    "regs_per_thread": regs,
                    "static_smem": 0,
                    "dynamic_smem": 0,
                    "roles": [
                        {
                            "warps": 8,
                            "program": [{"op": "loop", "count": w_iters, "body": prep_body}],
                        }
                    ],
                },
                "copy": _wrap_copy_template(
                    copy_plan(
                        total_bytes=total,
                        ctas=ctas,
                        threads=threads,
                        vector_bytes=vec_bytes,
                        src_base=0,
                        dst_base=dst_base,
                        load_unit="lsu",
                        store_unit="lsu",
                        iterations=iters,
                        regs_per_thread=regs,
                    )["templates"]["copy"],
                    warps=warps,
                    iters=iters,
                ),
            },
            grids=[
                {"id": "prep", "stream": 0, "after": [], "template": "prep", "ctas": EXPECTED_SMS},
                {"id": "copy", "stream": 0, "after": [], "template": "copy", "ctas": ctas},
            ],
        )
        plans = [
            plan,
            _make_launch_ref_plan(
                config_id=str(row["config_id"]),
                subprobe=str(row.get("subprobe")),
                ctas=ctas,
                threads=threads,
                warps=warps,
                regs=regs,
            ),
        ]
        extract = "second_grid_standalone_gbps"
    elif size_mib == 64:
        # 2 * 64 MiB = 128 MiB > 96 MiB L2: cap prep dirty footprint to 96 MiB
        # (32 MiB of src + 64 MiB of dst) so prep incurs zero writebacks while copy sees partial L2 hit + dirty writeback.
        w_per = EXPECTED_SMS * 256 * 16
        w_src_iters = max(1, round((32 * MIB) / w_per))
        w_dst_iters = max(1, round((64 * MIB) / w_per))
        buf_sz = max(total, w_src_iters * w_per, w_dst_iters * w_per)
        dst_base = _align_up(buf_sz)
        buffers = {
            "src": {"base": 0, "bytes": buf_sz},
            "dst": {"base": dst_base, "bytes": buf_sz},
        }
        plan = _make_plan(
            labels={
                "config_id": row["config_id"],
                "subprobe": row.get("subprobe"),
                "size_mib": size_mib,
                "effective_mib": eff_mib,
                "warm_mode": "partial_l2_96mib",
            },
            buffers=buffers,
            templates={
                "prep": {
                    "threads": 256,
                    "regs_per_thread": regs,
                    "static_smem": 0,
                    "dynamic_smem": 0,
                    "roles": [
                        {
                            "warps": 8,
                            "program": [
                                {
                                    "op": "loop",
                                    "count": w_src_iters,
                                    "body": [
                                        {
                                            "op": "store",
                                            "unit": "lsu",
                                            "buffer": "src",
                                            "bytes": 16,
                                            "lanes": 32,
                                            "address": {
                                                "offset": 0,
                                                "cta": 256 * 16,
                                                "warp": 32 * 16,
                                                "lane": 16,
                                                "loop": [w_per],
                                            },
                                            "after": [],
                                            "token": None,
                                        }
                                    ],
                                },
                                {
                                    "op": "loop",
                                    "count": w_dst_iters,
                                    "body": [
                                        {
                                            "op": "store",
                                            "unit": "lsu",
                                            "buffer": "dst",
                                            "bytes": 16,
                                            "lanes": 32,
                                            "address": {
                                                "offset": 0,
                                                "cta": 256 * 16,
                                                "warp": 32 * 16,
                                                "lane": 16,
                                                "loop": [w_per],
                                            },
                                            "after": [],
                                            "token": None,
                                        }
                                    ],
                                },
                            ],
                        }
                    ],
                },
                "copy": _wrap_copy_template(
                    copy_plan(
                        total_bytes=total,
                        ctas=ctas,
                        threads=threads,
                        vector_bytes=vec_bytes,
                        src_base=0,
                        dst_base=dst_base,
                        load_unit="lsu",
                        store_unit="lsu",
                        iterations=iters,
                        regs_per_thread=regs,
                    )["templates"]["copy"],
                    warps=warps,
                    iters=iters,
                ),
            },
            grids=[
                {"id": "prep", "stream": 0, "after": [], "template": "prep", "ctas": EXPECTED_SMS},
                {"id": "copy", "stream": 0, "after": [], "template": "copy", "ctas": ctas},
            ],
        )
        plans = [
            plan,
            _make_launch_ref_plan(
                config_id=str(row["config_id"]),
                subprobe=str(row.get("subprobe")),
                ctas=ctas,
                threads=threads,
                warps=warps,
                regs=regs,
            ),
        ]
        extract = "second_grid_standalone_gbps"
    else:
        # DRAM regime (>= 256 MiB): prefill <= 90 MiB dirty lines in a disjoint buffer so
        # prep creates zero channel tail backlog while copy experiences dirty evictions from iter 0.
        w_per = EXPECTED_SMS * 256 * 16
        w_iters = max(1, (_DIRTY_PREFILL_CAP_MIB * MIB) // w_per)
        w_bytes = w_iters * w_per
        dst_base = _align_up(total)
        dum_base = _align_up(dst_base + total)
        base_cp = copy_plan(
            total_bytes=total,
            ctas=ctas,
            threads=threads,
            vector_bytes=vec_bytes,
            src_base=0,
            dst_base=dst_base,
            load_unit="lsu",
            store_unit="lsu",
            iterations=iters,
            regs_per_thread=regs,
        )
        plan = _make_plan(
            labels={
                "config_id": row["config_id"],
                "subprobe": row.get("subprobe"),
                "size_mib": size_mib,
                "effective_mib": eff_mib,
                "warm_mode": "dirty_prefill_90mib",
            },
            buffers={
                "src": {"base": 0, "bytes": total},
                "dst": {"base": dst_base, "bytes": total},
                "dirty_prefill": {"base": dum_base, "bytes": w_bytes},
            },
            templates={
                "prep": {
                    "threads": 256,
                    "regs_per_thread": regs,
                    "static_smem": 0,
                    "dynamic_smem": 0,
                    "roles": [
                        {
                            "warps": 8,
                            "program": [
                                {
                                    "op": "loop",
                                    "count": w_iters,
                                    "body": [
                                        {
                                            "op": "store",
                                            "unit": "lsu",
                                            "buffer": "dirty_prefill",
                                            "bytes": 16,
                                            "lanes": 32,
                                            "address": {
                                                "offset": 0,
                                                "cta": 256 * 16,
                                                "warp": 32 * 16,
                                                "lane": 16,
                                                "loop": [w_per],
                                            },
                                            "after": [],
                                            "token": None,
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                },
                "copy": _wrap_copy_template(base_cp["templates"]["copy"], warps=warps, iters=iters),
            },
            grids=[
                {"id": "prep", "stream": 0, "after": [], "template": "prep", "ctas": EXPECTED_SMS},
                {"id": "copy", "stream": 0, "after": [], "template": "copy", "ctas": ctas},
            ],
        )
        plans = [plan]
        extract = "second_grid_gbps"

    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": plans,
        "extract": extract,
        "useful_bytes": 2 * total,
        "scale_note": scale_note,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_read_stream_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    size_mib = int(params["size_mib"])
    vec_bytes = int(params["vec_bytes"])
    ctas = int(params["ctas"])
    warps = int(params["warps"])
    threads = warps * 32
    regs = _regs_from_row(row, 18)

    scale_note: str | None = None
    warm_l2 = size_mib <= 96
    eff_mib = size_mib
    if not warm_l2 and size_mib > _SCALED_DRAM_READ_MIB:
        eff_mib = _SCALED_DRAM_READ_MIB
        scale_note = (
            f"Scaled cold DRAM read footprint {size_mib} MiB -> {eff_mib} MiB "
            f"(L2 starts empty; steady-state DRAM regime — check footprint invariance in the run summary)"
        )

    per_iter = ctas * threads * vec_bytes
    iters = max(1, round((eff_mib * MIB) / per_iter))
    total = iters * per_iter

    if warm_l2:
        # 16 MiB L2-resident read stream: warm 16 MiB once, compare rounds=1 vs rounds=3.
        def make_warm_read_plan(rounds: int, tag: str) -> dict[str, Any]:
            w_tmpl, w_grid, buf_sz = _warm_lines_template_and_grid(
                buffer_name="src",
                buf_bytes=total,
                regs=regs,
                sector0_only=False,
            )
            r_tmpl = {
                "threads": threads,
                "regs_per_thread": regs,
                "static_smem": 0,
                "dynamic_smem": 0,
                "roles": [
                    {
                        "warps": warps,
                        "program": [
                            {
                                "op": "loop",
                                "count": rounds,
                                "body": [
                                    {
                                        "op": "loop",
                                        "count": iters,
                                        "body": _wrap_read_cg_loop_body(
                                            {
                                                "op": "load",
                                                "unit": "lsu",
                                                "buffer": "src",
                                                "bytes": vec_bytes,
                                                "lanes": 32,
                                                "address": {
                                                    "offset": 0,
                                                    "cta": threads * vec_bytes,
                                                    "warp": 32 * vec_bytes,
                                                    "lane": vec_bytes,
                                                    "loop": [0, per_iter],
                                                },
                                                "after": [],
                                                "token": "val",
                                            }
                                        ),
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
            return _make_plan(
                labels={
                    "config_id": row["config_id"],
                    "subprobe": "read_stream",
                    "variant": tag,
                    "size_mib": size_mib,
                    "rounds": rounds,
                },
                buffers={"src": {"base": 0, "bytes": buf_sz}},
                templates={"warmup": w_tmpl, "read": r_tmpl},
                grids=[
                    w_grid,
                    {"id": "read_grid", "stream": 0, "after": [], "template": "read", "ctas": ctas},
                ],
            )

        r_short, r_long = 1, 3
        actual_rounds = max(1, int(params.get("rounds", 16 if size_mib == 16 else 1)))
        return {
            "config_id": row["config_id"],
            "probe": row.get("probe"),
            "subprobe": row.get("subprobe"),
            "status": "ok",
            "reason": None,
            "unsupported_op": None,
            "plans": [
                make_warm_read_plan(r_short, "short"),
                make_warm_read_plan(r_long, "long"),
                _make_launch_ref_plan(
                    config_id=str(row["config_id"]),
                    subprobe="read_stream",
                    ctas=ctas,
                    threads=threads,
                    warps=warps,
                    regs=regs,
                ),
            ],
            "extract": "diff_rounds_standalone_gbps",
            "divisor": r_long - r_short,
            "rounds": actual_rounds,
            "useful_bytes": actual_rounds * total,
            "scale_note": f"Used rounds=1 vs 3 steady-state slope scaled to {actual_rounds} rounds + standalone launch",
            "metric": row["metric"],
            "unit": row["unit"],
        }

    plan = _make_plan(
        labels={
            "config_id": row["config_id"],
            "subprobe": "read_stream",
            "size_mib": size_mib,
            "effective_mib": eff_mib,
        },
        buffers={"src": {"base": 0, "bytes": total}},
        templates={
            "read": {
                "threads": threads,
                "regs_per_thread": regs,
                "static_smem": 0,
                "dynamic_smem": 0,
                "roles": [
                    {
                        "warps": warps,
                        "program": [
                            {
                                "op": "loop",
                                "count": iters,
                                "body": _wrap_read_cg_loop_body(
                                    {
                                        "op": "load",
                                        "unit": "lsu",
                                        "buffer": "src",
                                        "bytes": vec_bytes,
                                        "lanes": 32,
                                        "address": {
                                            "offset": 0,
                                            "cta": threads * vec_bytes,
                                            "warp": 32 * vec_bytes,
                                            "lane": vec_bytes,
                                            "loop": [per_iter],
                                        },
                                        "after": [],
                                        "token": "val",
                                    }
                                ),
                            }
                        ],
                    }
                ],
            }
        },
        grids=[{"id": "read_grid", "stream": 0, "after": [], "template": "read", "ctas": ctas}],
    )
    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": [plan],
        "extract": "first_grid_gbps",
        "useful_bytes": total,
        "scale_note": scale_note,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_store_stream_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    size_mib = int(params["size_mib"])
    vec_bytes = int(params["vec_bytes"])
    ctas = int(params["ctas"])
    warps = int(params["warps"])
    threads = warps * 32
    regs = _regs_from_row(row, 14)

    scale_note: str | None = None
    eff_mib = size_mib
    if size_mib >= 256:
        eff_mib = _SCALED_DRAM_STORE_MIB
        scale_note = (
            f"Scaled DRAM store footprint {size_mib} MiB -> {eff_mib} MiB "
            f"(steady-state DRAM regime; check footprint invariance in the run summary)"
        )

    per_iter = ctas * threads * vec_bytes
    iters = max(1, round((eff_mib * MIB) / per_iter))
    total = iters * per_iter

    if size_mib >= 256:
        # cudaMemsetAsync(d_dst, 0, bytes) precedes store_stream_kernel and leaves L2 full of
        # dirty lines. Prefill <= 96 MiB in a disjoint buffer (0 prep evictions) so the scaled
        # 64 MiB DRAM store exercises dirty evictions and l2_writeback_entries immediately.
        w_per = EXPECTED_SMS * 256 * 16
        w_iters = max(1, (_DIRTY_PREFILL_CAP_MIB * MIB) // w_per)
        w_bytes = w_iters * w_per
        dum_base = _align_up(total)
        buffers = {
            "dst": {"base": 0, "bytes": total},
            "dirty_prefill": {"base": dum_base, "bytes": w_bytes},
        }
        templates = {
            "prep": {
                "threads": 256,
                "regs_per_thread": regs,
                "static_smem": 0,
                "dynamic_smem": 0,
                "roles": [
                    {
                        "warps": 8,
                        "program": [
                            {
                                "op": "loop",
                                "count": w_iters,
                                "body": [
                                    {
                                        "op": "store",
                                        "unit": "lsu",
                                        "buffer": "dirty_prefill",
                                        "bytes": 16,
                                        "lanes": 32,
                                        "address": {
                                            "offset": 0,
                                            "cta": 256 * 16,
                                            "warp": 32 * 16,
                                            "lane": 16,
                                            "loop": [w_per],
                                        },
                                        "after": [],
                                        "token": None,
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
            "store": {
                "threads": threads,
                "regs_per_thread": regs,
                "static_smem": 0,
                "dynamic_smem": 0,
                "roles": [
                    {
                        "warps": warps,
                        "program": [
                            {
                                "op": "loop",
                                "count": iters,
                                "body": _wrap_store_loop_body(
                                    {
                                        "op": "store",
                                        "unit": "lsu",
                                        "buffer": "dst",
                                        "bytes": vec_bytes,
                                        "lanes": 32,
                                        "address": {
                                            "offset": 0,
                                            "cta": threads * vec_bytes,
                                            "warp": 32 * vec_bytes,
                                            "lane": vec_bytes,
                                            "loop": [per_iter],
                                        },
                                        "after": [],
                                        "token": None,
                                    }
                                ),
                            }
                        ],
                    }
                ],
            },
        }
        grids = [
            {"id": "prep", "stream": 0, "after": [], "template": "prep", "ctas": EXPECTED_SMS},
            {"id": "store_grid", "stream": 0, "after": [], "template": "store", "ctas": ctas},
        ]
        extract = "second_grid_gbps"
        graph_launch = False
    else:
        buffers = {"dst": {"base": 0, "bytes": total}}
        templates = {
            "store": {
                "threads": threads,
                "regs_per_thread": regs,
                "static_smem": 0,
                "dynamic_smem": 0,
                "roles": [
                    {
                        "warps": warps,
                        "program": [
                            {
                                "op": "loop",
                                "count": iters,
                                "body": _wrap_store_loop_body(
                                    {
                                        "op": "store",
                                        "unit": "lsu",
                                        "buffer": "dst",
                                        "bytes": vec_bytes,
                                        "lanes": 32,
                                        "address": {
                                            "offset": 0,
                                            "cta": threads * vec_bytes,
                                            "warp": 32 * vec_bytes,
                                            "lane": vec_bytes,
                                            "loop": [per_iter],
                                        },
                                        "after": [],
                                        "token": None,
                                    }
                                ),
                            }
                        ],
                    }
                ],
            }
        }
        grids = [{"id": "store_grid", "stream": 0, "after": [], "template": "store", "ctas": ctas}]
        extract = "first_grid_gbps"
        graph_launch = True

    plan = _make_plan(
        labels={
            "config_id": row["config_id"],
            "subprobe": "store_stream",
            "size_mib": size_mib,
            "effective_mib": eff_mib,
            "cache_op": params.get("cache_op"),
        },
        buffers=buffers,
        templates=templates,
        grids=grids,
        graph_launch=graph_launch,
    )
    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": [plan],
        "extract": extract,
        "useful_bytes": total,
        "scale_note": scale_note,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_stride_perm_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    pattern = str(params["pattern"])
    if pattern == "perm":
        return _unmirrorable(
            row,
            reason=(
                "stride_perm pattern 'perm' computes a modular Knuth LCG bijection "
                "((idx * 2654435761 + 1013904223) & buf_mask), which cannot be expressed "
                "as affine address coefficients in andante.sm120.plan.v3"
            ),
        )
    if not pattern.startswith("stride_"):
        return _unsupported(
            row,
            unsupported_op=pattern,
            reason=f"Unknown stride_perm pattern {pattern!r}",
        )

    stride_bytes = int(pattern.split("_", 1)[1])
    useful_mib = int(params["useful_mib"])
    ctas = int(params["ctas"])
    warps = int(params["warps"])
    threads = warps * 32
    grid_t = ctas * threads
    regs = _regs_from_row(row, 28)

    useful_words = (useful_mib * MIB) // 4
    total_iters = max(1, round(useful_words / grid_t))
    actual_useful_bytes = total_iters * grid_t * 4

    buf_bytes = (64 if useful_mib <= 96 else 512) * MIB
    per_iter_span = grid_t * stride_bytes
    max_thread_span = (ctas - 1) * threads * stride_bytes + (threads - 1) * stride_bytes + 4

    if max_thread_span <= buf_bytes:
        cta_c = threads * stride_bytes
        warp_c = 32 * stride_bytes
        lane_c = stride_bytes
        pass_iters = max(1, (buf_bytes - max_thread_span) // per_iter_span + 1)
        if pass_iters >= total_iters:
            loop_counts = [total_iters]
            loop_coefs = [per_iter_span]
        else:
            num_passes = max(1, round(total_iters / pass_iters))
            slack = buf_bytes - ((pass_iters - 1) * per_iter_span + max_thread_span)
            p1_shift = 128 if slack >= 128 else 0
            if num_passes <= 32 and (num_passes - 1) * p1_shift <= slack:
                actual_useful_bytes = num_passes * pass_iters * grid_t * 4
                loop_counts = [num_passes, pass_iters]
                loop_coefs = [p1_shift, per_iter_span]
            else:
                p1_cnt = min(32, max(1, slack // 128)) if p1_shift else 1
                p2_cnt = max(1, round(num_passes / p1_cnt))
                p2_shift = 4 if (p1_cnt > 1 and (p1_cnt - 1) * p1_shift + (p2_cnt - 1) * 4 <= slack) else 0
                actual_useful_bytes = p2_cnt * p1_cnt * pass_iters * grid_t * 4
                loop_counts = [p2_cnt, p1_cnt, pass_iters]
                loop_coefs = [p2_shift, p1_shift, per_iter_span]
    else:
        # e.g. stride_4096 with 64 MiB buffer: 170*256*4096 = 170 MiB wraps CTAs modulo 64 MiB.
        # Keep exact lane and warp strides inside 64 MiB while assigning distinct CTA offsets.
        lane_c = stride_bytes
        warp_c = 32 * stride_bytes
        warp_span = (warps - 1) * warp_c + 31 * lane_c + 4
        cta_c = 128
        headroom = buf_bytes - ((ctas - 1) * cta_c + warp_span)
        step_c = 128 if (total_iters - 1) * 128 + 4 <= headroom else 4
        loop_counts = [total_iters]
        loop_coefs = [step_c]

    # Mirror compiled SASS hot path of stride_read_kernel (0x3b0..0x710):
    # fast-path 64-bit branch guard -> I2F/MUFU.RCP/F2I + IMAD/ALU div/mod pass_cap ->
    # BRA + BSYNC -> IMAD/SHF/LOP3/LEA address -> ld.global.cg.u32 -> IADD.64/ISETP/IADD3/BRA.
    prog: list[dict[str, Any]] = [
        {"op": "issue", "unit": "imad", "n": 1, "after": [], "token": "st_0"},       # LOP3.LUT (64-bit check)
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_0"], "token": "st_1"}, # ISETP.NE
        {"op": "issue", "unit": "branch", "n": 1, "after": ["st_1"], "token": "st_2"},
        {"op": "issue", "unit": "fma", "n": 1, "after": [], "token": "st_3"},        # I2F.U32.RP
        {"op": "issue", "unit": "sfu", "n": 1, "after": ["st_3"], "token": "st_4"},  # MUFU.RCP
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_4"], "token": "st_5"}, # IADD3
        {"op": "issue", "unit": "fma", "n": 1, "after": ["st_5"], "token": "st_6"},  # F2I.FTZ.U32
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_6"], "token": "st_7"}, # IADD3
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_7"], "token": "st_8"}, # IMAD
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_8"], "token": "st_9"}, # IMAD.HI.U32
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_9"], "token": "st_10"},  # IMAD.HI.U32
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_10"], "token": "st_11"}, # IADD3
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_11"], "token": "st_12"}, # IMAD
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_12"], "token": "st_13"}, # ISETP.GE
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_13"], "token": "st_14"}, # ISETP.GE
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_14"], "token": "st_15"}, # IADD3
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_15"], "token": "st_16"}, # IMAD (in_pass)
        {"op": "issue", "unit": "branch", "n": 1, "after": ["st_16"], "token": "st_17"}, # BRA
        {"op": "issue", "unit": "branch", "n": 1, "after": ["st_17"], "token": "st_18"}, # BSYNC
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_18"], "token": "st_19"}, # IMAD.SHL
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_19"], "token": "st_20"}, # SHF.R.U64
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_20"], "token": "st_21"}, # LOP3.LUT
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_21"], "token": "st_22"}, # IADD3
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_22"], "token": "st_23"}, # IMAD
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_23"], "token": "st_24"}, # LOP3.LUT
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_24"], "token": "st_25"}, # LEA
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_25"], "token": "st_26"}, # LEA.HI.X
        {
            "op": "load",
            "unit": "lsu",
            "buffer": "buf",
            "bytes": 4,
            "lanes": 32,
            "address": {
                "offset": 0,
                "cta": cta_c,
                "warp": warp_c,
                "lane": lane_c,
                "loop": loop_coefs,
            },
            "after": ["st_26"],
            "token": "val",
        },
        {"op": "issue", "unit": "imad", "n": 2, "after": [], "token": "st_27"},       # IADD.64
        {"op": "issue", "unit": "imad", "n": 1, "after": ["st_27"], "token": "st_28"}, # ISETP.GE.U64
        {"op": "issue", "unit": "imad", "n": 1, "after": ["val"], "token": "st_29"},   # IADD3 acc += v
        {"op": "issue", "unit": "branch", "n": 1, "after": ["st_28"], "token": "st_30"}, # BRA
        {"op": "wait", "tokens": ["st_29", "st_30"]},
    ]
    for cnt in reversed(loop_counts):
        prog = [{"op": "loop", "count": cnt, "body": prog}]

    templates: dict[str, Any] = {
        "stride": {
            "threads": threads,
            "regs_per_thread": regs,
            "static_smem": 0,
            "dynamic_smem": 0,
            "roles": [{"warps": warps, "program": prog}],
        }
    }
    grids: list[dict[str, Any]] = []
    actual_buf = buf_bytes
    if useful_mib <= 96:
        w_tmpl, w_grid, actual_buf = _warm_lines_template_and_grid(
            buffer_name="buf",
            buf_bytes=buf_bytes,
            regs=regs,
            sector0_only=False,
        )
        templates["warmup"] = w_tmpl
        grids.append(w_grid)

    grids.append(
        {"id": "stride_grid", "stream": 0, "after": [], "template": "stride", "ctas": ctas}
    )
    plan = _make_plan(
        labels={
            "config_id": row["config_id"],
            "subprobe": "stride_perm",
            "pattern": pattern,
            "useful_mib": useful_mib,
        },
        buffers={"buf": {"base": 0, "bytes": actual_buf}},
        templates=templates,
        grids=grids,
        graph_launch=(useful_mib > 96),
    )
    if useful_mib <= 96:
        plans = [
            plan,
            _make_launch_ref_plan(
                config_id=str(row["config_id"]),
                subprobe="stride_perm",
                ctas=ctas,
                threads=threads,
                warps=warps,
                regs=regs,
            ),
        ]
        extract = "second_grid_standalone_gbps"
    else:
        plans = [plan]
        extract = "first_grid_gbps"

    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": plans,
        "extract": extract,
        "useful_bytes": actual_useful_bytes,
        "scale_note": None,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_dirty_evict_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    dirty_mib = int(params["dirty_mib"])
    read_mib = int(params["read_mib"])
    ctas = int(params["ctas"])
    warps = int(params["warps"])
    threads = warps * 32
    regs = _regs_from_row(row, 18)

    per_iter = ctas * threads * 16
    r_iters = max(1, round((read_mib * MIB) / per_iter))
    r_total = r_iters * per_iter

    buffers: dict[str, dict[str, int]] = {"read": {"base": 0, "bytes": r_total}}
    templates: dict[str, Any] = {
        "read": {
            "threads": threads,
            "regs_per_thread": regs,
            "static_smem": 0,
            "dynamic_smem": 0,
            "roles": [
                {
                    "warps": warps,
                    "program": [
                        {
                            "op": "loop",
                            "count": r_iters,
                            "body": _wrap_read_cg_loop_body(
                                {
                                    "op": "load",
                                    "unit": "lsu",
                                    "buffer": "read",
                                    "bytes": 16,
                                    "lanes": 32,
                                    "address": {
                                        "offset": 0,
                                        "cta": threads * 16,
                                        "warp": 32 * 16,
                                        "lane": 16,
                                        "loop": [per_iter],
                                    },
                                    "after": [],
                                    "token": "val",
                                }
                            ),
                        }
                    ],
                }
            ],
        }
    }
    grids: list[dict[str, Any]] = []
    if dirty_mib > 0:
        d_iters = max(1, round((dirty_mib * MIB) / per_iter))
        d_total = d_iters * per_iter
        d_base = _align_up(r_total)
        buffers["dirty"] = {"base": d_base, "bytes": d_total}
        templates["dirty"] = {
            "threads": threads,
            "regs_per_thread": regs,
            "static_smem": 0,
            "dynamic_smem": 0,
            "roles": [
                {
                    "warps": warps,
                    "program": [
                        {
                            "op": "loop",
                            "count": d_iters,
                            "body": [
                                {
                                    "op": "store",
                                    "unit": "lsu",
                                    "buffer": "dirty",
                                    "bytes": 16,
                                    "lanes": 32,
                                    "address": {
                                        "offset": 0,
                                        "cta": threads * 16,
                                        "warp": 32 * 16,
                                        "lane": 16,
                                        "loop": [per_iter],
                                    },
                                    "after": [],
                                    "token": None,
                                }
                            ],
                        }
                    ],
                }
            ],
        }
        grids.append({"id": "dirty_grid", "stream": 0, "after": [], "template": "dirty", "ctas": ctas})
        grids.append({"id": "read_grid", "stream": 0, "after": [], "template": "read", "ctas": ctas})
        plan = _make_plan(
            labels={
                "config_id": row["config_id"],
                "subprobe": "dirty_evict_contrast",
                "dirty_mib": dirty_mib,
                "read_mib": read_mib,
            },
            buffers=buffers,
            templates=templates,
            grids=grids,
        )
        plans = [
            plan,
            _make_launch_ref_plan(
                config_id=str(row["config_id"]),
                subprobe="dirty_evict_contrast",
                ctas=ctas,
                threads=threads,
                warps=warps,
                regs=regs,
            ),
        ]
        extract = "second_grid_standalone_us"
    else:
        grids.append({"id": "read_grid", "stream": 0, "after": [], "template": "read", "ctas": ctas})
        plan = _make_plan(
            labels={
                "config_id": row["config_id"],
                "subprobe": "dirty_evict_contrast",
                "dirty_mib": dirty_mib,
                "read_mib": read_mib,
            },
            buffers=buffers,
            templates=templates,
            grids=grids,
            graph_launch=True,
        )
        plans = [plan]
        extract = "first_grid_us"

    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": plans,
        "extract": extract,
        "scale_note": None,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_l2_partition_conflict_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    pattern = str(params["pattern"])
    if pattern in ("spread_all", "linear_p0"):
        stride = 128 if pattern == "spread_all" else 16384
    else:
        return _unmirrorable(
            row,
            reason=(
                f"l2_partition_conflict pattern {pattern!r} selects line offsets by filtering "
                "l2_part_xor7/l2_set_xor7 against a runtime cudaMalloc pointer, which cannot "
                "be expressed as an affine stride in andante.sm120.plan.v3"
            ),
        )

    ctas = int(params["ctas"])
    warps = int(params["warps"])
    threads = warps * 32
    regs = _regs_from_row(row, 19)

    r_short, r_long = 2, 6
    n_lines = (r_long - 1) * 8 + (ctas - 1) + (warps - 1) + 31 + 1
    buf_bytes = _align_up(n_lines * stride)

    def make_plan(rounds: int, tag: str) -> dict[str, Any]:
        # Mirror l2_conflict_kernel SASS (0x1e0..0x300): % n_offsets IMAD/ALU chain ->
        # word_offsets[idx] LDG.E.CONSTANT (constant/L1-RO cache, 0 L2 traffic, lsu issue) ->
        # UIADD3/UISETP -> IMAD.WIDE -> buf[word_offsets[idx]] LDG.E.STRONG.GPU (global load) ->
        # IADD3 acc += v + BRA.U, bracketed by timer ops.
        loop_body = [
            {"op": "issue", "unit": "imad", "n": 1, "after": [], "token": "lop_acc"},
            {"op": "issue", "unit": "imad", "n": 1, "after": ["lop_acc"], "token": "add_idx"},
            {"op": "issue", "unit": "imad", "n": 1, "after": ["add_idx"], "token": "imad_hi"},
            {"op": "issue", "unit": "imad", "n": 1, "after": ["imad_hi"], "token": "neg_q"},
            {"op": "issue", "unit": "imad", "n": 1, "after": ["neg_q"], "token": "imad_rem"},
            {"op": "issue", "unit": "imad", "n": 1, "after": ["imad_rem"], "token": "isetp1"},
            {"op": "issue", "unit": "imad", "n": 1, "after": ["isetp1"], "token": "isetp2"},
            {"op": "issue", "unit": "imad", "n": 1, "after": ["isetp2"], "token": "sel_idx"},
            {"op": "issue", "unit": "imad", "n": 1, "after": ["sel_idx"], "token": "imad_off"},
            {"op": "issue", "unit": "lsu", "n": 1, "after": ["imad_off"], "token": "off_val"},
            {"op": "issue", "unit": "uniform", "n": 1, "after": [], "token": "u_inc"},
            {"op": "issue", "unit": "uniform", "n": 1, "after": ["u_inc"], "token": "u_setp"},
            {"op": "issue", "unit": "imad", "n": 1, "after": ["off_val"], "token": "imad_buf"},
            {
                "op": "load",
                "unit": "lsu",
                "buffer": "buf",
                "bytes": 4,
                "lanes": 32,
                "address": {
                    "offset": 0,
                    "cta": stride,
                    "warp": stride,
                    "lane": stride,
                    "loop": [8 * stride],
                },
                "after": ["imad_buf"],
                "token": "val",
            },
            {"op": "issue", "unit": "imad", "n": 1, "after": [], "token": "add_r8"},
            {"op": "issue", "unit": "imad", "n": 1, "after": ["val"], "token": "add_acc"},
            {"op": "issue", "unit": "branch", "n": 1, "after": ["u_setp"], "token": "br_tok"},
            {"op": "wait", "tokens": ["add_r8", "add_acc", "br_tok"]},
        ]
        return _make_plan(
            labels={
                "config_id": row["config_id"],
                "subprobe": "l2_partition_conflict",
                "pattern": pattern,
                "variant": tag,
                "rounds": rounds,
            },
            buffers={"buf": {"base": 0, "bytes": buf_bytes}},
            templates={
                "warmup": {
                    "threads": 32,
                    "regs_per_thread": regs,
                    "static_smem": 0,
                    "dynamic_smem": 0,
                    "roles": [
                        {
                            "warps": 1,
                            "program": [
                                {
                                    "op": "loop",
                                    "count": n_lines,
                                    "body": [
                                        {
                                            "op": "load",
                                            "unit": "lsu",
                                            "buffer": "buf",
                                            "bytes": 4,
                                            "lanes": 32,
                                            "address": {
                                                "offset": 0,
                                                "cta": 0,
                                                "warp": 0,
                                                "lane": 4,
                                                "loop": [stride],
                                            },
                                            "after": [],
                                            "token": None,
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                },
                "conflict": {
                    "threads": threads,
                    "regs_per_thread": regs,
                    "static_smem": 0,
                    "dynamic_smem": 0,
                    "roles": [
                        {
                            "warps": warps,
                            "program": [
                                {"op": "issue", "unit": "timer", "n": 2, "after": [], "token": "t0"},
                                {"op": "loop", "count": rounds, "body": loop_body},
                                {"op": "issue", "unit": "timer", "n": 2, "after": [], "token": "t1"},
                                {"op": "barrier", "id": 0, "warps": warps},
                            ],
                        }
                    ],
                },
            },
            grids=[
                {"id": "warmup_grid", "stream": 0, "after": [], "template": "warmup", "ctas": 1},
                {"id": "conflict_grid", "stream": 0, "after": [], "template": "conflict", "ctas": ctas},
            ],
        )

    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": [make_plan(r_short, "short"), make_plan(r_long, "long")],
        "extract": "diff_cycles",
        "divisor": r_long - r_short,
        "scale_note": None,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_l2_mshr_merge_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    same_sector = params["mode"] == "same_sector"
    warps = int(params["warps"])
    blocks = int(params["blocks"])
    backing_mib = int(params["backing_mib"])
    threads = warps * 32
    regs = _regs_from_row(row, 16)
    buf_bytes = backing_mib * MIB

    def make_plan(rounds: int, tag: str) -> dict[str, Any]:
        return _make_plan(
            labels={
                "config_id": row["config_id"],
                "subprobe": "l2_mshr_merge",
                "mode": params["mode"],
                "variant": tag,
                "rounds": rounds,
            },
            buffers={"buf": {"base": 0, "bytes": buf_bytes}},
            templates={
                "merge": {
                    "threads": threads,
                    "regs_per_thread": regs,
                    "static_smem": 0,
                    "dynamic_smem": 0,
                    "roles": [
                        {
                            "warps": warps,
                            "program": [
                                {
                                    "op": "loop",
                                    "count": rounds,
                                    "body": [
                                        {
                                            "op": "load",
                                            "unit": "lsu",
                                            "buffer": "buf",
                                            "bytes": 4,
                                            "lanes": 32,
                                            "address": {
                                                "offset": 0,
                                                "cta": 0,
                                                "warp": 0 if same_sector else L2_LINE_BYTES,
                                                "lane": 0,
                                                "loop": [32 * L2_LINE_BYTES],
                                            },
                                            "after": [],
                                            "token": "val",
                                        },
                                        {"op": "wait", "tokens": ["val"]},
                                        {"op": "barrier", "id": 0, "warps": warps},
                                    ],
                                }
                            ],
                        }
                    ],
                }
            },
            grids=[{"id": "merge_grid", "stream": 0, "after": [], "template": "merge", "ctas": blocks}],
        )

    r_short, r_long = 8, 32
    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": [make_plan(r_short, "short"), make_plan(r_long, "long")],
        "extract": "diff_cycles",
        "divisor": r_long - r_short,
        "scale_note": None,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_corun_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    mode = str(params["mode"])
    ctas = int(params["ctas"])
    regs = _regs_from_row(row, 32)
    comp_rounds = 4096

    def make_compute_template(comp_warps: int, comp_unit: str) -> dict[str, Any]:
        # corun_ffma_grid_kernel: 64 fma.rn.f32 across 4 accumulators;
        # corun_hmma_grid_kernel: 16 mma.sync.m16n8k16 across 4 accumulators.
        ops_per_round = 16 if comp_unit == "HMMA_BF16" else 64
        model_unit = "tensor_bf16" if comp_unit == "HMMA_BF16" else "fma"
        return {
            "threads": comp_warps * 32,
            "regs_per_thread": regs,
            "static_smem": 0,
            "dynamic_smem": 0,
            "roles": [
                {
                    "warps": comp_warps,
                    "program": [
                        {
                            "op": "loop",
                            "count": comp_rounds,
                            "body": [
                                {
                                    "op": "issue",
                                    "unit": model_unit,
                                    "n": ops_per_round,
                                    "after": [],
                                    "token": None,
                                }
                            ],
                        }
                    ],
                }
            ],
        }

    def make_mem_read_prog(mem_warps: int, total_bytes: int, mem_rounds: int) -> list[dict[str, Any]]:
        mem_threads = mem_warps * 32
        per_iter = ctas * mem_threads * 16
        iters = max(1, round(total_bytes / per_iter))
        loop_coeffs = [per_iter] if mem_rounds == 1 else [0, per_iter]
        inner = [
            {
                "op": "loop",
                "count": iters,
                "body": _wrap_read_cg_loop_body(
                    {
                        "op": "load",
                        "unit": "lsu",
                        "buffer": "src",
                        "bytes": 16,
                        "lanes": 32,
                        "address": {
                            "offset": 0,
                            "cta": mem_threads * 16,
                            "warp": 32 * 16,
                            "lane": 16,
                            "loop": loop_coeffs,
                        },
                        "after": [],
                        "token": "val",
                    }
                ),
            }
        ]
        if mem_rounds == 1:
            return inner
        return [{"op": "loop", "count": mem_rounds, "body": inner}]

    if mode in ("intra_cta_solo_mem", "intra_cta_corun"):
        mem_mib = int(params["mem_mib"])
        mem_warps = int(params["mem_warps"])
        comp_warps = int(params["comp_warps"])
        total_warps = mem_warps + comp_warps
        mem_per_iter = ctas * mem_warps * 32 * 16
        iters = max(1, round((mem_mib * MIB) / mem_per_iter))
        buf_bytes = iters * mem_per_iter
        roles: list[dict[str, Any]] = [
            {"warps": mem_warps, "program": make_mem_read_prog(mem_warps, buf_bytes, 1)}
        ]
        if comp_warps > 0:
            roles.append(
                {
                    "warps": comp_warps,
                    "program": [
                        {
                            "op": "loop",
                            "count": comp_rounds,
                            "body": [
                                {"op": "issue", "unit": "fma", "n": 64, "after": [], "token": None}
                            ],
                        }
                    ],
                }
            )
        plan = _make_plan(
            labels={"config_id": row["config_id"], "subprobe": "corun_compute_memory", "mode": mode},
            buffers={"src": {"base": 0, "bytes": buf_bytes}},
            templates={
                "intra_cta": {
                    "threads": total_warps * 32,
                    "regs_per_thread": regs,
                    "static_smem": 0,
                    "dynamic_smem": 0,
                    "roles": roles,
                }
            },
            grids=[{"id": "intra_grid", "stream": 0, "after": [], "template": "intra_cta", "ctas": ctas}],
        )
        return {
            "config_id": row["config_id"],
            "probe": row.get("probe"),
            "subprobe": row.get("subprobe"),
            "status": "ok",
            "reason": None,
            "unsupported_op": None,
            "plans": [plan],
            "extract": "first_grid_us",
            "scale_note": None,
            "metric": row["metric"],
            "unit": row["unit"],
        }

    warps = int(params["warps"])
    threads = warps * 32
    if mode == "stream_solo_compute":
        comp_unit = str(params["compute_unit"])
        plan = _make_plan(
            labels={"config_id": row["config_id"], "subprobe": "corun_compute_memory", "mode": mode},
            buffers={},
            templates={"comp": make_compute_template(warps, comp_unit)},
            grids=[{"id": "comp_grid", "stream": 0, "after": [], "template": "comp", "ctas": ctas}],
        )
        extract = "first_grid_us"
    else:
        mem_mib = int(params["mem_mib"])
        mem_rounds = 16 if mem_mib == 16 else 1
        per_iter = ctas * threads * 16
        iters = max(1, round((mem_mib * MIB) / per_iter))
        buf_bytes = iters * per_iter
        templates: dict[str, Any] = {
            "mem": {
                "threads": threads,
                "regs_per_thread": regs,
                "static_smem": 0,
                "dynamic_smem": 0,
                "roles": [{"warps": warps, "program": make_mem_read_prog(warps, buf_bytes, mem_rounds)}],
            }
        }
        grids: list[dict[str, Any]] = []
        actual_buf = buf_bytes
        after_warm: list[str] = []
        if mem_mib <= 96:
            w_tmpl, w_grid, actual_buf = _warm_lines_template_and_grid(
                buffer_name="src",
                buf_bytes=buf_bytes,
                regs=regs,
                sector0_only=False,
            )
            templates["warmup"] = w_tmpl
            grids.append(w_grid)
            after_warm = ["warmup_grid"]
            extract = "post_warmup_span_us"
        else:
            extract = "total_us"

        grids.append(
            {
                "id": "mem_grid",
                "stream": 0,
                "after": after_warm,
                "template": "mem",
                "ctas": ctas,
            }
        )
        if mode == "stream_corun":
            comp_unit = str(params["compute_unit"])
            templates["comp"] = make_compute_template(warps, comp_unit)
            grids.append(
                {
                    "id": "comp_grid",
                    "stream": 1,
                    "after": after_warm,
                    "template": "comp",
                    "ctas": ctas,
                }
            )
        plan = _make_plan(
            labels={"config_id": row["config_id"], "subprobe": "corun_compute_memory", "mode": mode},
            buffers={"src": {"base": 0, "bytes": actual_buf}},
            templates=templates,
            grids=grids,
        )

    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": [plan],
        "extract": extract,
        "scale_note": None,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def build_memory_mirror(
    row: Mapping[str, Any],
    profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable mirror descriptor for a memory probe row.

    Reads only untimed configuration fields and compiled attributes
    (``registers``, ``local_bytes``); never reads measured timing fields.
    """
    del profile
    local_bytes = _local_bytes_from_row(row)
    if local_bytes > 0:
        return _unsupported(
            row,
            unsupported_op="local_memory_spill",
            reason=(
                f"kernel spilled local_bytes={local_bytes} to local memory (LDL/STL); "
                "memory.md models only global load/store ops"
            ),
        )

    subprobe = row.get("subprobe")
    if subprobe == "ptr_chase_unloaded":
        return _build_ptr_chase_unloaded_mirror(row)
    if subprobe == "ptr_chase_loaded":
        return _build_ptr_chase_loaded_mirror(row)
    if subprobe == "memcpy_d2d":
        return _unmirrorable(
            row,
            reason=(
                "cudaMemcpyDeviceToDevice is a driver-managed copy operation with no exposed "
                "kernel grid, block geometry, vector width, or register allocation (registers=0)"
            ),
        )
    if subprobe in ("copy_kernel", "copy_geometry"):
        return _build_copy_mirror(row)
    if subprobe == "read_stream":
        return _build_read_stream_mirror(row)
    if subprobe == "store_stream":
        return _build_store_stream_mirror(row)
    if subprobe == "stride_perm":
        return _build_stride_perm_mirror(row)
    if subprobe == "dirty_evict_contrast":
        return _build_dirty_evict_mirror(row)
    if subprobe == "l2_partition_conflict":
        return _build_l2_partition_conflict_mirror(row)
    if subprobe == "l2_mshr_merge":
        return _build_l2_mshr_merge_mirror(row)
    if subprobe == "corun_compute_memory":
        return _build_corun_mirror(row)

    return _unsupported(
        row,
        unsupported_op=str(subprobe),
        reason=f"Unsupported memory subprobe {subprobe!r}",
    )


def predict_mirror(
    mirror: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    engine_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute a memory mirror on the SM120 engine and extract its metric."""
    if mirror["status"] != "ok":
        return {
            "config_id": mirror["config_id"],
            "status": mirror["status"],
            "reason": mirror.get("reason"),
            "unsupported_op": mirror.get("unsupported_op"),
            "predicted": None,
            "predictions": [],
            "runtime_s": 0.0,
        }

    t0 = time.monotonic()
    preds = [
        common.predict(plan, profile, engine_path=engine_path)
        for plan in mirror["plans"]
    ]
    elapsed_s = time.monotonic() - t0

    core_mhz = float(profile["core_mhz"]["value"])
    extract = mirror["extract"]

    if extract == "diff_cycles":
        predicted = (preds[1]["cycles"] - preds[0]["cycles"]) / float(mirror["divisor"])
    elif extract == "diff_gbps":
        dcyc = preds[1]["cycles"] - preds[0]["cycles"]
        predicted = (float(mirror["useful_bytes"]) / float(dcyc)) * core_mhz / 1000.0
    elif extract == "diff_rounds_standalone_gbps":
        dcyc = float(preds[1]["cycles"] - preds[0]["cycles"])
        steady_cyc = dcyc * (float(mirror["rounds"]) / float(mirror["divisor"]))
        total_cyc = steady_cyc + float(preds[2]["grids"][0]["start"])
        predicted = (float(mirror["useful_bytes"]) / total_cyc) * core_mhz / 1000.0
    elif extract == "first_grid_gbps":
        cyc = preds[0]["cycles"]
        predicted = (float(mirror["useful_bytes"]) / float(cyc)) * core_mhz / 1000.0
    elif extract == "second_grid_gbps":
        cyc = preds[0]["grids"][1]["end"] - preds[0]["grids"][0]["end"]
        predicted = (float(mirror["useful_bytes"]) / float(cyc)) * core_mhz / 1000.0
    elif extract == "second_grid_standalone_gbps":
        cyc = (preds[0]["grids"][1]["end"] - preds[0]["grids"][1]["start"]) + preds[1]["grids"][0]["start"]
        predicted = (float(mirror["useful_bytes"]) / float(cyc)) * core_mhz / 1000.0
    elif extract == "first_grid_us":
        predicted = float(preds[0]["cycles"]) / core_mhz
    elif extract == "second_grid_us":
        cyc = preds[0]["grids"][1]["end"] - preds[0]["grids"][0]["end"]
        predicted = float(cyc) / core_mhz
    elif extract == "second_grid_standalone_us":
        cyc = (preds[0]["grids"][1]["end"] - preds[0]["grids"][1]["start"]) + preds[1]["grids"][0]["start"]
        predicted = float(cyc) / core_mhz
    elif extract == "total_us":
        predicted = float(preds[0]["cycles"]) / core_mhz
    elif extract == "post_warmup_span_us":
        warm_end = preds[0]["grids"][0]["end"]
        max_end = max(g["end"] for g in preds[0]["grids"][1:])
        predicted = float(max_end - warm_end) / core_mhz
    else:
        raise ValueError(f"Unknown mirror extraction mode {extract!r}")

    return {
        "config_id": mirror["config_id"],
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "predicted": float(predicted),
        "predictions": preds,
        "runtime_s": elapsed_s,
    }


def _coverage_cli(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--roster",
        type=Path,
        default=common.ROSTER_PATH,
        help="Path to roster.json",
    )
    parser.add_argument(
        "--split",
        choices=("calibration", "held_out", "all"),
        default="calibration",
        help="Roster split to summarize mirror coverage on",
    )
    args = parser.parse_args(argv)
    roster_map, _ = common.load_roster(args.roster)
    summary: dict[str, dict[str, int]] = {}
    for entry in roster_map.values():
        if entry["probe"] != "memory":
            continue
        if args.split != "all" and entry["role"] != args.split:
            continue
        mirror = build_memory_mirror(entry)
        key = f"{entry['probe']}:{entry['subprobe']}"
        bucket = summary.setdefault(key, {"ok": 0, "unmirrorable": 0, "unsupported": 0})
        bucket[mirror["status"]] = bucket.get(mirror["status"], 0) + 1
    print(json.dumps({"split": args.split, "coverage": summary}, indent=2))


if __name__ == "__main__":
    _coverage_cli()

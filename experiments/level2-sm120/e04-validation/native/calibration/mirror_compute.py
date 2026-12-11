"""Mirror execution-plan generators for SM120 compute, launch, and barrier probes.

Each mirror emits an ``andante.sm120.plan.v3`` reproducing the probe kernel's
grid geometry, block size, compiled register allocation (``numRegs``), shared-memory
reservation, interval timing boundary (``interval.graph_launch``), and SASS-level
instruction structure from ``probe_units.cu`` and ``probe_launch.cu`` without
reading any measured timing values:
- Loop control (``UIADD3``/``UISETP`` on ``uniform`` and ``BRA.U`` back edge on
  ``branch``) inside `#pragma unroll 1` loops.
- Uniform-datapath ``UFFMA`` hoisting in ``mixed_pairs`` interleaving loops and
  shared-memory synchronization + per-iteration branch/reconvergence structure in
  ``mixed_pairs`` ``split_warps``.
- Timer reads (``CS2R``/``S2R`` on ``timer``) and real 1-lane 4-byte partial-sector
  ``store`` in ``cta_dispatch``.

Mechanisms that ``andante.sm120.plan.v3`` / ``andante.sm120.engine-output.v2``
cannot express (per-warp ``clock64()`` timers in ``arbitration``, clock ratio
probes, ``cvt.rn.bf16x2.f32`` forwarding in ``lat_HMMA_BF16_op``) are reported as
``unsupported``, and spilled kernels (``local_bytes > 0``, e.g.
``tput_HMMA_BF16_w48_c8``) are reported as ``unmirrorable`` rather than approximated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping

_CAL_DIR = Path(__file__).resolve().parent
if str(_CAL_DIR) not in sys.path:
    sys.path.insert(0, str(_CAL_DIR))

import common  # noqa: E402
from model.sm120.ir.plan import BUFFER_ALIGN, PLAN_SCHEMA  # noqa: E402

EXPECTED_SMS = 170
SMEM_RESERVE_1CTA = 52 * 1024
SMEM_RESERVE_2CTA = 40 * 1024
MIXED_PAIRS_STATIC_SMEM = 1280  # __shared__ volatile U32 s_enter[32], s_exit[32] + padding

PROBE_TO_MODEL_UNIT: dict[str, str] = {
    "FFMA": "fma",
    "IMAD": "imad",
    "MUFU_SIN": "sfu",
    "MUFU_EX2": "sfu",
    "HMMA_BF16": "tensor_bf16",
    "HMMA_BF16_acc": "tensor_bf16",
    "MMA_FP8": "tensor_fp8",
    "MMA_FP8_acc": "tensor_fp8",
}

MIX_PAIR_SECOND_UNIT: dict[str, str] = {
    "FFMA_HMMA_BF16": "tensor_bf16",
    "FFMA_MUFU_SIN": "sfu",
    "FFMA_IMAD": "imad",
}


def _align_up(value: int, align: int = BUFFER_ALIGN) -> int:
    return ((value + align - 1) // align) * align


def _make_plan(
    *,
    labels: Mapping[str, Any],
    graph_launch: bool,
    buffers: Mapping[str, dict[str, int]] | None = None,
    templates: Mapping[str, Any],
    grids: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema": PLAN_SCHEMA,
        "labels": dict(labels),
        "interval": {"graph_launch": bool(graph_launch)},
        "buffers": {k: dict(v) for k, v in (buffers or {}).items()},
        "templates": dict(templates),
        "grids": grids,
    }


def _rejected_mirror(
    row: Mapping[str, Any],
    *,
    status: str,
    reason: str,
    unsupported_op: str | None = None,
) -> dict[str, Any]:
    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": status,
        "reason": reason,
        "unsupported_op": unsupported_op,
        "plans": [],
        "metric": row["metric"],
        "unit": row["unit"],
    }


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


def _append_unit_step(
    body: list[dict[str, Any]],
    *,
    probe_unit: str,
    prev_tok: str | None,
    idx: int,
    prefix: str,
) -> tuple[str, int]:
    """Emit one instruction step matching compiled SASS for ``probe_unit``."""
    if probe_unit == "MUFU_SIN":
        # sin.approx.f32 compiles to FMUL.RZ (1/2pi, on fma) followed by MUFU.SIN (sfu).
        t_mul = f"{prefix}_{idx}"
        idx += 1
        after = [prev_tok] if prev_tok is not None else []
        body.append({"op": "issue", "unit": "fma", "n": 1, "after": after, "token": t_mul})
        t_sin = f"{prefix}_{idx}"
        idx += 1
        body.append({"op": "issue", "unit": "sfu", "n": 1, "after": [t_mul], "token": t_sin})
        return t_sin, idx

    if probe_unit == "MUFU_EX2":
        # probe_units.cu: ex2.approx.f32 (MUFU.EX2 on sfu) then mul.rn.f32 (FMUL on fma).
        t_ex2 = f"{prefix}_{idx}"
        idx += 1
        after = [prev_tok] if prev_tok is not None else []
        body.append({"op": "issue", "unit": "sfu", "n": 1, "after": after, "token": t_ex2})
        t_mul = f"{prefix}_{idx}"
        idx += 1
        body.append({"op": "issue", "unit": "fma", "n": 1, "after": [t_ex2], "token": t_mul})
        return t_mul, idx

    model_unit = PROBE_TO_MODEL_UNIT[probe_unit]
    tok = f"{prefix}_{idx}"
    idx += 1
    after = [prev_tok] if prev_tok is not None else []
    body.append({"op": "issue", "unit": model_unit, "n": 1, "after": after, "token": tok})
    return tok, idx


def _wrap_loop_program(outer_count: int, body: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Wrap loop body with entry/exit timer reads matching SASS clock64()/globaltimer."""
    return [
        {"op": "issue", "unit": "timer", "n": 2, "after": [], "token": "timer_pre"},
        {"op": "loop", "count": outer_count, "body": body},
        {"op": "issue", "unit": "timer", "n": 2, "after": [], "token": "timer_post"},
    ]


def _append_loop_control_ops(
    body: list[dict[str, Any]],
    *,
    wait_tokens: list[str],
    emit_uniform: bool = True,
) -> None:
    """Append loop-back uniform/branch control ops at end when emitting in-loop ctrl."""
    if emit_uniform:
        body.append({"op": "issue", "unit": "uniform", "n": 1, "after": [], "token": "u_inc"})
        body.append(
            {"op": "issue", "unit": "uniform", "n": 1, "after": ["u_inc"], "token": "u_setp"}
        )
        br_after = ["u_setp"]
    else:
        br_after = []
    body.append({"op": "issue", "unit": "branch", "n": 1, "after": br_after, "token": "br_tok"})
    body.append({"op": "wait", "tokens": list(wait_tokens) + ["br_tok"]})


def _build_dep_latency_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    probe_unit = params["unit"]
    if probe_unit == "HMMA_BF16_op":
        return _rejected_mirror(
            row,
            status="unsupported",
            unsupported_op="cvt.rn.bf16x2.f32",
            reason=(
                "lat_HMMA_BF16_op chains cvt.rn.bf16x2.f32 (F2FP) into operand A of mma.sync; "
                "engine.md supports only one scalar latency per unit and no independent cvt "
                "unit is calibrated in roster.json"
            ),
        )
    if probe_unit not in PROBE_TO_MODEL_UNIT:
        return _rejected_mirror(
            row,
            status="unsupported",
            unsupported_op=probe_unit,
            reason=f"Unknown compute unit {probe_unit!r} in dep_latency",
        )

    blocks = int(params["blocks"])
    warps = int(params["warps"])
    threads = warps * 32
    regs = _regs_from_row(row, 20)
    unroll = 64

    def make_plan(outer_count: int, tag: str) -> dict[str, Any]:
        body: list[dict[str, Any]] = []
        prev: str | None = None
        idx = 0
        for step_i in range(unroll):
            prev, idx = _append_unit_step(
                body,
                probe_unit=probe_unit,
                prev_tok=prev,
                idx=idx,
                prefix="dep",
            )
            # In SASS (probe_units.sass dep_latency_kernel), UIADD3/UISETP execute early.
            if step_i == 0:
                body.append(
                    {"op": "issue", "unit": "uniform", "n": 1, "after": [], "token": "u_inc"}
                )
            elif step_i == 1:
                body.append(
                    {
                        "op": "issue",
                        "unit": "uniform",
                        "n": 1,
                        "after": ["u_inc"],
                        "token": "u_setp",
                    }
                )
        assert prev is not None
        body.append({"op": "issue", "unit": "branch", "n": 1, "after": ["u_setp"], "token": "br_tok"})
        body.append({"op": "wait", "tokens": [prev, "br_tok"]})
        return _make_plan(
            labels={
                "config_id": row["config_id"],
                "subprobe": "dep_latency",
                "variant": tag,
                "outer_count": outer_count,
                "unroll": unroll,
            },
            graph_launch=False,
            templates={
                "dep_chain": {
                    "threads": threads,
                    "regs_per_thread": regs,
                    "static_smem": 0,
                    "dynamic_smem": 0,
                    "roles": [
                        {
                            "warps": warps,
                            "program": _wrap_loop_program(outer_count, body),
                        }
                    ],
                }
            },
            grids=[
                {
                    "id": "dep_grid",
                    "stream": 0,
                    "after": [],
                    "template": "dep_chain",
                    "ctas": blocks,
                }
            ],
        )

    short_outer = 1
    long_outer = 2
    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": [make_plan(short_outer, "short"), make_plan(long_outer, "long")],
        "extract": "diff_cycles",
        "divisor": unroll * (long_outer - short_outer),
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_indep_throughput_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    probe_unit = params["unit"]
    if probe_unit not in PROBE_TO_MODEL_UNIT:
        return _rejected_mirror(
            row,
            status="unsupported",
            unsupported_op=probe_unit,
            reason=f"Unknown compute unit {probe_unit!r} in indep_throughput",
        )

    blocks = int(params["blocks"])
    ctas_per_sm = int(params["ctas_per_sm"])
    warps_per_sm = int(params["warps_per_sm"])
    chains = int(params["chains"])
    warps_per_cta = warps_per_sm // ctas_per_sm
    threads = warps_per_cta * 32
    dynamic_smem = SMEM_RESERVE_2CTA if ctas_per_sm == 2 else SMEM_RESERVE_1CTA
    static_smem = 16  # __shared__ U64 s_ns0, s_c0 in indep_tput_body
    regs = _regs_from_row(row, 24)

    # Match SASS placement of UIADD3 and UISETP inside the 32-op unrolled body.
    if probe_unit == "FFMA" and chains >= 4:
        ui_step, us_step = 16, 20
    elif probe_unit == "MUFU_SIN" and chains >= 4:
        ui_step, us_step = 4, 4
    else:
        ui_step, us_step = 1, 2

    def make_plan(outer_count: int, tag: str) -> dict[str, Any]:
        body: list[dict[str, Any]] = []
        last_tok: list[str | None] = [None] * chains
        idx = 0
        step_num = 0
        for _ in range(4):
            for i in range(8):
                ch = i % chains
                tok, idx = _append_unit_step(
                    body,
                    probe_unit=probe_unit,
                    prev_tok=last_tok[ch],
                    idx=idx,
                    prefix="ind",
                )
                last_tok[ch] = tok
                step_num += 1
                if step_num == ui_step:
                    body.append(
                        {"op": "issue", "unit": "uniform", "n": 1, "after": [], "token": "u_inc"}
                    )
                if step_num == us_step:
                    body.append(
                        {
                            "op": "issue",
                            "unit": "uniform",
                            "n": 1,
                            "after": ["u_inc"],
                            "token": "u_setp",
                        }
                    )
        waits = [t for t in last_tok if t is not None]
        body.append({"op": "issue", "unit": "branch", "n": 1, "after": ["u_setp"], "token": "br_tok"})
        body.append({"op": "wait", "tokens": waits + ["br_tok"]})
        return _make_plan(
            labels={
                "config_id": row["config_id"],
                "subprobe": "indep_throughput",
                "variant": tag,
                "outer_count": outer_count,
                "chains": chains,
            },
            graph_launch=False,
            templates={
                "indep_tput": {
                    "threads": threads,
                    "regs_per_thread": regs,
                    "static_smem": static_smem,
                    "dynamic_smem": dynamic_smem,
                    "roles": [
                        {
                            "warps": warps_per_cta,
                            "program": _wrap_loop_program(outer_count, body),
                        }
                    ],
                }
            },
            grids=[
                {
                    "id": "tput_grid",
                    "stream": 0,
                    "after": [],
                    "template": "indep_tput",
                    "ctas": blocks,
                }
            ],
        )

    is_tensor = probe_unit in ("HMMA_BF16", "MMA_FP8")
    short_outer = 1 if is_tensor else 2
    long_outer = 2 if is_tensor else 4
    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": [make_plan(short_outer, "short"), make_plan(long_outer, "long")],
        "extract": "diff_cycles",
        "divisor": 4 * (long_outer - short_outer),
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_mixed_interleave_1_1_body(pair: str) -> list[dict[str, Any]]:
    """Mirror SASS of mixed_pair_kernel<PAIR, MODE_INTERLEAVE_1_1> (16 UFFMA + 16 unit2)."""
    unit2 = MIX_PAIR_SECOND_UNIT[pair]
    body: list[dict[str, Any]] = []
    u_chains: list[str | None] = [None] * 4
    s_chains: list[str | None] = [None] * 4
    idx = 0
    for _ in range(4):
        for k in range(4):
            if pair == "FFMA_MUFU_SIN":
                ft = f"fm_{idx}"
                after_f = [s_chains[k]] if s_chains[k] is not None else []
                body.append({"op": "issue", "unit": "fma", "n": 1, "after": after_f, "token": ft})
                s_chains[k] = ft

            ut = f"uf_{idx}"
            after_u = [u_chains[k]] if u_chains[k] is not None else []
            body.append({"op": "issue", "unit": "uniform", "n": 1, "after": after_u, "token": ut})
            u_chains[k] = ut

            st = f"op2_{idx}"
            after_s = [s_chains[k]] if s_chains[k] is not None else []
            body.append({"op": "issue", "unit": unit2, "n": 1, "after": after_s, "token": st})
            s_chains[k] = st

            idx += 1
            if idx == 4:
                body.append(
                    {"op": "issue", "unit": "uniform", "n": 1, "after": [], "token": "u_inc"}
                )
            elif idx == 6:
                body.append(
                    {"op": "issue", "unit": "uniform", "n": 1, "after": ["u_inc"], "token": "u_setp"}
                )
    waits = [t for t in u_chains + s_chains if t is not None]
    body.append({"op": "issue", "unit": "branch", "n": 1, "after": ["u_setp"], "token": "br_tok"})
    body.append({"op": "wait", "tokens": waits + ["br_tok"]})
    return body


def _build_mixed_interleave_4_1_body(pair: str) -> list[dict[str, Any]]:
    """Mirror SASS of mixed_pair_kernel<PAIR, MODE_INTERLEAVE_4_1> (32 UFFMA + 8 unit2)."""
    unit2 = MIX_PAIR_SECOND_UNIT[pair]
    body: list[dict[str, Any]] = []
    u_chains: list[str | None] = [None] * 4
    s_chains: list[str | None] = [None, None]
    u_idx = 0

    def emit_uffma(ch: int) -> None:
        nonlocal u_idx
        tok = f"uf_{u_idx}"
        u_idx += 1
        after = [u_chains[ch]] if u_chains[ch] is not None else []
        body.append({"op": "issue", "unit": "uniform", "n": 1, "after": after, "token": tok})
        u_chains[ch] = tok

    if pair == "FFMA_MUFU_SIN":
        # Match compiled SASS scheduling (FMUL.RZ hoisted ahead of UFFMA before MUFU.SIN).
        m_step = [0, 0]

        def emit_fmul(ch: int) -> None:
            tok = f"fm_{ch}_{m_step[ch]}"
            after = [s_chains[ch]] if s_chains[ch] is not None else []
            body.append({"op": "issue", "unit": "fma", "n": 1, "after": after, "token": tok})
            s_chains[ch] = tok

        def emit_mufu(ch: int) -> None:
            tok = f"ms_{ch}_{m_step[ch]}"
            m_step[ch] += 1
            after = [s_chains[ch]] if s_chains[ch] is not None else []
            body.append({"op": "issue", "unit": "sfu", "n": 1, "after": after, "token": tok})
            s_chains[ch] = tok

        emit_fmul(0)
        emit_fmul(1)
        emit_uffma(0)
        emit_uffma(1)
        emit_mufu(0)
        for ch in (2, 3, 0, 1, 2, 3):
            emit_uffma(ch)
        emit_mufu(1)
        emit_uffma(0)
        emit_uffma(1)
        body.append({"op": "issue", "unit": "uniform", "n": 1, "after": [], "token": "u_inc"})
        for ch in (2, 3, 0, 1):
            emit_uffma(ch)
        body.append({"op": "issue", "unit": "uniform", "n": 1, "after": ["u_inc"], "token": "u_setp"})
        emit_fmul(0)
        for ch in (2, 3, 0):
            emit_uffma(ch)
        emit_mufu(0)
        for ch in (1, 2, 3):
            emit_uffma(ch)
        emit_fmul(1)
        for ch in (0, 1, 2, 3):
            emit_uffma(ch)
        emit_mufu(1)
        for ch in (0, 1, 2, 3):
            emit_uffma(ch)
        for ch in (0, 1, 0, 1):
            emit_fmul(ch)
            emit_mufu(ch)
    else:
        pair_idx = 0
        for _ in range(4):
            for k in range(2):
                for j in range(4):
                    emit_uffma(j)
                tok = f"op2_{pair_idx}"
                after = [s_chains[k]] if s_chains[k] is not None else []
                body.append({"op": "issue", "unit": unit2, "n": 1, "after": after, "token": tok})
                s_chains[k] = tok
                pair_idx += 1
                if pair_idx == 2:
                    body.append(
                        {"op": "issue", "unit": "uniform", "n": 1, "after": [], "token": "u_inc"}
                    )
                elif pair_idx == 3:
                    body.append(
                        {
                            "op": "issue",
                            "unit": "uniform",
                            "n": 1,
                            "after": ["u_inc"],
                            "token": "u_setp",
                        }
                    )

    waits = [t for t in u_chains + s_chains if t is not None]
    body.append({"op": "issue", "unit": "branch", "n": 1, "after": ["u_setp"], "token": "br_tok"})
    body.append({"op": "wait", "tokens": waits + ["br_tok"]})
    return body


def _build_split_warps_role_program(
    pair: str,
    *,
    is_second: bool,
    outer_count: int,
) -> list[dict[str, Any]]:
    """Mirror SASS of mixed_pair_kernel<PAIR, MODE_SPLIT_WARPS>.

    Because the if/else warp split sits inside the unrolled ``u_it < 4`` loop,
    ptxas emits per-``u_it`` branch/reconvergence blocks (BSSY/BRA/BSYNC or
    WARPSYNC.ALL/BRA) around each 8-op compute segment, plus loop control.
    """
    unit2 = MIX_PAIR_SECOND_UNIT[pair]
    body: list[dict[str, Any]] = []
    op_idx = 0
    for u_it in range(4):
        b1 = f"br_enter_{u_it}"
        b2 = f"br_exit_{u_it}"
        body.append({"op": "issue", "unit": "branch", "n": 1, "after": [], "token": b1})
        body.append({"op": "issue", "unit": "branch", "n": 1, "after": [b1], "token": b2})
        chains: list[str | None] = [None] * 4
        for i in range(8):
            ch = i % 4
            after = [chains[ch]] if chains[ch] is not None else [b2]
            if not is_second:
                tok = f"sp_f_{op_idx}"
                body.append({"op": "issue", "unit": "fma", "n": 1, "after": after, "token": tok})
                chains[ch] = tok
            elif unit2 == "sfu":
                t_mul = f"sp_fm_{op_idx}"
                t_sin = f"sp_ms_{op_idx}"
                body.append({"op": "issue", "unit": "fma", "n": 1, "after": after, "token": t_mul})
                body.append({"op": "issue", "unit": "sfu", "n": 1, "after": [t_mul], "token": t_sin})
                chains[ch] = t_sin
            else:
                tok = f"sp_2_{op_idx}"
                body.append({"op": "issue", "unit": unit2, "n": 1, "after": after, "token": tok})
                chains[ch] = tok
            op_idx += 1
        body.append({"op": "wait", "tokens": [t for t in chains if t is not None]})
    _append_loop_control_ops(body, wait_tokens=[], emit_uniform=True)
    return _wrap_loop_program(outer_count, body)


def _build_mixed_pairs_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    pair = params["pair"]
    mode = params["mode"]
    if pair not in MIX_PAIR_SECOND_UNIT:
        return _rejected_mirror(
            row,
            status="unsupported",
            unsupported_op=pair,
            reason=f"Unknown mixed_pairs pair {pair!r}",
        )
    blocks = int(params["blocks"])
    warps = int(params["warps_per_sm"])
    threads = warps * 32
    regs = _regs_from_row(row, 36)

    def make_plan(outer_count: int, tag: str) -> dict[str, Any]:
        if mode == "interleave_1_1":
            roles = [
                {
                    "warps": warps,
                    "program": _wrap_loop_program(
                        outer_count, _build_mixed_interleave_1_1_body(pair)
                    ),
                }
            ]
        elif mode == "interleave_4_1":
            roles = [
                {
                    "warps": warps,
                    "program": _wrap_loop_program(
                        outer_count, _build_mixed_interleave_4_1_body(pair)
                    ),
                }
            ]
        elif mode == "split_warps":
            roles = []
            if warps <= 4:
                for w in range(warps):
                    roles.append(
                        {
                            "warps": 1,
                            "program": _build_split_warps_role_program(
                                pair, is_second=((w & 1) != 0), outer_count=outer_count
                            ),
                        }
                    )
            else:
                for w in range(0, warps, 4):
                    group_warps = min(4, warps - w)
                    roles.append(
                        {
                            "warps": group_warps,
                            "program": _build_split_warps_role_program(
                                pair, is_second=(((w // 4) & 1) != 0), outer_count=outer_count
                            ),
                        }
                    )
        else:
            raise ValueError(f"Unsupported mixed_pairs mode {mode!r}")

        return _make_plan(
            labels={
                "config_id": row["config_id"],
                "subprobe": "mixed_pairs",
                "pair": pair,
                "mode": mode,
                "variant": tag,
                "outer_count": outer_count,
            },
            graph_launch=False,
            templates={
                "mixed_cta": {
                    "threads": threads,
                    "regs_per_thread": regs,
                    "static_smem": MIXED_PAIRS_STATIC_SMEM,
                    "dynamic_smem": SMEM_RESERVE_1CTA,
                    "roles": roles,
                }
            },
            grids=[
                {
                    "id": "mixed_grid",
                    "stream": 0,
                    "after": [],
                    "template": "mixed_cta",
                    "ctas": blocks,
                }
            ],
        )

    is_tensor = pair == "FFMA_HMMA_BF16"
    short_outer = 1 if is_tensor else 2
    long_outer = 2 if is_tensor else 4
    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": [make_plan(short_outer, "short"), make_plan(long_outer, "long")],
        "extract": "diff_cycles",
        "divisor": 4 * (long_outer - short_outer),
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_arbitration_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    return _rejected_mirror(
        row,
        status="unsupported",
        unsupported_op="per_warp_clock64",
        reason=(
            "arbitration metric slow_to_fast_warp_ratio requires per-warp clock64() "
            "start/end cycle records (warp_rec[warp_gid]); andante.sm120.engine-output.v2 "
            "(engine.md) reports only aggregate grid/device cycles and template-summed stalls"
        ),
    )


def _build_grid_graph_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    ctas = int(params["ctas"])
    threads = int(params["threads"])
    chain_len = int(params["chain_len"])
    regs = _regs_from_row(row, 4)
    warps = (threads + 31) // 32

    plan = _make_plan(
        labels={"config_id": row["config_id"], "subprobe": "grid_graph"},
        graph_launch=True,
        templates={
            "empty_cta": {
                "threads": threads,
                "regs_per_thread": regs,
                "static_smem": 0,
                "dynamic_smem": 0,
                "roles": [{"warps": warps, "program": []}],
            }
        },
        grids=[
            {
                "id": f"node_{i}",
                "stream": 0,
                "after": [],
                "template": "empty_cta",
                "ctas": ctas,
            }
            for i in range(chain_len)
        ],
    )
    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": [plan],
        "extract": "microseconds",
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_cta_dispatch_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    ctas = int(params["ctas"])
    threads = int(params["threads"])
    regs = _regs_from_row(row, 18)
    warps = (threads + 31) // 32
    replay = 16  # kReplay = 16 in probe_launch.cu line 132

    # Mirror dispatch_stamp_kernel: threadIdx.x==0 in warp 0 reads c0/ns0/smid, issues
    # marker[blockIdx.x] = blockIdx.x + 1u (1-lane 4-byte store), reads c1/ns1.
    role0_program = [
        {"op": "issue", "unit": "timer", "n": 1, "after": [], "token": "t_c0"},
        {"op": "issue", "unit": "timer", "n": 1, "after": ["t_c0"], "token": "t_ns0"},
        {"op": "issue", "unit": "timer", "n": 1, "after": ["t_ns0"], "token": "t_sm"},
        {
            "op": "store",
            "unit": "lsu",
            "buffer": "marker",
            "bytes": 4,
            "lanes": 1,
            "address": {"offset": 0, "cta": 4, "warp": 0, "lane": 0, "loop": []},
            "after": ["t_sm"],
            "token": "st_marker",
        },
        {"op": "issue", "unit": "timer", "n": 1, "after": ["t_sm"], "token": "t_c1"},
        {"op": "issue", "unit": "timer", "n": 1, "after": ["t_c1"], "token": "t_ns1"},
        {"op": "wait", "tokens": ["st_marker", "t_ns1"]},
    ]
    roles = [{"warps": 1, "program": role0_program}]
    if warps > 1:
        roles.append({"warps": warps - 1, "program": []})

    marker_bytes = _align_up(max(BUFFER_ALIGN, ctas * 4), BUFFER_ALIGN)
    plan = _make_plan(
        labels={
            "config_id": row["config_id"],
            "subprobe": "cta_dispatch",
            "replay": replay,
        },
        graph_launch=True,
        buffers={"marker": {"base": 0, "bytes": marker_bytes}},
        templates={
            "dispatch_cta": {
                "threads": threads,
                "regs_per_thread": regs,
                "static_smem": 0,
                "dynamic_smem": 0,
                "roles": roles,
            }
        },
        grids=[
            {
                "id": f"replay_{i}",
                "stream": 0,
                "after": [],
                "template": "dispatch_cta",
                "ctas": ctas,
            }
            for i in range(replay)
        ],
    )
    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": [plan],
        "extract": "microseconds_div_replay",
        "replay": replay,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def _build_barrier_release_mirror(row: Mapping[str, Any]) -> dict[str, Any]:
    params = row["params"]
    blocks = int(params["blocks"])
    warps = int(params["warps"])
    threads = warps * 32
    ctas_per_sm = 2 if blocks > EXPECTED_SMS else 1
    dynamic_smem = SMEM_RESERVE_2CTA if ctas_per_sm == 2 else SMEM_RESERVE_1CTA
    regs = _regs_from_row(row, 14)

    def make_plan(joins: int, tag: str) -> dict[str, Any]:
        unroll = 32
        groups = max(1, joins // unroll)
        body: list[dict[str, Any]] = []
        for j in range(unroll):
            body.append({"op": "barrier", "id": 0, "warps": warps})
            if j == 15:
                body.append(
                    {"op": "issue", "unit": "uniform", "n": 1, "after": [], "token": "u_inc"}
                )
            elif j == 19:
                body.append(
                    {
                        "op": "issue",
                        "unit": "uniform",
                        "n": 1,
                        "after": ["u_inc"],
                        "token": "u_setp",
                    }
                )
        body.append({"op": "issue", "unit": "branch", "n": 1, "after": ["u_setp"], "token": "br_tok"})
        body.append({"op": "wait", "tokens": ["br_tok"]})
        return _make_plan(
            labels={
                "config_id": row["config_id"],
                "subprobe": "barrier_release",
                "variant": tag,
                "joins": groups * unroll,
            },
            graph_launch=False,
            templates={
                "barrier_cta": {
                    "threads": threads,
                    "regs_per_thread": regs,
                    "static_smem": 0,
                    "dynamic_smem": dynamic_smem,
                    "roles": [
                        {
                            "warps": warps,
                            "program": _wrap_loop_program(groups, body),
                        }
                    ],
                }
            },
            grids=[
                {
                    "id": "barrier_grid",
                    "stream": 0,
                    "after": [],
                    "template": "barrier_cta",
                    "ctas": blocks,
                }
            ],
        )

    joins_short = 64
    joins_long = 128
    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "status": "ok",
        "reason": None,
        "unsupported_op": None,
        "plans": [make_plan(joins_short, "short"), make_plan(joins_long, "long")],
        "extract": "diff_cycles",
        "divisor": joins_long - joins_short,
        "metric": row["metric"],
        "unit": row["unit"],
    }


def build_compute_mirror(
    row: Mapping[str, Any],
    profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable v3 mirror descriptor for a compute/launch/barrier probe.

    Reads only untimed configuration fields and compiled attributes
    (``registers``, ``local_bytes``); never accesses measured values.
    """
    del profile
    probe = row.get("probe")
    subprobe = row.get("subprobe")

    if probe == "clock":
        return _rejected_mirror(
            row,
            status="unsupported",
            unsupported_op="clock64_globaltimer_ratio",
            reason=(
                "clock probes measure sustained SM frequency (MHz) directly via hardware "
                "clock64()/%globaltimer ratio, not execution plan cycles"
            ),
        )

    local_bytes = _local_bytes_from_row(row)
    if local_bytes > 0:
        return _rejected_mirror(
            row,
            status="unmirrorable",
            unsupported_op="local_memory_spill",
            reason=(
                f"kernel spilled local_bytes={local_bytes} to local memory (LDL/STL); "
                "excluded as unmirrorable (local memory traffic is outside engine.md/memory.md)"
            ),
        )

    if subprobe == "dep_latency":
        return _build_dep_latency_mirror(row)
    if subprobe == "indep_throughput":
        return _build_indep_throughput_mirror(row)
    if subprobe == "mixed_pairs":
        return _build_mixed_pairs_mirror(row)
    if subprobe == "arbitration":
        return _build_arbitration_mirror(row)
    if subprobe == "grid_graph":
        return _build_grid_graph_mirror(row)
    if subprobe == "cta_dispatch":
        return _build_cta_dispatch_mirror(row)
    if subprobe == "barrier_release":
        return _build_barrier_release_mirror(row)

    return _rejected_mirror(
        row,
        status="unsupported",
        unsupported_op=str(subprobe),
        reason=f"Unsupported compute/launch subprobe {subprobe!r}",
    )


def predict_mirror(
    mirror: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    engine_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute a compute/launch/barrier mirror on the SM120 engine and extract its metric."""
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

    extract = mirror["extract"]
    if extract == "diff_cycles":
        c_short = preds[0]["cycles"]
        c_long = preds[1]["cycles"]
        predicted = (c_long - c_short) / float(mirror["divisor"])
    elif extract == "microseconds":
        predicted = float(preds[0]["microseconds"])
    elif extract == "microseconds_div_replay":
        predicted = float(preds[0]["microseconds"]) / float(mirror["replay"])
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
        if entry["probe"] not in ("clock", "units", "launch"):
            continue
        if args.split != "all" and entry["role"] != args.split:
            continue
        mirror = build_compute_mirror(entry)
        key = f"{entry['probe']}:{entry['subprobe']}"
        bucket = summary.setdefault(
            key, {"ok": 0, "unsupported": 0, "unmirrorable": 0}
        )
        bucket[mirror["status"]] = bucket.get(mirror["status"], 0) + 1
    print(json.dumps({"split": args.split, "coverage": summary}, indent=2))


if __name__ == "__main__":
    _coverage_cli()

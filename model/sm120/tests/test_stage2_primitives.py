"""Stage 2 primitive tests: dynamic loop/lanes, binary arrays, divmod gather, cp_async and CTA panels."""

from __future__ import annotations

import copy
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from typing import Any

from ..ir.lower import LowerError, lower, parse_lowered as ir_parse_lowered, read_lowered
from ..ir.plan import PlanError, load_plan, validate_plan
from ..predict import predict_plan as run_predict
from .engine_fixtures import (
    _memory,
    _output,
    _stalls,
    make_buffer,
    make_grid,
    make_profile,
    make_role,
    op_barrier,
    op_issue,
    op_wait,
)
from .reference_engine import (
    EngineError,
    main as ref_main,
    occupancy as ref_occupancy,
    parse_lowered,
    run as ref_run,
    run_lowered,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_DIR = REPO_ROOT / "model" / "sm120" / "runtime"
BUILD_SCRIPT = RUNTIME_DIR / "build.sh"
ENGINE_BIN = RUNTIME_DIR / "build" / "sm120-engine"

_CPP_BUILT: bool | None = None
_CPP_SKIP_REASON: str | None = None


_LOWERED_PROFILE_KEYS = (
    "core_mhz",
    "sms",
    "partitions_per_sm",
    "warp_size",
    "max_threads_per_block",
    "max_blocks_per_sm",
    "max_warps_per_sm",
    "regs_per_sm",
    "max_regs_per_thread",
    "reg_alloc_unit",
    "smem_per_sm",
    "smem_per_block_optin",
    "smem_reserved_per_block",
    "smem_alloc_unit",
    "barriers_per_cta",
    "grid_launch_cycles",
    "cta_launch_cycles",
    "cta_dispatch_q16",
    "issue_per_partition",
    "barrier_release_cycles",
    "arbitration",
    "barrier_cycles_per_warp",
    "graph_launch_cycles",
)

_LOWERED_MEMORY_KEYS = (
    "l2_mhz",
    "l2_partitions",
    "l2_sets",
    "l2_ways",
    "l2_mshrs",
    "l2_merge_limit",
    "l2_lookup_queue",
    "l2_hash",
    "dram_channels",
    "rop_cycles",
    "return_cycles",
    "dram_latency_q16",
    "dram_service_q16",
    "sm_sector_q16",
    "sm_line_q16",
    "sm_queue_sectors",
    "l2_writeback_entries",
    "dram_banks",
    "dram_row_bytes",
    "dram_row_miss_q16",
    "dram_row_window",
)


def _has_cpp_compiler() -> bool:
    for compiler in ("c++", "g++", "clang++"):
        if shutil.which(compiler) is not None:
            return True
    return False


def _build_cpp_engine() -> None:
    global _CPP_BUILT, _CPP_SKIP_REASON
    if _CPP_BUILT is not None:
        return
    if not BUILD_SCRIPT.is_file():
        raise RuntimeError(f"Missing C++ build script at {BUILD_SCRIPT}")
    if not _has_cpp_compiler():
        _CPP_BUILT = False
        _CPP_SKIP_REASON = "No C++ compiler available to build sm120-engine"
        return
    proc = subprocess.run(
        ["bash", str(BUILD_SCRIPT)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not ENGINE_BIN.is_file():
        raise RuntimeError(
            f"Failed to build sm120-engine (exit {proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    _CPP_BUILT = True
    _CPP_SKIP_REASON = None


def _require_cpp(test: unittest.TestCase) -> None:
    _build_cpp_engine()
    if not _CPP_BUILT:
        test.skipTest(_CPP_SKIP_REASON or "sm120-engine not built")


def _compact_json(obj: object) -> str:
    return json.dumps(obj, separators=(",", ":"))


def write_array_bin(
    arrays_dir: Path,
    relpath: str,
    dtype: str,
    shape: list[int],
    values: list[int],
) -> dict[str, Any]:
    """Write a little-endian int32/int64 .bin array and return its v4 descriptor."""
    fmt_code = "i" if dtype == "int32" else "q"
    raw = struct.pack(f"<{len(values)}{fmt_code}", *values) if values else b""
    out_path = arrays_dir / relpath
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    return {
        "file": relpath,
        "dtype": dtype,
        "shape": list(shape),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def make_index(
    array: str,
    *,
    offset: int = 0,
    cta: int = 0,
    cta_div: int = 1,
    warp: int = 0,
    lane: int = 0,
    loop: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "array": array,
        "offset": offset,
        "cta": cta,
        "cta_div": cta_div,
        "warp": warp,
        "lane": lane,
        "loop": [] if loop is None else list(loop),
    }


def make_gather(
    *,
    div: int = 1,
    mul_q: int = 0,
    mul_r: int = 0,
    index: dict[str, Any],
) -> dict[str, Any]:
    return {"div": div, "mul_q": mul_q, "mul_r": mul_r, "index": index}


def make_slot(
    *,
    base: int = 0,
    warp: int = 0,
    loop: int = -1,
    offset: int = 0,
    mod: int = 1,
) -> dict[str, Any]:
    return {"base": base, "warp": warp, "loop": loop, "offset": offset, "mod": mod}


def make_address_v4(
    *,
    offset: int = 0,
    cta: int = 0,
    warp: int = 0,
    lane: int = 0,
    loop: list[int] | None = None,
    gather: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "offset": offset,
        "cta": cta,
        "warp": warp,
        "lane": lane,
        "loop": [] if loop is None else list(loop),
        "gather": gather,
    }


def op_loop_v4(count: int | dict[str, Any], body: list[dict[str, Any]]) -> dict[str, Any]:
    return {"op": "loop", "count": count, "body": list(body)}


def op_load_v4(
    *,
    unit: str = "u0",
    buffer: str = "buf",
    bytes: int = 4,
    lanes: int | dict[str, Any] = 1,
    address: dict[str, Any] | None = None,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "load",
        "unit": unit,
        "buffer": buffer,
        "bytes": bytes,
        "lanes": lanes,
        "address": make_address_v4() if address is None else address,
        "after": [] if after is None else list(after),
        "token": token,
    }


def op_store_v4(
    *,
    unit: str = "u0",
    buffer: str = "buf",
    bytes: int = 16,
    lanes: int | dict[str, Any] = 2,
    address: dict[str, Any] | None = None,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "store",
        "unit": unit,
        "buffer": buffer,
        "bytes": bytes,
        "lanes": lanes,
        "address": make_address_v4(lane=16) if address is None else address,
        "after": [] if after is None else list(after),
        "token": token,
    }


def op_cp_async(
    *,
    unit: str = "u0",
    buffer: str = "buf",
    bytes: int = 4,
    lanes: int | dict[str, Any] = 1,
    address: dict[str, Any] | None = None,
    slot: dict[str, Any] | None = None,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "cp_async",
        "unit": unit,
        "buffer": buffer,
        "bytes": bytes,
        "lanes": lanes,
        "address": make_address_v4() if address is None else address,
        "slot": make_slot() if slot is None else slot,
        "after": [] if after is None else list(after),
        "token": token,
    }


def op_panel_acquire(slot: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"op": "panel_acquire", "slot": make_slot() if slot is None else slot}


def op_panel_commit(
    slot: dict[str, Any] | None = None,
    *,
    producers: int = 1,
    readers: int = 1,
) -> dict[str, Any]:
    return {
        "op": "panel_commit",
        "slot": make_slot() if slot is None else slot,
        "producers": producers,
        "readers": readers,
    }


def op_panel_wait(slot: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"op": "panel_wait", "slot": make_slot() if slot is None else slot}


def op_panel_release(slot: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"op": "panel_release", "slot": make_slot() if slot is None else slot}


def make_template_v4(
    *,
    threads: int = 32,
    regs_per_thread: int = 1,
    static_smem: int = 0,
    dynamic_smem: int = 0,
    panel_slots: int = 0,
    roles: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "threads": threads,
        "regs_per_thread": regs_per_thread,
        "static_smem": static_smem,
        "dynamic_smem": dynamic_smem,
        "panel_slots": panel_slots,
        "roles": roles,
    }


def make_plan_v4(
    *,
    templates: dict[str, dict[str, Any]],
    grids: list[dict[str, Any]],
    arrays: dict[str, dict[str, Any]] | None = None,
    buffers: dict[str, dict[str, int]] | None = None,
    interval: dict[str, bool] | None = None,
    labels: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema": "andante.sm120.plan.v4",
        "labels": {} if labels is None else labels,
        "interval": {"graph_launch": False} if interval is None else interval,
        "arrays": {} if arrays is None else arrays,
        "buffers": {} if buffers is None else buffers,
        "templates": templates,
        "grids": grids,
    }


def _serialize_v4_lowered_for_test(plan: dict[str, Any], profile: dict[str, Any]) -> str:
    """Emit canonical andante.sm120.lowered.v4 text directly from a v4 (plan, profile) dict."""
    lines: list[str] = ["andante.sm120.lowered.v4"]
    prof_vals: list[int] = []
    for k in _LOWERED_PROFILE_KEYS:
        val = profile[k]["value"]
        if k == "arbitration":
            prof_vals.append(0 if val == "oldest" else 1)
        else:
            prof_vals.append(int(val))
    lines.append("profile " + " ".join(str(v) for v in prof_vals))

    mem_vals: list[int] = []
    for k in _LOWERED_MEMORY_KEYS:
        val = profile[k]["value"]
        if k == "l2_hash":
            mem_vals.append(0 if val == "linear" else 1)
        else:
            mem_vals.append(int(val))
    lines.append("memory " + " ".join(str(v) for v in mem_vals))

    lines.append(f"interval {1 if plan['interval']['graph_launch'] else 0}")

    unit_names = sorted(profile["units"]["value"].keys())
    unit_idx = {name: i for i, name in enumerate(unit_names)}
    lines.append(f"units {len(unit_names)}")
    for name in unit_names:
        u = profile["units"]["value"][name]
        scope_i = 0 if u["scope"] == "partition" else 1
        lines.append(f"unit {scope_i} {u['count']} {u['interval']} {u['latency']}")

    arr_ids = sorted(plan["arrays"].keys())
    arr_idx = {aid: i for i, aid in enumerate(arr_ids)}
    lines.append(f"arrays {len(arr_ids)}")
    for aid in arr_ids:
        a = plan["arrays"][aid]
        dtype_i = 0 if a["dtype"] == "int32" else 1
        numel = 1
        for dim in a["shape"]:
            numel *= dim
        lines.append(f"array {dtype_i} {numel} {a['sha256']} {a['file']}")

    buf_ids = sorted(plan["buffers"].keys())
    buf_idx = {bid: i for i, bid in enumerate(buf_ids)}
    lines.append(f"buffers {len(buf_ids)}")
    for bid in buf_ids:
        b = plan["buffers"][bid]
        lines.append(f"buffer {b['base']} {b['bytes']}")

    tmpl_order: list[str] = []
    tmpl_idx: dict[str, int] = {}
    for g in plan["grids"]:
        tid = g["template"]
        if tid not in tmpl_idx:
            tmpl_idx[tid] = len(tmpl_order)
            tmpl_order.append(tid)

    grid_idx = {g["id"]: i for i, g in enumerate(plan["grids"])}

    def format_idx_line(idx_spec: dict[str, Any]) -> str:
        lp = idx_spec["loop"]
        parts = [
            "idx",
            str(arr_idx[idx_spec["array"]]),
            str(idx_spec["offset"]),
            str(idx_spec["cta"]),
            str(idx_spec["cta_div"]),
            str(idx_spec["warp"]),
            str(idx_spec["lane"]),
            str(len(lp)),
            *(str(c) for c in lp),
        ]
        return " ".join(parts)

    def format_slot_line(slot_spec: dict[str, Any]) -> str:
        return (
            f"slot {slot_spec['base']} {slot_spec['warp']} {slot_spec['loop']} "
            f"{slot_spec['offset']} {slot_spec['mod']}"
        )

    lines.append(f"templates {len(tmpl_order)}")
    for tid in tmpl_order:
        t = plan["templates"][tid]
        flat_records: list[str] = []
        op_counts: list[tuple[int, int]] = []
        total_ops = 0

        for role in t["roles"]:
            first_op = total_ops
            tok_slots: dict[str, int] = {}
            next_slot = 0

            def emit_ops(ops: list[dict[str, Any]], scope_toks: dict[str, int]) -> int:
                nonlocal next_slot
                emitted = 0
                for op in ops:
                    kind = op["op"]
                    if kind == "issue":
                        deps = [scope_toks[d] for d in op["after"]]
                        if op["token"] is None:
                            tslot = -1
                        else:
                            tslot = next_slot
                            next_slot += 1
                            scope_toks[op["token"]] = tslot
                            tok_slots[op["token"]] = tslot
                        dep_str = f"{len(deps)}" + ("" if not deps else " " + " ".join(str(x) for x in deps))
                        flat_records.append(f"op 0 {unit_idx[op['unit']]} {op['n']} {tslot} 0 {dep_str}")
                        emitted += 1
                    elif kind == "wait":
                        deps = [scope_toks[d] for d in op["tokens"]]
                        dep_str = f"{len(deps)} " + " ".join(str(x) for x in deps)
                        flat_records.append(f"op 1 0 0 -1 0 {dep_str}")
                        emitted += 1
                    elif kind == "barrier":
                        flat_records.append(f"op 2 {op['id']} {op['warps']} -1 0 0")
                        emitted += 1
                    elif kind == "loop":
                        loop_pos = len(flat_records)
                        count = op["count"]
                        is_dyn = isinstance(count, dict)
                        flat_records.append("")
                        if is_dyn:
                            flat_records.append(format_idx_line(count))
                        body_count = emit_ops(op["body"], dict(scope_toks))
                        if is_dyn:
                            flat_records[loop_pos] = f"op 3 0 {body_count} -1 1 0"
                        else:
                            flat_records[loop_pos] = f"op 3 {count} {body_count} -1 0 0"
                        emitted += 1 + body_count
                    elif kind in ("load", "store", "cp_async"):
                        deps = [scope_toks[d] for d in op["after"]]
                        if op["token"] is None:
                            tslot = -1
                        else:
                            tslot = next_slot
                            next_slot += 1
                            scope_toks[op["token"]] = tslot
                            tok_slots[op["token"]] = tslot
                        kind_id = 4 if kind == "load" else (5 if kind == "store" else 6)
                        dep_str = f"{len(deps)}" + ("" if not deps else " " + " ".join(str(x) for x in deps))
                        flat_records.append(
                            f"op {kind_id} {unit_idx[op['unit']]} {buf_idx[op['buffer']]} {tslot} 0 {dep_str}"
                        )
                        lanes = op["lanes"]
                        lanes_is_idx = 1 if isinstance(lanes, dict) else 0
                        lanes_val = 0 if lanes_is_idx else lanes
                        addr = op["address"]
                        gather = addr.get("gather")
                        has_gather = 1 if gather is not None else 0
                        lp = addr["loop"]
                        mem_parts = [
                            "mem",
                            str(op["bytes"]),
                            str(lanes_is_idx),
                            str(lanes_val),
                            str(addr["offset"]),
                            str(addr["cta"]),
                            str(addr["warp"]),
                            str(addr["lane"]),
                            str(has_gather),
                            str(len(lp)),
                            *(str(c) for c in lp),
                        ]
                        flat_records.append(" ".join(mem_parts))
                        if lanes_is_idx:
                            flat_records.append(format_idx_line(lanes))
                        if gather is not None:
                            gi = gather["index"]
                            glp = gi["loop"]
                            gparts = [
                                "gather",
                                str(gather["div"]),
                                str(gather["mul_q"]),
                                str(gather["mul_r"]),
                                str(arr_idx[gi["array"]]),
                                str(gi["offset"]),
                                str(gi["cta"]),
                                str(gi["cta_div"]),
                                str(gi["warp"]),
                                str(gi["lane"]),
                                str(len(glp)),
                                *(str(c) for c in glp),
                            ]
                            flat_records.append(" ".join(gparts))
                        if kind == "cp_async":
                            flat_records.append(format_slot_line(op["slot"]))
                        emitted += 1
                    elif kind == "panel_acquire":
                        flat_records.append("op 7 0 0 -1 0 0")
                        flat_records.append(format_slot_line(op["slot"]))
                        emitted += 1
                    elif kind == "panel_commit":
                        flat_records.append(f"op 8 {op['producers']} {op['readers']} -1 0 0")
                        flat_records.append(format_slot_line(op["slot"]))
                        emitted += 1
                    elif kind == "panel_wait":
                        flat_records.append("op 9 0 0 -1 0 0")
                        flat_records.append(format_slot_line(op["slot"]))
                        emitted += 1
                    elif kind == "panel_release":
                        flat_records.append("op 10 0 0 -1 0 0")
                        flat_records.append(format_slot_line(op["slot"]))
                        emitted += 1
                    else:
                        raise AssertionError(f"Unexpected op {kind}")
                return emitted

            cnt = emit_ops(role["program"], {})
            op_counts.append((role["warps"], first_op, cnt))
            total_ops += cnt

        lines.append(
            f"template {t['threads']} {t['regs_per_thread']} {t['static_smem']} "
            f"{t['dynamic_smem']} {t['panel_slots']} {len(t['roles'])} {total_ops}"
        )
        for r_warps, f_op, c_op in op_counts:
            lines.append(f"role {r_warps} {f_op} {c_op}")
        lines.extend(flat_records)

    lines.append(f"grids {len(plan['grids'])}")
    for g in plan["grids"]:
        after = [grid_idx[a] for a in g["after"]]
        tail = "" if not after else " " + " ".join(str(x) for x in after)
        lines.append(f"grid {g['stream']} {tmpl_idx[g['template']]} {g['ctas']} {len(after)}{tail}")

    lines.append("end")
    return "\n".join(lines) + "\n"


def _run_cpp_cli(
    cmd: str,
    lowered_text: str,
    tmp_dir: Path,
    *,
    arrays_dir: Path | None = None,
    name: str = "input.lowered",
) -> subprocess.CompletedProcess[str]:
    path = tmp_dir / name
    path.write_text(lowered_text, encoding="utf-8")
    argv = [str(ENGINE_BIN), cmd, str(path)]
    if arrays_dir is not None:
        argv.extend(["--arrays-dir", str(arrays_dir)])
    return subprocess.run(
        argv,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _rename_v4_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Rename labels, array IDs (order preserved), buffer IDs (order preserved), templates, grids and tokens."""
    out = copy.deepcopy(plan)
    out["labels"] = {
        "renamed": True,
        "tags": ["z", "y", "x"],
        "prev_keys_rev": list(reversed(list(out["labels"].keys()))),
    }

    sorted_arr_ids = sorted(out["arrays"].keys())
    arr_map = {aid: f"ren_arr_{i:03d}" for i, aid in enumerate(sorted_arr_ids)}
    out["arrays"] = {arr_map[aid]: copy.deepcopy(out["arrays"][aid]) for aid in sorted_arr_ids}

    sorted_buf_ids = sorted(out["buffers"].keys())
    buf_map = {bid: f"ren_buf_{i:03d}" for i, bid in enumerate(sorted_buf_ids)}
    out["buffers"] = {buf_map[bid]: copy.deepcopy(out["buffers"][bid]) for bid in sorted_buf_ids}

    def rewrite_val(val: Any) -> Any:
        if isinstance(val, dict):
            cp = copy.deepcopy(val)
            cp["array"] = arr_map[cp["array"]]
            return cp
        return val

    def rewrite_addr(addr: dict[str, Any]) -> dict[str, Any]:
        cp = copy.deepcopy(addr)
        if cp.get("gather") is not None:
            cp["gather"]["index"]["array"] = arr_map[cp["gather"]["index"]["array"]]
        return cp

    tmpl_map = {tid: f"ren_tmpl_{i:03d}" for i, tid in enumerate(out["templates"])}
    new_tmpls: dict[str, Any] = {}
    for tid, tmpl in out["templates"].items():
        new_tmpl = copy.deepcopy(tmpl)
        for r_idx, role in enumerate(new_tmpl["roles"]):
            tok_counter = [0]

            def rewrite_ops(ops: list[dict[str, Any]], scope: dict[str, str]) -> list[dict[str, Any]]:
                res: list[dict[str, Any]] = []
                for op in ops:
                    k = op["op"]
                    if k == "issue":
                        new_after = [scope[t] for t in op["after"]]
                        if op["token"] is None:
                            new_tok = None
                        else:
                            new_tok = f"r{r_idx}_tk_{tok_counter[0]}"
                            tok_counter[0] += 1
                            scope[op["token"]] = new_tok
                        res.append(op_issue(unit=op["unit"], n=op["n"], after=new_after, token=new_tok))
                    elif k in ("load", "store", "cp_async"):
                        new_after = [scope[t] for t in op["after"]]
                        if op["token"] is None:
                            new_tok = None
                        else:
                            new_tok = f"r{r_idx}_tk_{tok_counter[0]}"
                            tok_counter[0] += 1
                            scope[op["token"]] = new_tok
                        kwargs = dict(
                            unit=op["unit"],
                            buffer=buf_map[op["buffer"]],
                            bytes=op["bytes"],
                            lanes=rewrite_val(op["lanes"]),
                            address=rewrite_addr(op["address"]),
                            after=new_after,
                            token=new_tok,
                        )
                        if k == "load":
                            res.append(op_load_v4(**kwargs))
                        elif k == "store":
                            res.append(op_store_v4(**kwargs))
                        else:
                            res.append(op_cp_async(**kwargs, slot=copy.deepcopy(op["slot"])))
                    elif k == "wait":
                        res.append(op_wait([scope[t] for t in op["tokens"]]))
                    elif k == "barrier":
                        res.append(op_barrier(op["id"], op["warps"]))
                    elif k == "loop":
                        res.append(op_loop_v4(rewrite_val(op["count"]), rewrite_ops(op["body"], dict(scope))))
                    elif k in ("panel_acquire", "panel_commit", "panel_wait", "panel_release"):
                        res.append(copy.deepcopy(op))
                    else:
                        raise AssertionError(f"Unknown op {k}")
                return res

            role["program"] = rewrite_ops(role["program"], {})
        new_tmpls[tmpl_map[tid]] = new_tmpl
    out["templates"] = new_tmpls

    grid_map = {g["id"]: f"ren_grid_{i:03d}" for i, g in enumerate(out["grids"])}
    out["grids"] = [
        make_grid(
            grid_map[g["id"]],
            tmpl_map[g["template"]],
            stream=g["stream"],
            after=[grid_map[a] for a in g["after"]],
            ctas=g["ctas"],
        )
        for g in out["grids"]
    ]
    return out


# ---------------------------------------------------------------------------
# Hand-derived Stage 2 test cases (returning (name, plan, profile, expected))
# ---------------------------------------------------------------------------

def _case_panel_1slot_single_reader(arrays_dir: Path) -> tuple[str, dict, dict, dict]:
    """Two panels sharing 1 slot (panel_slots=1, mod=1): producer stalls until reader's panel_release + 1.

    Derivation (dram_latency=4*65536, rop=return=0, dram_service=0):
    - c=0: W0 acquires slot 0 (gen=0), issues cp_async(0) [ret c=8], commits (1,1) -> CommitEvent(c=1),
      wraps to iter 1 panel_acquire(0) (blocks). W1 blocks at panel_wait(0) (dep=1).
    - c=1..7: W0 dep=7, W1 dep=1+7=8.
    - c=8: cp_async(0) returns (data_ready=True). W0 still blocks (dep=8). W1 passes panel_wait(0),
      grants issue (issued=1), releases slot 0 -> FreeEvent(c=9), wraps to iter 1 panel_wait(0).
    - c=9: FreeEvent(0, gen=0) sets slot.gen=1, free_at=9. W0 acquires slot 0, issues cp_async(128)
      [arrival=10, t=10, f=15, d=16, ret=17], commits (1,1) -> CommitEvent(c=10), W0 finishes!
      W1 stalls on panel_wait(0) c=9..16 (8 cycles, total W1 dep=16).
    - c=17: cp_async(128) returns. W1 passes panel_wait, issues, releases -> FreeEvent(c=18), W1 finishes.
    - c=18: FreeEvent(0, gen=1) runs -> CTA retires in phase 2 of c=18.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=0,
    )
    plan = make_plan_v4(
        labels={"case": "panel_1slot_single_reader"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                threads=64,
                panel_slots=1,
                roles=[
                    make_role(
                        1,
                        [
                            op_loop_v4(
                                2,
                                [
                                    op_panel_acquire(make_slot(loop=0, mod=1)),
                                    op_cp_async(
                                        bytes=4,
                                        lanes=1,
                                        address=make_address_v4(loop=[128]),
                                        slot=make_slot(loop=0, mod=1),
                                    ),
                                    op_panel_commit(make_slot(loop=0, mod=1), producers=1, readers=1),
                                ],
                            )
                        ],
                    ),
                    make_role(
                        1,
                        [
                            op_loop_v4(
                                2,
                                [
                                    op_panel_wait(make_slot(loop=0, mod=1)),
                                    op_issue(),
                                    op_panel_release(make_slot(loop=0, mod=1)),
                                ],
                            )
                        ],
                    ),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=18,
        grids=[{"start": 0, "end": 18}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=4, dependency=24)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=8, load_sectors=2, l2_misses=2, dram_read_sectors=2),
    )
    return "panel_1slot_single_reader", plan, profile, expected


def _case_panel_1slot_multi_reader_last_frees(arrays_dir: Path) -> tuple[str, dict, dict, dict]:
    """Two readers (readers=2): first reader releasing at c=8 does NOT free slot; last reader at c=10 frees at c=11.

    Derivation (3 partitions -> W0 producer, W1 n=1 reader, W2 n=3 reader):
    - c=0: W0 cp_async(0) [ret=8], commits (1,2). W1/W2 block on panel_wait.
    - c=8: cp_async(0) returns. W1 issues n=1 and releases (readers_arrived=1 < 2 -> NO FreeEvent).
      W2 issues 1/3. W0 stays blocked on c=9,10 while W2 finishes n=3!
    - c=10: W2 issues 3/3 and releases (readers_arrived=2 == 2 -> FreeEvent(c=11)).
    - c=11: FreeEvent runs -> W0 unblocks at c=11, issues cp_async(128) [arrival=12, t=12, f=17, d=18, ret=19], finishes.
    - c=19: cp_async(128) returns -> W1 releases & finishes; W2 issues 1/3 (c=19), 2/3 (c=20), 3/3 + release (c=21).
    - c=22: FreeEvent runs -> CTA retires (cycles=22).
    - Warps: W0 (2 iss, 10 dep), W1 (2 iss, 18 dep), W2 (6 iss, 16 dep) -> issued=10, dep=44.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=3,
        regs_per_sm=3072,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=0,
    )
    plan = make_plan_v4(
        labels={"case": "panel_1slot_multi_reader_last_frees"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                threads=96,
                panel_slots=1,
                roles=[
                    make_role(
                        1,
                        [
                            op_loop_v4(
                                2,
                                [
                                    op_panel_acquire(make_slot()),
                                    op_cp_async(bytes=4, lanes=1, address=make_address_v4(loop=[128]), slot=make_slot()),
                                    op_panel_commit(make_slot(), producers=1, readers=2),
                                ],
                            )
                        ],
                    ),
                    make_role(
                        1,
                        [
                            op_loop_v4(
                                2,
                                [op_panel_wait(make_slot()), op_issue(n=1), op_panel_release(make_slot())],
                            )
                        ],
                    ),
                    make_role(
                        1,
                        [
                            op_loop_v4(
                                2,
                                [op_panel_wait(make_slot()), op_issue(n=3), op_panel_release(make_slot())],
                            )
                        ],
                    ),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=22,
        grids=[{"start": 0, "end": 22}],
        templates=[{"occupancy": 2, "limit": "warps", "stalls": _stalls(issued=10, dependency=44)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=8, load_sectors=2, l2_misses=2, dram_read_sectors=2),
    )
    return "panel_1slot_multi_reader_last_frees", plan, profile, expected


def _case_panel_2slot_ring_multi_prod_reader(arrays_dir: Path) -> tuple[str, dict, dict, dict]:
    """Double-buffered 2-slot ring (panel_slots=2, mod=2) with 2 producers and 4 readers.

    Derivation (2 partitions, issue_per_partition=4, u0 count=4, dram_latency=4):
    - c=0: Producers W0,W1 issue cp_async on slot 0 (0, 32 -> ret c=8,9), commit (2,4), immediately acquire slot 1!
    - c=1: Producers overlap cp_async on slot 1 (128, 160 -> t=3,4, f=8,9, ret c=10,11), commit (2,4), block at slot 0 iter 2.
    - c=9..14: Consumers compute n=6 on slot 0, release at c=14 -> FreeEvent(slot 0) at c=15.
      Slot 1 ALREADY returned at c=11, so consumers start iter 1 on slot 1 immediately at c=15 with 0 wait!
    - c=15: Producers acquire slot 0, issue cp_async(256, 288 -> t=16,17, ret=23,24), commit, finish!
    - c=15..20: Consumers compute n=6 on slot 1, release at c=20 -> FreeEvent(slot 1) at c=21.
    - c=21..23: Consumers wait on slot 0 iter 2 (3 cycles).
    - c=24..29: Consumers compute n=6 on slot 0, release at c=29 -> FreeEvent(slot 0) at c=30, retire c=30.
    - Totals: Producers (6 iss, 26 dep), Consumers (72 iss, 48 dep) -> issued=78, dep=74, cycles=30.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        max_threads_per_block=256,
        max_warps_per_sm=8,
        regs_per_sm=2048,
        issue_per_partition=4,
        units={"u0": {"scope": "partition", "count": 4, "interval": 1, "latency": 1}},
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=8,
        l2_lookup_queue=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=0,
    )
    plan = make_plan_v4(
        labels={"case": "panel_2slot_ring_multi_prod_reader"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T": make_template_v4(
                threads=192,
                panel_slots=2,
                roles=[
                    make_role(
                        2,
                        [
                            op_loop_v4(
                                3,
                                [
                                    op_panel_acquire(make_slot(loop=0, mod=2)),
                                    op_cp_async(
                                        bytes=4,
                                        lanes=1,
                                        address=make_address_v4(warp=32, loop=[128]),
                                        slot=make_slot(loop=0, mod=2),
                                    ),
                                    op_panel_commit(make_slot(loop=0, mod=2), producers=2, readers=4),
                                ],
                            )
                        ],
                    ),
                    make_role(
                        4,
                        [
                            op_loop_v4(
                                3,
                                [
                                    op_panel_wait(make_slot(loop=0, mod=2)),
                                    op_issue(n=6),
                                    op_panel_release(make_slot(loop=0, mod=2)),
                                ],
                            )
                        ],
                    ),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=30,
        grids=[{"start": 0, "end": 30}],
        templates=[{"occupancy": 1, "limit": "warps", "stalls": _stalls(issued=78, dependency=74)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=24, load_sectors=6, l2_misses=6, dram_read_sectors=6),
    )
    return "panel_2slot_ring_multi_prod_reader", plan, profile, expected


def _case_panel_later_returns_first(arrays_dir: Path) -> tuple[str, dict, dict, dict]:
    """Slot 1 (L2 hit) becomes data_ready at c=27 while slot 0 consumer remains blocked until DRAM return at c=48.

    Derivation (dram_latency=20, 3 warps across 3 partitions):
    - c=0: W0 loads offset 256 to warm L2 -> ret c=24 (dep c=1..23 -> 23).
    - c=24: W0 cp_async(0) on slot 0 (miss -> t=25, f=46, d=47, ret c=48), commits (1,1).
    - c=25: W0 cp_async(256) on slot 1 (HIT! -> t=26, ready=27 -> ret c=27), commits (1,1), W0 finishes.
    - c=27: W2 (consumer on slot 1) unblocks at c=27 (dep=27), issues, releases -> FreeEvent(slot 1) c=28, finishes.
    - c=48: W1 (consumer on slot 0) stays blocked c=0..47 (dep=48), unblocks c=48, issues, releases -> FreeEvent(c=49).
    - c=49: CTA retires (cycles=49, issued=5, dep=23+48+27=98).
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=3,
        regs_per_sm=3072,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=20 * 65536,
        dram_service_q16=0,
    )
    plan = make_plan_v4(
        labels={"case": "panel_later_returns_first"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T": make_template_v4(
                threads=96,
                panel_slots=2,
                roles=[
                    make_role(
                        1,
                        [
                            op_load_v4(bytes=4, lanes=1, address=make_address_v4(offset=256), token="pre"),
                            op_wait(["pre"]),
                            op_panel_acquire(make_slot(base=0)),
                            op_cp_async(bytes=4, lanes=1, address=make_address_v4(offset=0), slot=make_slot(base=0)),
                            op_panel_commit(make_slot(base=0), producers=1, readers=1),
                            op_panel_acquire(make_slot(base=1)),
                            op_cp_async(bytes=4, lanes=1, address=make_address_v4(offset=256), slot=make_slot(base=1)),
                            op_panel_commit(make_slot(base=1), producers=1, readers=1),
                        ],
                    ),
                    make_role(
                        1,
                        [
                            op_panel_wait(make_slot(base=0)),
                            op_issue(),
                            op_panel_release(make_slot(base=0)),
                        ],
                    ),
                    make_role(
                        1,
                        [
                            op_panel_wait(make_slot(base=1)),
                            op_issue(),
                            op_panel_release(make_slot(base=1)),
                        ],
                    ),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=49,
        grids=[{"start": 0, "end": 49}],
        templates=[{"occupancy": 2, "limit": "warps", "stalls": _stalls(issued=5, dependency=98)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=12, load_sectors=3, l2_hits=1, l2_misses=2, dram_read_sectors=2),
    )
    return "panel_later_returns_first", plan, profile, expected


def _case_panel_stale_completion_ignores_old_gen(arrays_dir: Path) -> tuple[str, dict, dict, dict]:
    """Stale gen 0 cp_async returning at c=34 must NOT satisfy consumer's panel_wait for gen 1 (c=54).

    Derivation (dram_latency=10, dram_service=20):
    - c=0: W0 cp_async(0, gen=0) -> t=1, arr_q=12, tail=32, f=32, d=33, ret=34; commits -> Commit(c=1). W1 stalls (dep=1).
    - c=1: Commit(gen=0) runs -> W1 skips wait and calls panel_release(0) -> FreeEvent(c=2). W0 & W1 stall.
    - c=2: FreeEvent(gen=0->1) runs -> W0 issues cp_async(128, gen=1) -> tail=52, ret=54, commits, W0 finishes (iss=2, dep=1).
    - c=34: Stale gen 0 returns! pending_async 2->1, gen 0 != 1 -> ignored; W1 stays blocked until c=54!
    - c=54: Gen 1 returns -> W1 passes panel_wait, releases -> FreeEvent(c=55), W1 finishes (dep=54).
    - c=55: FreeEvent runs -> CTA retires (cycles=55).
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=20 * 65536,
    )
    plan = make_plan_v4(
        labels={"case": "panel_stale_completion_ignores_old_gen"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                threads=64,
                panel_slots=1,
                roles=[
                    make_role(
                        1,
                        [
                            op_panel_acquire(make_slot()),
                            op_cp_async(bytes=4, lanes=1, address=make_address_v4(offset=0), slot=make_slot()),
                            op_panel_commit(make_slot(), producers=1, readers=1),
                            op_panel_acquire(make_slot()),
                            op_cp_async(bytes=4, lanes=1, address=make_address_v4(offset=128), slot=make_slot()),
                            op_panel_commit(make_slot(), producers=1, readers=1),
                        ],
                    ),
                    make_role(
                        1,
                        [
                            op_panel_release(make_slot()),
                            op_panel_wait(make_slot()),
                            op_panel_release(make_slot()),
                        ],
                    ),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=55,
        grids=[{"start": 0, "end": 55}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=55)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=8, load_sectors=2, l2_misses=2, dram_read_sectors=2),
    )
    return "panel_stale_completion_ignores_old_gen", plan, profile, expected


def _case_panel_stale_async_gates_retirement(arrays_dir: Path) -> tuple[str, dict, dict, dict]:
    """CTA retirement still waits for pending_async_ops even after panel_release frees slot early.

    Derivation: W0 issues cp_async(0) at c=0 [ret=34], commits -> Commit(c=1), W0 finishes c=0.
    W1 releases at c=1 -> Free(c=2), W1 finishes c=1. All warps & panel events done at c=2,
    yet CTA stays resident until stale cp_async returns in phase 1 of c=34 -> retires c=34.
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=20 * 65536,
    )
    plan = make_plan_v4(
        labels={"case": "panel_stale_async_gates_retirement"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                threads=64,
                panel_slots=1,
                roles=[
                    make_role(
                        1,
                        [
                            op_panel_acquire(make_slot()),
                            op_cp_async(bytes=4, lanes=1, address=make_address_v4(offset=0), slot=make_slot()),
                            op_panel_commit(make_slot(), producers=1, readers=1),
                        ],
                    ),
                    make_role(1, [op_panel_release(make_slot())]),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=34,
        grids=[{"start": 0, "end": 34}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1, dependency=1)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=4, load_sectors=1, l2_misses=1, dram_read_sectors=1),
    )
    return "panel_stale_async_gates_retirement", plan, profile, expected


def _case_loop_token_stale_completion_v4(arrays_dir: Path) -> tuple[str, dict, dict, dict]:
    """Warp-local loop token stale completion guarded via 0/1 dynamic inner wait loop.

    Derivation (dram_latency=10, dram_service=20):
    - is_iter1 = [0, 1] indexed by outer i_0:
      - c=0 (i_0=0): load(0, token="t") [gen 1, ret=34]; inner loop count=0 skipped at zero cost!
      - c=1 (i_0=1): _reset_loop_tokens bumps "t" to gen 2; load(128, token="t") [gen 2, ret=54];
        inner loop count=1 enters wait(["t"]), blocks c=2..53 (dep=52).
      - c=34: iter 0's stale gen 1 return ignored (warp.token_gen==2).
      - c=54: iter 1's gen 2 returns -> warp finishes c=54 -> CTA retires c=55.
    """
    arr_desc = write_array_bin(arrays_dir, "arrs/wait_mask.bin", "int32", [2], [0, 1])
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=20 * 65536,
    )
    plan = make_plan_v4(
        labels={"case": "loop_token_stale_completion_v4"},
        arrays={"wait_mask": arr_desc},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                panel_slots=0,
                roles=[
                    make_role(
                        1,
                        [
                            op_loop_v4(
                                2,
                                [
                                    op_load_v4(
                                        bytes=4,
                                        lanes=1,
                                        address=make_address_v4(loop=[128]),
                                        token="t",
                                    ),
                                    op_loop_v4(
                                        make_index("wait_mask", loop=[1]),
                                        [op_wait(["t"])],
                                    ),
                                ],
                            )
                        ],
                    )
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=55,
        grids=[{"start": 0, "end": 55}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=52)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=8, load_sectors=2, l2_misses=2, dram_read_sectors=2),
    )
    return "loop_token_stale_completion_v4", plan, profile, expected


def _case_cp_async_ordering_vs_data_token(arrays_dir: Path) -> tuple[str, dict, dict, dict]:
    """cp_async token unlocks producer at now+latency (c=3) while consumer's panel_wait waits for DRAM (c=24).

    Derivation (u_copy latency=3, u_alu latency=1, dram_latency=20):
    - c=0: W0 cp_async(token="t_cmd") [t_cmd ready c=3, DRAM ready c=24], commits (1,1). W1 blocks panel_wait.
    - c=1,2: W0 blocks on t_cmd (dep=2); c=3: W0 grants issue(u_alu, token="t_alu"); c=4: W0 finishes.
    - c=24: DRAM returns -> W1 unblocks (dep=24), issues u_alu, releases -> Free(c=25), finishes.
    - c=25: retires (cycles=25, issued=3, dep=26).
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        units={
            "u_alu": {"scope": "partition", "count": 1, "interval": 1, "latency": 1},
            "u_copy": {"scope": "partition", "count": 1, "interval": 1, "latency": 3},
        },
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=20 * 65536,
        dram_service_q16=0,
    )
    plan = make_plan_v4(
        labels={"case": "cp_async_ordering_vs_data_token"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                threads=64,
                panel_slots=1,
                roles=[
                    make_role(
                        1,
                        [
                            op_panel_acquire(make_slot()),
                            op_cp_async(
                                unit="u_copy",
                                bytes=4,
                                lanes=1,
                                address=make_address_v4(offset=0),
                                slot=make_slot(),
                                token="t_cmd",
                            ),
                            op_panel_commit(make_slot(), producers=1, readers=1),
                            op_issue(unit="u_alu", n=1, after=["t_cmd"], token="t_alu"),
                            op_wait(["t_alu"]),
                        ],
                    ),
                    make_role(
                        1,
                        [
                            op_panel_wait(make_slot()),
                            op_issue(unit="u_alu", n=1),
                            op_panel_release(make_slot()),
                        ],
                    ),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=25,
        grids=[{"start": 0, "end": 25}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=3, dependency=26)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=4, load_sectors=1, l2_misses=1, dram_read_sectors=1),
    )
    return "cp_async_ordering_vs_data_token", plan, profile, expected


def _case_zero_valid_ids_variants(arrays_dir: Path) -> list[tuple[str, dict, dict, dict]]:
    """Static count=0, mixed [2, 0] dynamic counts with -1 gather padding, and all-0 counts."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=1,
        cta_dispatch_q16=32768,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=0,
    )
    cases: list[tuple[str, dict, dict, dict]] = []

    # Variant A: static 0-count loop (body contains gather that would be unreachable).
    arr_bad = write_array_bin(arrays_dir, "zero_static/bad_idx.bin", "int32", [1], [-1])
    plan_static = make_plan_v4(
        labels={"case": "zero_static_loop"},
        arrays={"bad_idx": arr_bad},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                panel_slots=0,
                roles=[
                    make_role(
                        1,
                        [
                            op_loop_v4(
                                0,
                                [
                                    op_load_v4(
                                        bytes=4,
                                        lanes=1,
                                        address=make_address_v4(
                                            loop=[0],
                                            gather=make_gather(
                                                div=1,
                                                mul_q=128,
                                                mul_r=0,
                                                index=make_index("bad_idx", loop=[0]),
                                            ),
                                        ),
                                    ),
                                    op_issue(n=5),
                                ],
                            ),
                            op_issue(n=1),
                        ],
                    )
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    exp_static = _output(
        cycles=1,
        grids=[{"start": 0, "end": 1}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(),
    )
    cases.append(("zero_static_loop", plan_static, profile, exp_static))

    # Variant B: dynamic counts [2, 0] across 2 CTAs; CTA 1's gather rows hold [-1, -1].
    arr_cnt = write_array_bin(arrays_dir, "zero_mixed/counts.bin", "int32", [2], [2, 0])
    arr_gid = write_array_bin(arrays_dir, "zero_mixed/gids.bin", "int32", [2, 2], [0, 1, -1, -1])
    plan_mixed = make_plan_v4(
        labels={"case": "zero_mixed_dynamic_ctas"},
        arrays={"counts": arr_cnt, "gids": arr_gid},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                panel_slots=0,
                roles=[
                    make_role(
                        1,
                        [
                            op_loop_v4(
                                make_index("counts", cta=1),
                                [
                                    op_load_v4(
                                        bytes=4,
                                        lanes=1,
                                        address=make_address_v4(
                                            loop=[0],
                                            gather=make_gather(
                                                div=1,
                                                mul_q=128,
                                                mul_r=0,
                                                index=make_index("gids", cta=2, loop=[1]),
                                            ),
                                        ),
                                    )
                                ],
                            )
                        ],
                    )
                ],
            )
        },
        grids=[make_grid("g0", "T", ctas=2)],
    )
    # CTA 0 & CTA 1 admit at c=0: CTA 1 finishes c=0 -> retires c=1; CTA 0 loads 0 (c=0, ret=8) & 128 (c=1, ret=9) -> retires c=9.
    exp_mixed = _output(
        cycles=9,
        grids=[{"start": 0, "end": 9}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2)}],
        ctas_per_sm=[2],
        peak_resident_ctas=2,
        memory=_memory(useful_bytes=8, load_sectors=2, l2_misses=2, dram_read_sectors=2),
    )
    cases.append(("zero_mixed_dynamic_ctas", plan_mixed, profile, exp_mixed))

    # Variant C: dynamic counts [0, 0] with all -1 gather -> 0 issues, 0 sectors, 1 cycle.
    arr_cnt0 = write_array_bin(arrays_dir, "zero_all/counts.bin", "int32", [2], [0, 0])
    arr_gid0 = write_array_bin(arrays_dir, "zero_all/gids.bin", "int32", [2], [-1, -1])
    plan_all0 = make_plan_v4(
        labels={"case": "zero_all_dynamic_ctas"},
        arrays={"counts": arr_cnt0, "gids": arr_gid0},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                panel_slots=0,
                roles=[
                    make_role(
                        1,
                        [
                            op_loop_v4(
                                make_index("counts", cta=1),
                                [
                                    op_load_v4(
                                        bytes=4,
                                        lanes=1,
                                        address=make_address_v4(
                                            loop=[0],
                                            gather=make_gather(
                                                div=1,
                                                mul_q=128,
                                                mul_r=0,
                                                index=make_index("gids", loop=[1]),
                                            ),
                                        ),
                                    )
                                ],
                            )
                        ],
                    )
                ],
            )
        },
        grids=[make_grid("g0", "T", ctas=2)],
    )
    exp_all0 = _output(
        cycles=1,
        grids=[{"start": 0, "end": 1}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls()}],
        ctas_per_sm=[2],
        peak_resident_ctas=2,
        memory=_memory(),
    )
    cases.append(("zero_all_dynamic_ctas", plan_all0, profile, exp_all0))
    return cases


def _case_dynamic_lanes_partial_and_zero(arrays_dir: Path) -> list[tuple[str, dict, dict, dict]]:
    """Dynamic lanes=[32, 7, 0] with threads=40, plus zero-lane cp_async token & panel release at now+latency."""
    cases: list[tuple[str, dict, dict, dict]] = []

    arr_lanes = write_array_bin(arrays_dir, "dyn_lanes/lanes.bin", "int32", [3], [32, 7, 0])
    profile_a = make_profile(
        sms=1,
        partitions_per_sm=2,
        units={"u0": {"scope": "partition", "count": 2, "interval": 1, "latency": 5}},
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=8,
        l2_lookup_queue=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=0,
    )
    # Iter 0 (lanes=32): W0 active=32 (128B, 4s -> ret 17), W1 active=8 (32B, 1s -> ret 18).
    # Iter 1 (lanes=7):  W0 active=7  (28B, 1s at c=17 -> t=18,f=29,ret=31), W1 active=7 (28B, 1s at c=18 -> ret=32).
    # Iter 2 (lanes=0):  W0 active=0 (0B, 0s at c=31 -> ret 31+5=36), W1 active=0 at c=32 -> ret 32+5=37. Retires c=38.
    plan_a = make_plan_v4(
        labels={"case": "dynamic_lanes_partial_warp_32_7_0"},
        arrays={"lanes_arr": arr_lanes},
        buffers={"buf": make_buffer(0, 2048)},
        templates={
            "T": make_template_v4(
                threads=40,
                panel_slots=0,
                roles=[
                    make_role(
                        2,
                        [
                            op_loop_v4(
                                3,
                                [
                                    op_load_v4(
                                        bytes=4,
                                        lanes=make_index("lanes_arr", loop=[1]),
                                        address=make_address_v4(warp=256, lane=4, loop=[512]),
                                        token="t",
                                    ),
                                    op_wait(["t"]),
                                ],
                            )
                        ],
                    )
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    exp_a = _output(
        cycles=38,
        grids=[{"start": 0, "end": 38}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=6, dependency=67)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=216, load_sectors=7, l2_misses=7, dram_read_sectors=7),
    )
    cases.append(("dynamic_lanes_partial_warp_32_7_0", plan_a, profile_a, exp_a))

    # Zero-lane cp_async: both token and PanelCopyCompleteEvent happen at now + unit.latency (c=4).
    arr_zero = write_array_bin(arrays_dir, "dyn_lanes_cp/z.bin", "int32", [1], [0])
    profile_b = make_profile(
        sms=1,
        partitions_per_sm=2,
        units={"u0": {"scope": "partition", "count": 1, "interval": 1, "latency": 4}},
        rop_cycles=0,
        return_cycles=0,
    )
    plan_b = make_plan_v4(
        labels={"case": "zero_lane_cp_async_latency"},
        arrays={"z": arr_zero},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                threads=64,
                panel_slots=1,
                roles=[
                    make_role(
                        1,
                        [
                            op_panel_acquire(make_slot()),
                            op_cp_async(
                                bytes=64,
                                lanes=make_index("z"),
                                address=make_address_v4(),
                                slot=make_slot(),
                                token="t",
                            ),
                            op_panel_commit(make_slot(), producers=1, readers=1),
                            op_wait(["t"]),
                        ],
                    ),
                    make_role(1, [op_panel_wait(make_slot()), op_panel_release(make_slot())]),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    # c=0: cp_async issued, commit scheduled c=1, W0 stalls c=1..3 (dep=3); W1 stalls c=0..3 (dep=4) -> both finish c=4, retire c=5.
    exp_b = _output(
        cycles=5,
        grids=[{"start": 0, "end": 5}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1, dependency=7)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(),
    )
    cases.append(("zero_lane_cp_async_latency", plan_b, profile_b, exp_b))

    # Dynamic bulk cp_async lanes=[1, 0] across 2 loop iterations.
    arr_blk = write_array_bin(arrays_dir, "dyn_lanes_blk/blk.bin", "int32", [2], [1, 0])
    profile_c = make_profile(
        sms=1,
        partitions_per_sm=2,
        units={"u0": {"scope": "partition", "count": 1, "interval": 1, "latency": 4}},
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=0,
        sm_sector_q16=16384,
    )
    plan_c = make_plan_v4(
        labels={"case": "bulk_cp_async_dynamic_lanes_1_0"},
        arrays={"blk": arr_blk},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                threads=64,
                panel_slots=1,
                roles=[
                    make_role(
                        1,
                        [
                            op_loop_v4(
                                2,
                                [
                                    op_panel_acquire(make_slot()),
                                    op_cp_async(
                                        bytes=64,
                                        lanes=make_index("blk", loop=[1]),
                                        address=make_address_v4(loop=[128]),
                                        slot=make_slot(),
                                    ),
                                    op_panel_commit(make_slot(), producers=1, readers=1),
                                ],
                            )
                        ],
                    ),
                    make_role(
                        1,
                        [op_loop_v4(2, [op_panel_wait(make_slot()), op_panel_release(make_slot())])],
                    ),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    # c=0: W0 cp_async(64B -> [0,32], ret c=8,9), commits; c=1..9 W0 stalls on panel_acquire(0) (dep=9).
    # c=9: W1 passes panel_wait(0), releases slot 0 (zero-cost -> Free(c=10)), blocks on iter 1 panel_wait (dep c=0..13 -> 14).
    # c=10: W0 acquires, issues zero-lane cp_async (ret 10+4=14), commits, finishes; c=14: W1 passes wait, releases (Free c=15), retires c=15.
    exp_c = _output(
        cycles=15,
        grids=[{"start": 0, "end": 15}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=23)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=64, load_sectors=2, l2_misses=2, dram_read_sectors=2),
    )
    cases.append(("bulk_cp_async_dynamic_lanes_1_0", plan_c, profile_c, exp_c))
    return cases


def _case_panel_slot_spec_warp_offset_mod(arrays_dir: Path) -> tuple[str, dict, dict, dict]:
    """SlotSpec with negative base (-4), warp=2, offset=1, mod=2 across 4 warps and 4 panel slots.

    Derivation (threads=128, panel_slots=4, 4 partitions, dram_latency=4):
    - W0 -> slots [1, 0] (0, 128), W1 -> slots [3, 2] (256, 384).
      W2 (base=-4, warp=2) -> slots [1, 0]; W3 -> slots [3, 2].
    - c=0: W0,W1 issue iter 0 on slots 1,3 (ret=8,9), overlap iter 1 on slots 0,2 at c=1 (ret=10,11), finish c=1 (iss=4, dep=0).
    - W2 waits c=0..7 (dep=8), issues iter 0 c=8, stalls c=9 on slot 0, issues iter 1 c=10, finishes (iss=2, dep=9).
    - W3 waits c=0..8 (dep=9), issues iter 0 c=9, stalls c=10 on slot 2, issues iter 1 c=11, releases -> Free(c=12), finishes (iss=2, dep=10).
    - c=12: Free(c=12) runs -> CTA retires (cycles=12, issued=8, dep=19).
    """
    profile = make_profile(
        sms=1,
        partitions_per_sm=4,
        regs_per_sm=4096,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=0,
    )
    prod_slot = make_slot(base=0, warp=2, loop=0, offset=1, mod=2)
    cons_slot = make_slot(base=-4, warp=2, loop=0, offset=1, mod=2)
    plan = make_plan_v4(
        labels={"case": "panel_slot_spec_warp_offset_mod"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T": make_template_v4(
                threads=128,
                panel_slots=4,
                roles=[
                    make_role(
                        2,
                        [
                            op_loop_v4(
                                2,
                                [
                                    op_panel_acquire(prod_slot),
                                    op_cp_async(
                                        bytes=4,
                                        lanes=1,
                                        address=make_address_v4(warp=256, loop=[128]),
                                        slot=prod_slot,
                                    ),
                                    op_panel_commit(prod_slot, producers=1, readers=1),
                                ],
                            )
                        ],
                    ),
                    make_role(
                        2,
                        [
                            op_loop_v4(
                                2,
                                [op_panel_wait(cons_slot), op_issue(), op_panel_release(cons_slot)],
                            )
                        ],
                    ),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    expected = _output(
        cycles=12,
        grids=[{"start": 0, "end": 12}],
        templates=[{"occupancy": 2, "limit": "warps", "stalls": _stalls(issued=8, dependency=19)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=16, load_sectors=4, l2_misses=4, dram_read_sectors=4),
    )
    return "panel_slot_spec_warp_offset_mod", plan, profile, expected


def _case_csa_divmod_gather_cta_div2(arrays_dir: Path) -> tuple[str, dict, dict, dict]:
    """CSA-shaped 2-level divmod gather (div=64, mul_q=37376, mul_r=576 / offset=36864, mul_r=8) with cta_div=2.

    2 CTAs on 2 SMs share slots [0, 65] via cta_div=2:
    - Each CTA reads 2 x 448B bulk cp_async (28 sectors) + 2 x 8B footer scale loads (2 sectors) = 912B, 30 sectors.
    - Across 2 CTAs: 1824 useful_bytes, 60 load_sectors; CTA 0 opens 30 misses, CTA 1 merges all 30 (dram_read_sectors=30).
    - cycles=165 (SM 0 finishes c=164, SM 1 finishes c=165), issued=8, dependency=486.
    """
    arr_slots = write_array_bin(arrays_dir, "csa/slots.bin", "int32", [2], [0, 65])
    profile = make_profile(
        sms=2,
        partitions_per_sm=2,
        cta_dispatch_q16=32768,
        units={"u0": {"scope": "partition", "count": 2, "interval": 1, "latency": 1}},
        l2_partitions=1,
        l2_sets=64,
        l2_ways=4,
        l2_mshrs=64,
        l2_merge_limit=4,
        l2_lookup_queue=64,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=30 * 65536,
        dram_service_q16=0,
        sm_sector_q16=4096,
        sm_queue_sectors=32,
    )
    idx_kv = make_index("slots", cta=1, cta_div=2, loop=[1])
    plan = make_plan_v4(
        labels={"case": "csa_divmod_gather_cta_div2"},
        arrays={"slots": arr_slots},
        buffers={"kv": make_buffer(0, 74752)},
        templates={
            "T": make_template_v4(
                threads=64,
                panel_slots=1,
                roles=[
                    make_role(
                        1,
                        [
                            op_loop_v4(
                                2,
                                [
                                    op_panel_acquire(make_slot()),
                                    op_cp_async(
                                        buffer="kv",
                                        bytes=448,
                                        lanes=1,
                                        address=make_address_v4(
                                            loop=[0],
                                            gather=make_gather(div=64, mul_q=37376, mul_r=576, index=idx_kv),
                                        ),
                                        slot=make_slot(),
                                    ),
                                    op_panel_commit(make_slot(), producers=1, readers=1),
                                ],
                            )
                        ],
                    ),
                    make_role(
                        1,
                        [
                            op_loop_v4(
                                2,
                                [
                                    op_panel_wait(make_slot()),
                                    op_load_v4(
                                        buffer="kv",
                                        bytes=8,
                                        lanes=1,
                                        address=make_address_v4(
                                            offset=36864,
                                            loop=[0],
                                            gather=make_gather(div=64, mul_q=37376, mul_r=8, index=idx_kv),
                                        ),
                                        token="ts",
                                    ),
                                    op_wait(["ts"]),
                                    op_panel_release(make_slot()),
                                ],
                            )
                        ],
                    ),
                ],
            )
        },
        grids=[make_grid("g0", "T", ctas=2)],
    )
    expected = _output(
        cycles=165,
        grids=[{"start": 0, "end": 165}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=8, dependency=486)}],
        ctas_per_sm=[1, 1],
        peak_resident_ctas=2,
        memory=_memory(useful_bytes=1824, load_sectors=60, l2_merges=30, l2_misses=30, dram_read_sectors=30),
    )
    return "csa_divmod_gather_cta_div2", plan, profile, expected


def _case_gather_locality_family(arrays_dir: Path) -> list[tuple[str, dict, dict, dict]]:
    """Contiguous vs permuted vs strided-scattered, and shared vs disjoint gather at fixed useful_bytes."""
    profile = make_profile(
        sms=1,
        partitions_per_sm=2,
        cta_dispatch_q16=32768,
        l2_partitions=1,
        l2_sets=16,
        l2_ways=4,
        l2_mshrs=64,
        l2_merge_limit=4,
        l2_lookup_queue=64,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=2 * 65536,
        sm_sector_q16=16384,
        dram_banks=1,
        dram_row_bytes=256,
        dram_row_miss_q16=5 * 65536,
    )
    contig_vals = list(range(32))
    perm_vals = list(reversed(contig_vals))
    arr_contig = write_array_bin(arrays_dir, "loc/contig.bin", "int32", [32], contig_vals)
    arr_perm = write_array_bin(arrays_dir, "loc/perm.bin", "int32", [32], perm_vals)
    cases: list[tuple[str, dict, dict, dict]] = []

    # 1. Contiguous vs Permuted: both useful_bytes=128, 4 sectors, identical cycles=27 (row 0 miss once).
    for name, arr_id, arr_desc in (
        ("gather_contiguous_128B", "g", arr_contig),
        ("gather_permuted_128B", "g", arr_perm),
    ):
        plan = make_plan_v4(
            labels={"case": name},
            arrays={arr_id: arr_desc},
            buffers={"buf": make_buffer(0, 8192)},
            templates={
                "T": make_template_v4(
                    panel_slots=0,
                    roles=[
                        make_role(
                            1,
                            [
                                op_load_v4(
                                    bytes=4,
                                    lanes=32,
                                    address=make_address_v4(
                                        gather=make_gather(div=1, mul_q=4, mul_r=0, index=make_index(arr_id, lane=1))
                                    ),
                                    token="t",
                                ),
                                op_wait(["t"]),
                            ],
                        )
                    ],
                )
            },
            grids=[make_grid("g0", "T")],
        )
        # Sectors [0,32,64,96] (all in row 0): S0 tail = 12+5+2=19, S1..3 tail = 21, 23, 25 -> ret c=27 -> finish c=27, retire c=28.
        exp = _output(
            cycles=28,
            grids=[{"start": 0, "end": 28}],
            templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1, dependency=26)}],
            ctas_per_sm=[1],
            peak_resident_ctas=1,
            memory=_memory(useful_bytes=128, load_sectors=4, l2_misses=4, dram_read_sectors=4),
        )
        cases.append((name, plan, profile, exp))

    # 2. Scattered stride=256 (32 rows): exact same useful_bytes=128, but 32 sectors across 32 DRAM rows -> cycles=239.
    plan_scat = make_plan_v4(
        labels={"case": "gather_scattered_rows_128B"},
        arrays={"g": arr_contig},
        buffers={"buf": make_buffer(0, 8192)},
        templates={
            "T": make_template_v4(
                panel_slots=0,
                roles=[
                    make_role(
                        1,
                        [
                            op_load_v4(
                                bytes=4,
                                lanes=32,
                                address=make_address_v4(
                                    gather=make_gather(div=1, mul_q=256, mul_r=0, index=make_index("g", lane=1))
                                ),
                                token="t",
                            ),
                            op_wait(["t"]),
                        ],
                    )
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    # 32 misses (4/cycle on c=0..7), each opening a distinct 256B row on bank 0 (+5 row miss, +2 service = +7/sector):
    # S0 (t=1): arr_q=12, tail=19; S31 (t=32): tail = 19 + 31*7 = 236, f=236, d=237, ready=238 -> finish c=238, retire c=239.
    exp_scat = _output(
        cycles=239,
        grids=[{"start": 0, "end": 239}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1, dependency=237)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
        memory=_memory(useful_bytes=128, load_sectors=32, l2_misses=32, dram_read_sectors=32),
    )
    cases.append(("gather_scattered_rows_128B", plan_scat, profile, exp_scat))

    # 3. Shared (cta_div=2) vs Disjoint (cta_div=1) across 2 CTAs at fixed useful_bytes=256 (int64 gather).
    # Note lane=0 so all 32 lanes coalesce to 1 sector (0 or 256); useful_bytes = 2*128 = 256.
    # - Shared (cta_div=2): CTA0 t=1 -> arr_q=12, tail=19, d=20, ret=21 (dep=20);
    #   CTA1 t=2 merges on CTA0 MSHR -> d=21, ret=22 (dep=21) -> dep=41, cycles=23.
    # - Disjoint (cta_div=1): CTA0 addr=0 -> tail=19, ret=21 (dep=20);
    #   CTA1 addr=256 (row 1 miss) -> tail=19+5+2=26, ret=28 (dep=27) -> dep=47, cycles=29.
    arr_pages = write_array_bin(arrays_dir, "loc/pages64.bin", "int64", [2], [0, 2])
    for name, cta_div, exp_cycles, exp_dep, exp_merges, exp_misses in (
        ("gather_shared_2ctas_i64", 2, 23, 41, 1, 1),
        ("gather_disjoint_2ctas_i64", 1, 29, 47, 0, 2),
    ):
        plan_sd = make_plan_v4(
            labels={"case": name},
            arrays={"pages": arr_pages},
            buffers={"buf": make_buffer(0, 1024)},
            templates={
                "T": make_template_v4(
                    panel_slots=0,
                    roles=[
                        make_role(
                            1,
                            [
                                op_load_v4(
                                    bytes=4,
                                    lanes=32,
                                    address=make_address_v4(
                                        lane=0,
                                        gather=make_gather(
                                            div=1,
                                            mul_q=128,
                                            mul_r=0,
                                            index=make_index("pages", cta=1, cta_div=cta_div),
                                        ),
                                    ),
                                    token="t",
                                ),
                                op_wait(["t"]),
                            ],
                        )
                    ],
                )
            },
            grids=[make_grid("g0", "T", ctas=2)],
        )
        exp_sd = _output(
            cycles=exp_cycles,
            grids=[{"start": 0, "end": exp_cycles}],
            templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=exp_dep)}],
            ctas_per_sm=[2],
            peak_resident_ctas=2,
            memory=_memory(
                useful_bytes=256,
                load_sectors=2,
                l2_merges=exp_merges,
                l2_misses=exp_misses,
                dram_read_sectors=exp_misses,
            ),
        )
        cases.append((name, plan_sd, profile, exp_sd))
    return cases


def build_stage2_hand_cases(arrays_dir: Path) -> list[tuple[str, dict, dict, dict]]:
    """Return all hand-derived deterministic Stage 2 cases."""
    return [
        _case_panel_1slot_single_reader(arrays_dir),
        _case_panel_1slot_multi_reader_last_frees(arrays_dir),
        _case_panel_2slot_ring_multi_prod_reader(arrays_dir),
        _case_panel_later_returns_first(arrays_dir),
        _case_panel_stale_completion_ignores_old_gen(arrays_dir),
        _case_panel_stale_async_gates_retirement(arrays_dir),
        _case_loop_token_stale_completion_v4(arrays_dir),
        _case_cp_async_ordering_vs_data_token(arrays_dir),
        *_case_zero_valid_ids_variants(arrays_dir),
        *_case_dynamic_lanes_partial_and_zero(arrays_dir),
        _case_panel_slot_spec_warp_offset_mod(arrays_dir),
        _case_csa_divmod_gather_cta_div2(arrays_dir),
        *_case_gather_locality_family(arrays_dir),
    ]


# ---------------------------------------------------------------------------
# Deterministic pseudo-random v4 fuzz plan generator
# ---------------------------------------------------------------------------

def _gen_random_v4_case(rng: random.Random, case_id: int, arrays_dir: Path) -> tuple[dict, dict]:
    """Generate one legal deterministic v4 (plan, profile) exercising arrays, gather, cp_async and panels."""
    core_mhz, l2_mhz = rng.choice([(1000, 1000), (2000, 1000), (1500, 1200), (2550, 2000)])
    sms = rng.randint(1, 2)
    partitions = rng.choice([1, 2, 4])
    reg_alloc_unit = 128
    regs_per_sm = reg_alloc_unit * 8 * partitions

    max_warps = rng.randint(4, 6)
    max_blocks = rng.randint(2, 4)

    use_xor7 = rng.random() < 0.25
    l2_partitions, l2_sets, l2_hash = (
        (128, 256, "xor7") if use_xor7 else (rng.choice([1, 2, 4]), rng.choice([1, 2, 4]), "linear")
    )

    units = {
        f"u{i}": {
            "scope": rng.choice(["partition", "sm"]),
            "count": rng.randint(1, 2),
            "interval": rng.randint(1, 2),
            "latency": rng.randint(2, 4),
        }
        for i in range(rng.randint(1, 2))
    }
    unit_names = sorted(units.keys())

    profile = make_profile(
        core_mhz=core_mhz,
        sms=sms,
        partitions_per_sm=partitions,
        max_threads_per_block=max_warps * 32,
        max_blocks_per_sm=max_blocks,
        max_warps_per_sm=max_warps,
        regs_per_sm=regs_per_sm,
        reg_alloc_unit=reg_alloc_unit,
        barriers_per_cta=2,
        grid_launch_cycles=rng.randint(0, 1),
        cta_launch_cycles=rng.randint(0, 1),
        cta_dispatch_q16=rng.choice([16384, 32768, 65536]),
        issue_per_partition=rng.randint(1, 3),
        barrier_release_cycles=rng.randint(0, 1),
        barrier_cycles_per_warp=rng.choice([0, 1]),
        graph_launch_cycles=rng.choice([0, 2]),
        arbitration=rng.choice(["oldest", "round_robin"]),
        units=units,
        l2_mhz=l2_mhz,
        l2_partitions=l2_partitions,
        l2_sets=l2_sets,
        l2_ways=rng.randint(1, 2),
        l2_mshrs=rng.randint(1, 4),
        l2_merge_limit=rng.randint(1, 3),
        l2_lookup_queue=rng.randint(1, 4),
        l2_hash=l2_hash,
        dram_channels=rng.choice([1, 2]),
        rop_cycles=rng.randint(0, 1),
        return_cycles=rng.randint(0, 1),
        dram_latency_q16=rng.randint(1, 6) * 65536 + rng.choice([0, 32768]),
        dram_service_q16=rng.randint(0, 2) * 65536,
        sm_sector_q16=rng.choice([16384, 32768, 65536, 90000]),
        sm_line_q16=rng.choice([0, 16384, 32768]),
        sm_queue_sectors=32,
        l2_writeback_entries=rng.choice([4, 8]),
        dram_banks=rng.choice([1, 2]),
        dram_row_bytes=rng.choice([128, 256]),
        dram_row_miss_q16=rng.choice([0, 4 * 65536]),
        dram_row_window=rng.choice([0, 2, 4]),
    )

    sub_dir = f"fuzz_{case_id}/sub"
    arrays: dict[str, dict[str, Any]] = {
        "counts": write_array_bin(
            arrays_dir,
            f"{sub_dir}/counts.bin",
            "int32",
            [4],
            [rng.randint(0, 2) for _ in range(4)],
        ),
        "lanes_i32": write_array_bin(
            arrays_dir,
            f"{sub_dir}/lanes.bin",
            "int32",
            [4],
            [rng.choice([0, 1, 3, 8, 16, 32]) for _ in range(4)],
        ),
        "blk_lanes": write_array_bin(
            arrays_dir,
            f"{sub_dir}/blklanes.bin",
            "int32",
            [2],
            [rng.choice([0, 1]), rng.choice([0, 1])],
        ),
        "gather_i64": write_array_bin(
            arrays_dir,
            f"{sub_dir}/gather.bin",
            "int64",
            [8],
            [rng.randint(0, 15) for _ in range(8)],
        ),
    }

    # Big enough buffer so affine + divmod gather always fits safely.
    buf_bytes = 65536
    base_off = (1 << 40) if rng.random() < 0.25 else 0
    buffers = {"buf": make_buffer(base_off, buf_bytes)}

    # Template with 2 or 3 roles exercising dynamic loops, dynamic lanes, gather, cp_async & panels.
    cta_warps = rng.randint(2, min(4, max_warps))
    has_partial = rng.random() < 0.4
    threads = (cta_warps - 1) * 32 + rng.choice([5, 16, 24]) if has_partial else cta_warps * 32
    prod_warps = 1 if cta_warps == 2 else rng.randint(1, cta_warps - 1)
    cons_warps = cta_warps - prod_warps

    panel_slots = rng.choice([1, 2])
    iters = rng.randint(1, 3)
    mod_val = panel_slots
    div_val = rng.choice([1, 4, 8])
    tok_idx = 0

    def next_tok() -> str:
        nonlocal tok_idx
        tok_idx += 1
        return f"tk{tok_idx}"

    def make_safe_mem_op(
        kind: str,
        *,
        slot_spec: dict[str, Any] | None = None,
        after: list[str] | None = None,
        in_loop: bool = False,
    ) -> dict[str, Any]:
        is_bulk = kind == "cp_async" and rng.random() < 0.5
        if is_bulk:
            nbytes = rng.choice([32, 64, 128])
            align = 32
            lanes_arg: int | dict[str, Any] = (
                make_index("blk_lanes", cta=0, cta_div=2, loop=[0] if in_loop else [])
                if rng.random() < 0.5
                else 1
            )
            lane_stride = 0
        else:
            nbytes = rng.choice([4, 8, 16])
            align = nbytes
            lanes_arg = (
                make_index("lanes_i32", loop=[1] if in_loop else [])
                if rng.random() < 0.5
                else rng.choice([1, 4, 16])
            )
            lane_stride = rng.choice([0, align, 32])

        use_gather = rng.random() < 0.65
        if use_gather:
            mul_q = align * rng.randint(1, 8)
            mul_r = align * rng.randint(0, 4)
            g_spec = make_gather(
                div=div_val,
                mul_q=mul_q,
                mul_r=mul_r,
                index=make_index("gather_i64", cta_div=rng.choice([1, 2]), lane=0, loop=[0] if in_loop else []),
            )
        else:
            g_spec = None

        addr = make_address_v4(
            offset=align * rng.randint(0, 4),
            cta=align * rng.randint(0, 4),
            warp=align * rng.randint(0, 4),
            lane=lane_stride,
            loop=[align * rng.randint(0, 2)] if in_loop else [],
            gather=g_spec,
        )
        tok = next_tok() if rng.random() < 0.5 else None
        unit = rng.choice(unit_names)
        if kind == "load":
            return op_load_v4(unit=unit, bytes=nbytes, lanes=lanes_arg, address=addr, after=after, token=tok)
        if kind == "store":
            return op_store_v4(unit=unit, bytes=nbytes, lanes=lanes_arg, address=addr, after=after, token=tok)
        return op_cp_async(unit=unit, bytes=nbytes, lanes=lanes_arg, address=addr, slot=slot_spec, after=after, token=tok)

    # Producer role: optional dynamic loop + panel ring + cp_async.
    prod_body: list[dict[str, Any]] = []
    prod_slot = make_slot(loop=0, mod=mod_val)
    prod_body.append(op_panel_acquire(prod_slot))
    cp_op = make_safe_mem_op("cp_async", slot_spec=prod_slot, in_loop=True)
    prod_body.append(cp_op)
    if cp_op["token"] is not None and rng.random() < 0.5:
        prod_body.append(op_issue(unit=rng.choice(unit_names), n=1, after=[cp_op["token"]]))
    prod_body.append(op_panel_commit(prod_slot, producers=prod_warps, readers=cons_warps))

    prod_prog: list[dict[str, Any]] = [op_loop_v4(iters, prod_body)]
    # Add dynamic count loop (independent of panel ring) on producer occasionally.
    if rng.random() < 0.6:
        prod_prog.append(
            op_loop_v4(
                make_index("counts", cta=1, cta_div=rng.choice([1, 2])),
                [make_safe_mem_op(rng.choice(["load", "store"]), in_loop=True)],
            )
        )

    # Consumer role: matching panel ring + random load/store/issue.
    cons_slot = make_slot(loop=0, mod=mod_val)
    cons_body: list[dict[str, Any]] = [op_panel_wait(cons_slot)]
    extra_op = make_safe_mem_op(rng.choice(["load", "store"]), in_loop=True)
    cons_body.append(extra_op)
    if extra_op["token"] is not None:
        cons_body.append(op_wait([extra_op["token"]]))
    cons_body.append(op_issue(unit=rng.choice(unit_names), n=rng.randint(1, 2)))
    cons_body.append(op_panel_release(cons_slot))
    cons_prog: list[dict[str, Any]] = [op_loop_v4(iters, cons_body)]

    plan = make_plan_v4(
        labels={"fuzz_v4_id": case_id},
        interval={"graph_launch": rng.random() < 0.4},
        arrays=arrays,
        buffers=buffers,
        templates={
            "T0": make_template_v4(
                threads=threads,
                panel_slots=panel_slots,
                roles=[
                    make_role(prod_warps, prod_prog),
                    make_role(cons_warps, cons_prog),
                ],
            )
        },
        grids=[make_grid("g0", "T0", ctas=rng.randint(1, 3))],
    )
    return plan, profile


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

class TestStage2Reference(unittest.TestCase):
    """Independent reference_engine.py verification: hand-derived, CLI, invariance, 64 fuzz plans and errors."""

    def test_hand_derived_cases_reference(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, plan, profile, expected in build_stage2_hand_cases(tmp_dir):
                with self.subTest(case=name):
                    lowered = _serialize_v4_lowered_for_test(plan, profile)
                    actual = ref_run(lowered, arrays_dir=tmp_dir)
                    self.assertEqual(actual, expected)
                    self.assertEqual(run_lowered(lowered, arrays_dir=tmp_dir), expected)
                    self.assertEqual(_compact_json(actual), _compact_json(expected))

                    occ = ref_occupancy(lowered, arrays_dir=tmp_dir)
                    expected_occ = {
                        "schema": "andante.sm120.occupancy.v1",
                        "templates": [
                            {"occupancy": t["occupancy"], "limit": t["limit"]}
                            for t in expected["templates"]
                        ],
                    }
                    self.assertEqual(occ, expected_occ)

    def test_reference_cli_and_unused_empty_array(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            arr_dir = tmp_dir / "arrs"
            sub_dir = arr_dir / "nested"
            empty_desc = write_array_bin(sub_dir, "empty.bin", "int32", [0], [])
            ok_desc = write_array_bin(sub_dir, "ok.bin", "int32", [1], [1])
            plan = make_plan_v4(
                arrays={"empty": empty_desc, "ok": ok_desc},
                templates={"T": make_template_v4(roles=[make_role(1, [op_loop_v4(make_index("ok"), [op_issue()])])])},
                grids=[make_grid("g0", "T")],
            )
            prof = make_profile(sms=1, partitions_per_sm=1)
            lowered = _serialize_v4_lowered_for_test(plan, prof)
            lowered_path = tmp_dir / "elsewhere" / "test.lowered"
            lowered_path.parent.mkdir(parents=True, exist_ok=True)
            lowered_path.write_text(lowered, encoding="utf-8")

            # Without --arrays-dir fails because parent dir lacks nested/*.bin.
            buf_err = io.StringIO()
            with redirect_stderr(buf_err):
                self.assertEqual(ref_main(["run", str(lowered_path)]), 2)
            self.assertTrue(buf_err.getvalue().strip())

            # With explicit --arrays-dir succeeds.
            buf_out = io.StringIO()
            with redirect_stdout(buf_out):
                self.assertEqual(ref_main(["run", str(lowered_path), "--arrays-dir", str(sub_dir)]), 0)
            self.assertEqual(json.loads(buf_out.getvalue())["cycles"], 1)

            buf_occ = io.StringIO()
            with redirect_stdout(buf_occ):
                self.assertEqual(ref_main(["occupancy", str(lowered_path), "--arrays-dir", str(sub_dir)]), 0)
            self.assertEqual(json.loads(buf_occ.getvalue())["schema"], "andante.sm120.occupancy.v1")

            # Default to lowered file's parent when --arrays-dir is omitted.
            colocated = sub_dir / "colocated.lowered"
            colocated.write_text(lowered, encoding="utf-8")
            buf_col = io.StringIO()
            with redirect_stdout(buf_col):
                self.assertEqual(ref_main(["run", str(colocated)]), 0)
            self.assertEqual(json.loads(buf_col.getvalue())["cycles"], 1)
            self.assertEqual(parse_lowered(lowered, arrays_dir=sub_dir).version, 4)

            # Unused empty array passes, but referencing empty array in reachable IndexSpec fails.
            bad_ref = lowered.replace("idx 1 0 0 1 0 0 0", "idx 0 0 0 1 0 0 0")
            with self.assertRaises(EngineError):
                ref_run(bad_ref, arrays_dir=sub_dir)

    def test_v4_label_and_array_id_permutation_invariance_reference(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cases = build_stage2_hand_cases(tmp_dir)
            csa_case = next(c for c in cases if c[0] == "csa_divmod_gather_cta_div2")
            dyn_case = next(c for c in cases if c[0] == "dynamic_lanes_partial_warp_32_7_0")
            for name, plan, profile, _ in (csa_case, dyn_case):
                with self.subTest(case=name):
                    ren_plan = _rename_v4_plan(plan)
                    l1 = _serialize_v4_lowered_for_test(plan, profile)
                    l2 = _serialize_v4_lowered_for_test(ren_plan, profile)
                    self.assertEqual(l1, l2)
                    self.assertEqual(
                        _compact_json(ref_run(l1, arrays_dir=tmp_dir)),
                        _compact_json(ref_run(l2, arrays_dir=tmp_dir)),
                    )

    def test_v4_64_random_fuzz_reference(self) -> None:
        rng = random.Random(20261211)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for i in range(64):
                plan, profile = _gen_random_v4_case(rng, i, tmp_dir)
                lowered = _serialize_v4_lowered_for_test(plan, profile)
                out = ref_run(lowered, arrays_dir=tmp_dir)
                occ = ref_occupancy(lowered, arrays_dir=tmp_dir)
                self.assertEqual(out["schema"], "andante.sm120.engine-output.v2")
                self.assertEqual(occ["schema"], "andante.sm120.occupancy.v1")


class TestStage2IntegratedParity(unittest.TestCase):
    """Verify Python v4 IR lowering, reference_engine.py and C++ sm120-engine agree end-to-end."""

    def test_hand_derived_cases_ir_and_cpp_parity(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, plan, profile, expected in build_stage2_hand_cases(tmp_dir):
                with self.subTest(case=name):
                    plan_path = tmp_dir / f"{name}_plan.json"
                    prof_path = tmp_dir / f"{name}_profile.json"
                    plan_path.write_text(json.dumps(plan), encoding="utf-8")
                    prof_path.write_text(json.dumps(profile), encoding="utf-8")

                    lowered = lower(plan_path, profile)
                    self.assertEqual(lowered, _serialize_v4_lowered_for_test(plan, profile))

                    ref_out = ref_run(lowered, arrays_dir=tmp_dir)
                    self.assertEqual(ref_out, expected)
                    ref_occ = ref_occupancy(lowered, arrays_dir=tmp_dir)

                    run_proc = _run_cpp_cli("run", lowered, tmp_dir, arrays_dir=tmp_dir, name=f"{name}.lowered")
                    self.assertEqual(run_proc.returncode, 0, f"{name} C++ failed: {run_proc.stderr}")
                    self.assertEqual(run_proc.stdout.rstrip("\n"), _compact_json(ref_out))

                    occ_proc = _run_cpp_cli("occupancy", lowered, tmp_dir, arrays_dir=tmp_dir, name=f"{name}.lowered")
                    self.assertEqual(occ_proc.returncode, 0, occ_proc.stderr)
                    self.assertEqual(occ_proc.stdout.rstrip("\n"), _compact_json(ref_occ))

    def test_v4_label_and_array_id_permutation_invariance_ir_predict_cpp(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cases = build_stage2_hand_cases(tmp_dir)
            csa_case = next(c for c in cases if c[0] == "csa_divmod_gather_cta_div2")
            dyn_case = next(c for c in cases if c[0] == "dynamic_lanes_partial_warp_32_7_0")

            for name, plan, profile, _ in (csa_case, dyn_case):
                with self.subTest(cpp_predict=name):
                    p1_path = tmp_dir / f"{name}_orig.json"
                    p2_path = tmp_dir / f"{name}_ren.json"
                    prof_path = tmp_dir / f"{name}_prof.json"
                    p1_path.write_text(json.dumps(plan), encoding="utf-8")
                    p2_path.write_text(json.dumps(_rename_v4_plan(plan)), encoding="utf-8")
                    prof_path.write_text(json.dumps(profile), encoding="utf-8")

                    self.assertEqual(lower(p1_path, profile), lower(p2_path, profile))
                    pred1 = run_predict(p1_path, prof_path, engine_path=ENGINE_BIN)
                    pred2 = run_predict(p2_path, prof_path, engine_path=ENGINE_BIN)
                    self.assertNotEqual(pred1["plan_sha256"], pred2["plan_sha256"])
                    for key in (
                        "profile_sha256",
                        "lowered_sha256",
                        "engine_sha256",
                        "cycles",
                        "microseconds",
                        "grids",
                        "templates",
                        "ctas_per_sm",
                        "peak_resident_ctas",
                        "memory",
                    ):
                        self.assertEqual(pred1[key], pred2[key])

    def test_v4_64_random_fuzz_ir_and_cpp_parity(self) -> None:
        _require_cpp(self)
        rng = random.Random(20261211)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for i in range(64):
                plan, profile = _gen_random_v4_case(rng, i, tmp_dir)
                lowered = _serialize_v4_lowered_for_test(plan, profile)
                ref_bytes = _compact_json(ref_run(lowered, arrays_dir=tmp_dir))
                occ_bytes = _compact_json(ref_occupancy(lowered, arrays_dir=tmp_dir))

                plan_path = tmp_dir / f"fuzz_{i}_plan.json"
                plan_path.write_text(json.dumps(plan), encoding="utf-8")
                ir_lowered = lower(plan_path, profile)
                self.assertEqual(ir_lowered, lowered, f"Lowered mismatch on fuzz {i}")

                proc = _run_cpp_cli("run", ir_lowered, tmp_dir, arrays_dir=tmp_dir, name=f"f{i}.lowered")
                self.assertEqual(proc.returncode, 0, f"Fuzz {i} C++ error: {proc.stderr}\n{ir_lowered}")
                self.assertEqual(proc.stdout.rstrip("\n"), ref_bytes)

                occ_p = _run_cpp_cli("occupancy", ir_lowered, tmp_dir, arrays_dir=tmp_dir, name=f"f{i}.lowered")
                self.assertEqual(occ_p.returncode, 0)
                self.assertEqual(occ_p.stdout.rstrip("\n"), occ_bytes)

    def test_arrays_dir_validation_and_cli_flag_order_parity(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            arr_dir = tmp_dir / "arrs"
            ok_desc = write_array_bin(arr_dir, "ok.bin", "int32", [1], [1])
            plan = make_plan_v4(
                arrays={"ok": ok_desc},
                templates={
                    "T": make_template_v4(roles=[make_role(1, [op_loop_v4(make_index("ok"), [op_issue()])])])
                },
                grids=[make_grid("g0", "T")],
            )
            prof = make_profile(sms=1, partitions_per_sm=1)
            plan_path = arr_dir / "plan.json"
            prof_path = arr_dir / "profile.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            prof_path.write_text(json.dumps(prof), encoding="utf-8")

            lowered = lower(plan_path, prof)
            self.assertEqual(lowered, _serialize_v4_lowered_for_test(plan, prof))
            lowered_elsewhere = tmp_dir / "other" / "test.lowered"
            lowered_elsewhere.parent.mkdir(parents=True, exist_ok=True)
            lowered_elsewhere.write_text(lowered, encoding="utf-8")
            colocated = arr_dir / "colocated.lowered"
            colocated.write_text(lowered, encoding="utf-8")

            # (a) arrays_dir=None rejected by plan.py, lower.parse_lowered / read_lowered, and reference_engine.
            with self.assertRaises(PlanError):
                validate_plan(plan, arrays_dir=None)
            with self.assertRaises(PlanError):
                load_plan(plan, arrays_dir=None)
            with self.assertRaises(LowerError):
                ir_parse_lowered(lowered, arrays_dir=None)
            with self.assertRaises(LowerError):
                read_lowered(lowered, arrays_dir=None)
            with self.assertRaises(EngineError):
                parse_lowered(lowered, arrays_dir=None)
            with self.assertRaises(EngineError):
                ref_run(lowered, arrays_dir=None)
            with self.assertRaises(EngineError):
                ref_occupancy(lowered, arrays_dir=None)

            # (b) arrays_dir="" / --arrays-dir "" rejected everywhere, even when cwd contains ok.bin!
            with self.assertRaises(PlanError):
                validate_plan(plan, arrays_dir="")
            with self.assertRaises(PlanError):
                load_plan(plan, arrays_dir="")
            with self.assertRaises((PlanError, LowerError)):
                lower(plan, prof, arrays_dir="")
            with self.assertRaises(LowerError):
                ir_parse_lowered(lowered, arrays_dir="")
            with self.assertRaises(LowerError):
                read_lowered(lowered, arrays_dir="")
            with self.assertRaises(EngineError):
                parse_lowered(lowered, arrays_dir="")
            with self.assertRaises(EngineError):
                ref_run(lowered, arrays_dir="")

            orig_cwd = Path.cwd()
            try:
                os.chdir(arr_dir)
                for cli_args in (
                    ["run", str(colocated), "--arrays-dir", ""],
                    ["run", "--arrays-dir", "", str(colocated)],
                    ["occupancy", str(colocated), "--arrays-dir", ""],
                    ["run", ""],
                ):
                    with self.subTest(ref_cli=cli_args):
                        buf_err = io.StringIO()
                        with redirect_stderr(buf_err):
                            self.assertEqual(ref_main(cli_args), 2)
                        self.assertTrue(buf_err.getvalue().strip())

                    with self.subTest(cpp_cli=cli_args):
                        proc = subprocess.run(
                            [str(ENGINE_BIN), *cli_args],
                            cwd=arr_dir,
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(proc.returncode, 2)
                        self.assertEqual(proc.stdout, "")
                        self.assertTrue(bool(proc.stderr.strip()))
            finally:
                os.chdir(orig_cwd)

            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)
            for subcmd in ("lower", "predict", "occupancy"):
                with self.subTest(module_cli=subcmd):
                    proc = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            "-m",
                            "model.sm120",
                            subcmd,
                            str(plan_path),
                            str(prof_path),
                            "--arrays-dir",
                            "",
                        ],
                        cwd=arr_dir,
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(proc.returncode, 0)

            # (c) --arrays-dir <dir> accepted before AND after <lowered.txt> by sm120-engine and reference_engine.
            expected_run = _compact_json(ref_run(lowered, arrays_dir=arr_dir))
            expected_occ = _compact_json(ref_occupancy(lowered, arrays_dir=arr_dir))
            for cmd, expected_bytes in (("run", expected_run), ("occupancy", expected_occ)):
                for order_tag, argv in (
                    ("after", [cmd, str(lowered_elsewhere), "--arrays-dir", str(arr_dir)]),
                    ("before", [cmd, "--arrays-dir", str(arr_dir), str(lowered_elsewhere)]),
                ):
                    with self.subTest(cmd=cmd, flag_order=order_tag):
                        buf_out = io.StringIO()
                        with redirect_stdout(buf_out):
                            self.assertEqual(ref_main(argv), 0)
                        self.assertEqual(buf_out.getvalue().rstrip("\n"), expected_bytes)

                        proc = subprocess.run(
                            [str(ENGINE_BIN), *argv],
                            cwd=REPO_ROOT,
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(proc.returncode, 0, proc.stderr)
                        self.assertEqual(proc.stdout.rstrip("\n"), expected_bytes)


class TestStage2RuntimeErrorsAndDeadlocks(unittest.TestCase):
    """Verify reference_engine.py and C++ sm120-engine reject identical runtime errors and panel deadlocks."""

    def _runtime_error_cases(self, tmp_dir: Path) -> list[tuple[str, dict, dict]]:
        profile = make_profile(sms=1, partitions_per_sm=2, rop_cycles=0, return_cycles=0)
        cases: list[tuple[str, dict, dict]] = []

        # 1. Negative dynamic loop count.
        a_neg_cnt = write_array_bin(tmp_dir, "err/neg_cnt.bin", "int32", [1], [-1])
        cases.append(
            (
                "negative_dynamic_loop_count",
                make_plan_v4(
                    arrays={"c": a_neg_cnt},
                    templates={"T": make_template_v4(roles=[make_role(1, [op_loop_v4(make_index("c"), [op_issue()])])])},
                    grids=[make_grid("g", "T")],
                ),
                profile,
            )
        )

        # 2. Negative gather index value.
        a_neg_g = write_array_bin(tmp_dir, "err/neg_g.bin", "int64", [1], [-1])
        cases.append(
            (
                "negative_gather_value",
                make_plan_v4(
                    arrays={"g": a_neg_g},
                    buffers={"buf": make_buffer(0, 256)},
                    templates={
                        "T": make_template_v4(
                            roles=[
                                make_role(
                                    1,
                                    [
                                        op_load_v4(
                                            bytes=4,
                                            lanes=1,
                                            address=make_address_v4(
                                                gather=make_gather(div=1, mul_q=0, mul_r=4, index=make_index("g"))
                                            ),
                                        )
                                    ],
                                )
                            ]
                        )
                    },
                    grids=[make_grid("g", "T")],
                ),
                profile,
            )
        )

        # 3 & 4. Dynamic per-lane lanes < 0 (-1) and > 32 (33).
        for label, val in (("dynamic_lanes_neg", -1), ("dynamic_lanes_gt32", 33)):
            arr = write_array_bin(tmp_dir, f"err/{label}.bin", "int32", [1], [val])
            cases.append(
                (
                    label,
                    make_plan_v4(
                        arrays={"l": arr},
                        buffers={"buf": make_buffer(0, 256)},
                        templates={"T": make_template_v4(roles=[make_role(1, [op_load_v4(lanes=make_index("l"))])])},
                        grids=[make_grid("g", "T")],
                    ),
                    profile,
                )
            )

        # 5. Dynamic bulk cp_async lanes == 2 (> 1).
        a_blk2 = write_array_bin(tmp_dir, "err/blk2.bin", "int32", [1], [2])
        cases.append(
            (
                "dynamic_bulk_cp_async_lanes_2",
                make_plan_v4(
                    arrays={"l": a_blk2},
                    buffers={"buf": make_buffer(0, 256)},
                    templates={
                        "T": make_template_v4(
                            panel_slots=1,
                            roles=[
                                make_role(
                                    1,
                                    [
                                        op_panel_acquire(make_slot()),
                                        op_cp_async(bytes=64, lanes=make_index("l"), slot=make_slot()),
                                        op_panel_commit(make_slot(), producers=1, readers=1),
                                    ],
                                )
                            ],
                        )
                    },
                    grids=[make_grid("g", "T")],
                ),
                profile,
            )
        )

        # 6. cp_async after panel_commit (write_gen != slot.gen).
        cases.append(
            (
                "cp_async_after_self_commit",
                make_plan_v4(
                    buffers={"buf": make_buffer(0, 256)},
                    templates={
                        "T": make_template_v4(
                            panel_slots=1,
                            roles=[
                                make_role(
                                    1,
                                    [
                                        op_panel_acquire(make_slot()),
                                        op_panel_commit(make_slot(), producers=1, readers=1),
                                        op_cp_async(bytes=4, lanes=1, slot=make_slot()),
                                    ],
                                )
                            ],
                        )
                    },
                    grids=[make_grid("g", "T")],
                ),
                profile,
            )
        )

        # 7. cp_async when another producer already scheduled commit.
        cases.append(
            (
                "cp_async_after_other_commit_scheduled",
                make_plan_v4(
                    buffers={"buf": make_buffer(0, 256)},
                    templates={
                        "T": make_template_v4(
                            threads=64,
                            panel_slots=1,
                            roles=[
                                make_role(1, [op_panel_acquire(make_slot()), op_panel_commit(make_slot(), producers=1, readers=1)]),
                                make_role(1, [op_cp_async(bytes=4, lanes=1, slot=make_slot())]),
                            ],
                        )
                    },
                    grids=[make_grid("g", "T")],
                ),
                profile,
            )
        )

        # 8. panel_commit exceeding producers (2nd warp commits when producers=1).
        cases.append(
            (
                "panel_commit_exceeds_producers",
                make_plan_v4(
                    templates={
                        "T": make_template_v4(
                            threads=64,
                            panel_slots=1,
                            roles=[
                                make_role(1, [op_panel_commit(make_slot(), producers=1, readers=1)]),
                                make_role(1, [op_panel_commit(make_slot(), producers=1, readers=1)]),
                            ],
                        )
                    },
                    grids=[make_grid("g", "T")],
                ),
                profile,
            )
        )

        # 9. panel_commit conflicting (producers, readers) counts in same gen.
        cases.append(
            (
                "panel_commit_conflicting_counts",
                make_plan_v4(
                    templates={
                        "T": make_template_v4(
                            threads=64,
                            panel_slots=1,
                            roles=[
                                make_role(1, [op_panel_commit(make_slot(), producers=2, readers=1)]),
                                make_role(1, [op_panel_commit(make_slot(), producers=2, readers=2)]),
                            ],
                        )
                    },
                    grids=[make_grid("g", "T")],
                ),
                profile,
            )
        )

        # 10. panel_release exceeding readers (2nd reader releases when readers=1).
        cases.append(
            (
                "panel_release_exceeds_readers",
                make_plan_v4(
                    templates={
                        "T": make_template_v4(
                            threads=96,
                            panel_slots=1,
                            roles=[
                                make_role(1, [op_panel_commit(make_slot(), producers=1, readers=1)]),
                                make_role(1, [op_panel_release(make_slot())]),
                                make_role(1, [op_panel_release(make_slot())]),
                            ],
                        )
                    },
                    grids=[make_grid("g", "T")],
                ),
                make_profile(sms=1, partitions_per_sm=3, regs_per_sm=3072),
            )
        )
        return cases

    def _deadlock_cases(self) -> list[tuple[str, dict, dict, int]]:
        profile = make_profile(sms=1, partitions_per_sm=2, rop_cycles=0, return_cycles=0)
        return [
            # Un-committed panel: producer never commits, consumer stalls at panel_wait from c=0 -> deadlock at cycle 0.
            (
                "deadlock_uncommitted_panel",
                make_plan_v4(
                    buffers={"buf": make_buffer(0, 256)},
                    templates={
                        "T": make_template_v4(
                            threads=64,
                            panel_slots=1,
                            roles=[
                                make_role(1, [op_panel_acquire(make_slot())]),
                                make_role(1, [op_panel_wait(make_slot()), op_panel_release(make_slot())]),
                            ],
                        )
                    },
                    grids=[make_grid("g", "T")],
                ),
                profile,
                0,
            ),
            # Un-released panel: mod=1 loop 2, consumer skips release -> Commit(c=0->1) -> deadlock at c=1.
            (
                "deadlock_unreleased_panel",
                make_plan_v4(
                    buffers={"buf": make_buffer(0, 256)},
                    templates={
                        "T": make_template_v4(
                            threads=64,
                            panel_slots=1,
                            roles=[
                                make_role(
                                    1,
                                    [
                                        op_loop_v4(
                                            2,
                                            [
                                                op_panel_acquire(make_slot()),
                                                op_panel_commit(make_slot(), producers=1, readers=1),
                                            ],
                                        )
                                    ],
                                ),
                                make_role(1, [op_panel_wait(make_slot())]),
                            ],
                        )
                    },
                    grids=[make_grid("g", "T")],
                ),
                profile,
                1,
            ),
        ]

    def test_runtime_errors_reference(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, plan, profile in self._runtime_error_cases(tmp_dir):
                with self.subTest(case=name):
                    lowered = _serialize_v4_lowered_for_test(plan, profile)
                    with self.assertRaises(EngineError):
                        ref_run(lowered, arrays_dir=tmp_dir)

    def test_panel_deadlocks_reference(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, plan, profile, exp_cycle in self._deadlock_cases():
                with self.subTest(case=name):
                    lowered = _serialize_v4_lowered_for_test(plan, profile)
                    with self.assertRaises(EngineError) as ctx:
                        ref_run(lowered, arrays_dir=tmp_dir)
                    self.assertIn(f"deadlock at cycle {exp_cycle}:", str(ctx.exception))

    def test_runtime_errors_cpp_parity(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, plan, profile in self._runtime_error_cases(tmp_dir):
                with self.subTest(case=name):
                    plan_path = tmp_dir / f"{name}_err.json"
                    plan_path.write_text(json.dumps(plan), encoding="utf-8")
                    ir_lowered = lower(plan_path, profile)
                    proc = _run_cpp_cli("run", ir_lowered, tmp_dir, arrays_dir=tmp_dir, name=f"{name}.lowered")
                    self.assertEqual(proc.returncode, 2, f"{name} C++ rc={proc.returncode}")
                    self.assertEqual(proc.stdout, "")
                    self.assertTrue(bool(proc.stderr.strip()))

    def test_panel_deadlocks_cpp_parity(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, plan, profile, exp_cycle in self._deadlock_cases():
                with self.subTest(case=name):
                    plan_path = tmp_dir / f"{name}_dl.json"
                    plan_path.write_text(json.dumps(plan), encoding="utf-8")
                    ir_lowered = lower(plan_path, profile)
                    proc = _run_cpp_cli("run", ir_lowered, tmp_dir, arrays_dir=tmp_dir, name=f"{name}.lowered")
                    self.assertEqual(proc.returncode, 2)
                    self.assertEqual(proc.stdout, "")
                    self.assertIn(f"deadlock at cycle {exp_cycle}:", proc.stderr)


class TestStage2Corruptions(unittest.TestCase):
    """Verify corrupted lowered.v4 and .bin inputs fail in reference_engine.py and C++ sm120-engine."""

    def _corruptions(self, tmp_dir: Path) -> list[tuple[str, str, Path | None]]:
        good_dir = tmp_dir / "good"
        good_dir.mkdir(parents=True, exist_ok=True)
        arr_i32 = write_array_bin(good_dir, "sub/i32.bin", "int32", [4], [1, 2, 0, 1])
        arr_i64 = write_array_bin(good_dir, "sub/i64.bin", "int64", [4], [0, 1, 2, 3])
        prof = make_profile(sms=1, partitions_per_sm=2, rop_cycles=0, return_cycles=0)

        base_plan = make_plan_v4(
            arrays={"a32": arr_i32, "b64": arr_i64},
            buffers={"buf": make_buffer(0, 4096)},
            templates={
                "T": make_template_v4(
                    threads=64,
                    panel_slots=2,
                    roles=[
                        make_role(
                            1,
                            [
                                op_loop_v4(
                                    make_index("a32", loop=[]),
                                    [
                                        op_panel_acquire(make_slot(loop=0, mod=2)),
                                        op_cp_async(
                                            bytes=64,
                                            lanes=1,
                                            address=make_address_v4(
                                                loop=[0],
                                                gather=make_gather(div=2, mul_q=128, mul_r=32, index=make_index("b64", loop=[1])),
                                            ),
                                            slot=make_slot(loop=0, mod=2),
                                        ),
                                        op_panel_commit(make_slot(loop=0, mod=2), producers=1, readers=1),
                                    ],
                                )
                            ],
                        ),
                        make_role(1, [op_panel_wait(make_slot(base=0)), op_panel_release(make_slot(base=0))]),
                    ],
                )
            },
            grids=[make_grid("g0", "T")],
        )
        base_txt = _serialize_v4_lowered_for_test(base_plan, prof)
        # Sanity check baseline is valid!
        ref_run(base_txt, arrays_dir=good_dir)

        def must_replace(src: str, old: str, new: str) -> str:
            self.assertIn(old, src, f"Pattern {old!r} not found")
            res = src.replace(old, new, 1)
            self.assertNotEqual(res, src)
            return res

        cases: list[tuple[str, str, Path | None]] = []

        # SHA-256 corruptions
        bad_sha_hex = "0" * 64
        cases.append(("sha256_mismatch", must_replace(base_txt, arr_i32["sha256"], bad_sha_hex), good_dir))
        cases.append(("sha256_uppercase", must_replace(base_txt, arr_i32["sha256"], arr_i32["sha256"].upper()), good_dir))
        cases.append(("sha256_short_63", must_replace(base_txt, arr_i32["sha256"], arr_i32["sha256"][:-1]), good_dir))

        # Truncated / oversized / missing .bin
        trunc_dir = tmp_dir / "trunc"
        write_array_bin(trunc_dir, "sub/i32.bin", "int32", [3], [1, 2, 0])
        write_array_bin(trunc_dir, "sub/i64.bin", "int64", [4], [0, 1, 2, 3])
        cases.append(("truncated_bin", base_txt, trunc_dir))

        over_dir = tmp_dir / "over"
        write_array_bin(over_dir, "sub/i32.bin", "int32", [5], [1, 2, 0, 1, 9])
        write_array_bin(over_dir, "sub/i64.bin", "int64", [4], [0, 1, 2, 3])
        cases.append(("oversized_bin", base_txt, over_dir))

        miss_dir = tmp_dir / "missing"
        write_array_bin(miss_dir, "sub/i64.bin", "int64", [4], [0, 1, 2, 3])
        cases.append(("missing_bin", base_txt, miss_dir))

        # Tampered 1-byte matching size
        flip_dir = tmp_dir / "flip"
        write_array_bin(flip_dir, "sub/i32.bin", "int32", [4], [9, 2, 0, 1])
        write_array_bin(flip_dir, "sub/i64.bin", "int64", [4], [0, 1, 2, 3])
        cases.append(("tampered_byte_sha_mismatch", base_txt, flip_dir))

        # Symlink file & symlink parent segment
        sym_dir = tmp_dir / "symfile"
        (sym_dir / "sub").mkdir(parents=True, exist_ok=True)
        os.symlink(good_dir / "sub/i32.bin", sym_dir / "sub/i32.bin")
        write_array_bin(sym_dir, "sub/i64.bin", "int64", [4], [0, 1, 2, 3])
        cases.append(("symlink_bin_file", base_txt, sym_dir))

        sym_parent_dir = tmp_dir / "symparent"
        sym_parent_dir.mkdir(parents=True, exist_ok=True)
        os.symlink(good_dir / "sub", sym_parent_dir / "sub")
        cases.append(("symlink_parent_dir", base_txt, sym_parent_dir))

        # Directory instead of file
        dir_target = tmp_dir / "dir_target"
        (dir_target / "sub/i32.bin").mkdir(parents=True, exist_ok=True)
        write_array_bin(dir_target, "sub/i64.bin", "int64", [4], [0, 1, 2, 3])
        cases.append(("array_path_is_directory", base_txt, dir_target))

        # Relpath rejections
        for tag, bad_path in (
            ("relpath_leading_slash", "/sub/i32.bin"),
            ("relpath_backslash", "sub\\i32.bin"),
            ("relpath_dotdot", "sub/../sub/i32.bin"),
            ("relpath_dot", "./sub/i32.bin"),
            ("relpath_empty_seg", "sub//i32.bin"),
            ("relpath_trailing_slash", "sub/i32.bin/"),
            ("relpath_tab", "sub/\ti32.bin"),
        ):
            cases.append((tag, must_replace(base_txt, "sub/i32.bin", bad_path), good_dir))

        # v4 constructs rejected under v3 header
        cases.append(("v4_arrays_under_v3_header", must_replace(base_txt, "andante.sm120.lowered.v4", "andante.sm120.lowered.v3"), good_dir))
        v3_sample = _serialize_v4_lowered_for_test(
            make_plan_v4(
                buffers={"buf": make_buffer(0, 256)},
                templates={"T": make_template_v4(roles=[make_role(1, [op_issue()])])},
                grids=[make_grid("g", "T")],
            ),
            prof,
        )
        # Construct valid-looking v3 template without arrays/panel_slots, then sneak in op kind 7 + slot
        v3_clean = must_replace(
            must_replace(
                must_replace(v3_sample, "andante.sm120.lowered.v4", "andante.sm120.lowered.v3"),
                "arrays 0\n",
                "",
            ),
            "template 32 1 0 0 0 1 1",
            "template 32 1 0 0 1 1",
        )
        cases.append(
            (
                "v4_panel_op_under_v3_header",
                must_replace(v3_clean, "op 0 0 1 -1 0 0", "op 7 0 0 -1 0 0\nslot 0 0 -1 0 1"),
                None,
            )
        )

        # Missing arrays / missing panel_slots under v4
        cases.append(("v4_missing_arrays_section", must_replace(base_txt, "arrays 2\n", "buffers "), good_dir))
        cases.append(("v4_missing_panel_slots_field", must_replace(base_txt, "template 64 1 0 0 2 2 6", "template 64 1 0 0 2 6"), good_dir))

        # panel_slots bounds & SlotSpec checks
        cases.append(("panel_slots_gt_1024", must_replace(base_txt, "template 64 1 0 0 2 2 6", "template 64 1 0 0 1025 2 6"), good_dir))
        cases.append(("panel_slots_neg", must_replace(base_txt, "template 64 1 0 0 2 2 6", "template 64 1 0 0 -1 2 6"), good_dir))
        cases.append(("panel_slots_0_with_panel_ops", must_replace(base_txt, "template 64 1 0 0 2 2 6", "template 64 1 0 0 0 2 6"), good_dir))
        cases.append(("slot_out_of_panel_slots", must_replace(base_txt, "slot 0 0 -1 0 1", "slot 2 0 -1 0 1"), good_dir))
        cases.append(("slot_negative_min", must_replace(base_txt, "slot 0 0 -1 0 1", "slot -1 0 -1 0 1"), good_dir))
        cases.append(("slot_loop_neg1_nonzero_offset", must_replace(base_txt, "slot 0 0 -1 0 1", "slot 0 0 -1 1 1"), good_dir))
        cases.append(("slot_loop_neg1_mod2", must_replace(base_txt, "slot 0 0 -1 0 1", "slot 0 0 -1 0 2"), good_dir))
        cases.append(("slot_loop_out_of_depth", must_replace(base_txt, "slot 0 0 0 0 2", "slot 0 0 1 0 2"), good_dir))
        cases.append(("slot_mod_0", must_replace(base_txt, "slot 0 0 0 0 2", "slot 0 0 0 0 0"), good_dir))
        cases.append(("slot_mod_1025", must_replace(base_txt, "slot 0 0 0 0 2", "slot 0 0 0 0 1025"), good_dir))
        cases.append(("slot_base_int32_min_overflow", must_replace(base_txt, "slot 0 0 -1 0 1", f"slot {-(1 << 31)} 0 -1 0 1"), good_dir))

        # panel_commit count bounds
        cases.append(("panel_commit_producers_0", must_replace(base_txt, "op 8 1 1 -1 0 0", "op 8 0 1 -1 0 0"), good_dir))
        cases.append(("panel_commit_producers_gt_warps", must_replace(base_txt, "op 8 1 1 -1 0 0", "op 8 3 1 -1 0 0"), good_dir))
        cases.append(("panel_commit_readers_0", must_replace(base_txt, "op 8 1 1 -1 0 0", "op 8 1 0 -1 0 0"), good_dir))
        cases.append(("panel_commit_readers_gt_warps", must_replace(base_txt, "op 8 1 1 -1 0 0", "op 8 1 3 -1 0 0"), good_dir))

        # IndexSpec / loop / lanes / gather checks
        cases.append(("loop_d1_nonzero_a", must_replace(base_txt, "op 3 0 3 -1 1 0", "op 3 1 3 -1 1 0"), good_dir))
        cases.append(("loop_bad_d2", must_replace(base_txt, "op 3 0 3 -1 1 0", "op 3 0 3 -1 2 0"), good_dir))
        cases.append(("loop_idx_int64_rejected", must_replace(base_txt, "idx 0 0 0 1 0 0 0", "idx 1 0 0 1 0 0 0"), good_dir))
        cases.append(("loop_idx_nonzero_lane_rejected", must_replace(base_txt, "idx 0 0 0 1 0 0 0", "idx 0 0 0 1 0 1 0"), good_dir))
        cases.append(("idx_array_out_of_range", must_replace(base_txt, "idx 0 0 0 1 0 0 0", "idx 2 0 0 1 0 0 0"), good_dir))
        cases.append(("idx_cta_div_0", must_replace(base_txt, "idx 0 0 0 1 0 0 0", "idx 0 0 0 0 0 0 0"), good_dir))
        cases.append(("idx_static_oob_high", must_replace(base_txt, "idx 0 0 0 1 0 0 0", "idx 0 4 0 1 0 0 0"), good_dir))
        cases.append(("idx_static_oob_neg", must_replace(base_txt, "idx 0 0 0 1 0 0 0", "idx 0 -1 0 1 0 0 0"), good_dir))

        # Bulk / gather alignment and buffer bounds
        cases.append(("bulk_gather_mul_r_unaligned_32", must_replace(base_txt, "gather 2 128 32 ", "gather 2 128 16 "), good_dir))
        cases.append(("bulk_gather_mul_q_unaligned_32", must_replace(base_txt, "gather 2 128 32 ", "gather 2 16 32 "), good_dir))
        cases.append(("bulk_gather_div_0", must_replace(base_txt, "gather 2 128 32 ", "gather 0 128 32 "), good_dir))
        cases.append(("bulk_cp_async_bad_bytes_48", must_replace(base_txt, "mem 64 0 1 0 0 0 0 1 1 0", "mem 48 0 1 0 0 0 0 1 1 0"), good_dir))
        cases.append(("bulk_cp_async_bad_bytes_1056", must_replace(base_txt, "mem 64 0 1 0 0 0 0 1 1 0", "mem 1056 0 1 0 0 0 0 1 1 0"), good_dir))
        cases.append(("bulk_cp_async_lanes_2", must_replace(base_txt, "mem 64 0 1 0 0 0 0 1 1 0", "mem 64 0 2 0 0 0 0 1 1 0"), good_dir))
        cases.append(("lanes_val_nonzero_when_is_idx", must_replace(base_txt, "mem 64 0 1 0 0 0 0 1 1 0", "mem 64 1 1 0 0 0 0 1 1 0\nidx 0 0 0 1 0 0 1 0"), good_dir))
        cases.append(("gather_buf_oob", must_replace(base_txt, "gather 2 128 32 ", "gather 2 4096 32 "), good_dir))

        # Leading-zero ints in new v4 records
        cases.append(("leading_zero_panel_slots", must_replace(base_txt, "template 64 1 0 0 2 2 6", "template 64 1 0 0 02 2 6"), good_dir))
        cases.append(("leading_zero_slot_mod", must_replace(base_txt, "slot 0 0 0 0 2", "slot 0 0 0 0 02"), good_dir))
        cases.append(("leading_zero_gather_div", must_replace(base_txt, "gather 2 128 32 ", "gather 02 128 32 "), good_dir))

        # Dynamic lanes dtype int64 / lane != 0 checks
        dyn_lanes_plan = make_plan_v4(
            arrays={"a32": arr_i32, "b64": arr_i64},
            buffers={"buf": make_buffer(0, 4096)},
            templates={"T": make_template_v4(roles=[make_role(1, [op_load_v4(lanes=make_index("a32"))])])},
            grids=[make_grid("g0", "T")],
        )
        dyn_lanes_txt = _serialize_v4_lowered_for_test(dyn_lanes_plan, prof)
        cases.append(("dyn_lanes_int64_rejected", must_replace(dyn_lanes_txt, "idx 0 0 0 1 0 0 0", "idx 1 0 0 1 0 0 0"), good_dir))
        cases.append(("dyn_lanes_nonzero_lane_rejected", must_replace(dyn_lanes_txt, "idx 0 0 0 1 0 0 0", "idx 0 0 0 1 0 1 0"), good_dir))

        # load bytes=32 rejected
        cases.append(("load_bytes_32_rejected", must_replace(dyn_lanes_txt, "mem 4 1 0 ", "mem 32 1 0 "), good_dir))

        return cases

    def test_corrupted_v4_and_arrays_rejected_reference(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, bad_txt, arr_dir in self._corruptions(tmp_dir):
                with self.subTest(case=name):
                    with self.assertRaises(EngineError, msg=f"Reference accepted corrupted {name}"):
                        ref_run(bad_txt, arrays_dir=arr_dir)
                    with self.assertRaises(EngineError, msg=f"Reference occupancy accepted corrupted {name}"):
                        ref_occupancy(bad_txt, arrays_dir=arr_dir)

    def test_corrupted_v4_and_arrays_rejected_cpp(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, bad_txt, arr_dir in self._corruptions(tmp_dir):
                with self.subTest(case=name):
                    proc = _run_cpp_cli("run", bad_txt, tmp_dir, arrays_dir=arr_dir, name=f"bad_{name}.lowered")
                    self.assertEqual(proc.returncode, 2, f"C++ accepted corrupted {name}")
                    self.assertEqual(proc.stdout, "")
                    self.assertTrue(bool(proc.stderr.strip()))


if __name__ == "__main__":
    unittest.main()

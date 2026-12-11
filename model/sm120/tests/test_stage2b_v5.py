"""Stage 2b (v5) tests: shared resource pools, shuffle, 32-bank SMEM conflicts, and per-SM L1D."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from typing import Any

from ..ir.lower import lower
from .engine_fixtures import (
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
    occupancy as ref_occupancy,
    parse_lowered as ref_parse_lowered,
    run as ref_run,
    run_lowered as ref_run_lowered,
)
from .test_stage2_primitives import (
    _LOWERED_MEMORY_KEYS,
    _LOWERED_PROFILE_KEYS,
    make_address_v4,
    make_gather,
    make_index,
    make_slot,
    make_template_v4,
    op_cp_async,
    op_load_v4,
    op_loop_v4,
    op_panel_acquire,
    op_panel_commit,
    op_panel_release,
    op_panel_wait,
    op_store_v4,
    write_array_bin,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_DIR = REPO_ROOT / "model" / "sm120" / "runtime"
BUILD_SCRIPT = RUNTIME_DIR / "build.sh"
ENGINE_BIN = RUNTIME_DIR / "build" / "sm120-engine"

_CPP_BUILT: bool | None = None
_CPP_SKIP_REASON: str | None = None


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


def _entry(val: Any, unit: str) -> dict[str, Any]:
    return {"value": val, "unit": unit, "source": "assumption", "evidence": ""}


def make_profile_v4(
    *,
    l1_smem_total_bytes: int = 0,
    l1_sets: int = 1,
    l1_ways: int = 1,
    l1_hit_cycles: int = 1,
    **kwargs: Any,
) -> dict[str, Any]:
    prof = make_profile(**kwargs)
    prof["schema"] = "andante.sm120.profile.v4"
    prof["l1_smem_total_bytes"] = _entry(l1_smem_total_bytes, "bytes")
    prof["l1_sets"] = _entry(l1_sets, "count")
    prof["l1_ways"] = _entry(l1_ways, "count")
    prof["l1_hit_cycles"] = _entry(l1_hit_cycles, "cycles")
    return prof


def make_smem_address(
    *,
    offset: int = 0,
    warp: int = 0,
    lane: int = 0,
    loop: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "offset": offset,
        "warp": warp,
        "lane": lane,
        "loop": [] if loop is None else list(loop),
    }


def op_load_v5(
    *,
    unit: str = "u0",
    buffer: str = "buf",
    bytes: int = 4,
    lanes: int | dict[str, Any] = 1,
    address: dict[str, Any] | None = None,
    cache: str = "cg",
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    op = op_load_v4(
        unit=unit,
        buffer=buffer,
        bytes=bytes,
        lanes=lanes,
        address=address,
        after=after,
        token=token,
    )
    op["cache"] = cache
    return op


def op_shuffle(
    unit: str = "u0",
    n: int = 1,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "shuffle",
        "unit": unit,
        "n": n,
        "after": [] if after is None else list(after),
        "token": token,
    }


def op_shared_load(
    *,
    unit: str = "u_smem",
    bytes: int = 4,
    lanes: int | dict[str, Any] = 32,
    n: int = 1,
    address: dict[str, Any] | None = None,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "shared_load",
        "unit": unit,
        "bytes": bytes,
        "lanes": lanes,
        "n": n,
        "address": make_smem_address() if address is None else address,
        "after": [] if after is None else list(after),
        "token": token,
    }


def op_shared_store(
    *,
    unit: str = "u_smem",
    bytes: int = 4,
    lanes: int | dict[str, Any] = 32,
    n: int = 1,
    address: dict[str, Any] | None = None,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "shared_store",
        "unit": unit,
        "bytes": bytes,
        "lanes": lanes,
        "n": n,
        "address": make_smem_address() if address is None else address,
        "after": [] if after is None else list(after),
        "token": token,
    }


def op_atomic(
    *,
    unit: str = "u_smem",
    bytes: int = 4,
    lanes: int | dict[str, Any] = 32,
    n: int = 1,
    address: dict[str, Any] | None = None,
    after: list[str] | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    return {
        "op": "atomic",
        "unit": unit,
        "bytes": bytes,
        "lanes": lanes,
        "n": n,
        "address": make_smem_address() if address is None else address,
        "after": [] if after is None else list(after),
        "token": token,
    }


def make_plan_v5(
    *,
    templates: dict[str, dict[str, Any]],
    grids: list[dict[str, Any]],
    arrays: dict[str, dict[str, Any]] | None = None,
    buffers: dict[str, dict[str, int]] | None = None,
    interval: dict[str, bool] | None = None,
    labels: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema": "andante.sm120.plan.v5",
        "labels": {} if labels is None else labels,
        "interval": {"graph_launch": False} if interval is None else interval,
        "arrays": {} if arrays is None else arrays,
        "buffers": {} if buffers is None else buffers,
        "templates": templates,
        "grids": grids,
    }


def _stalls(
    *,
    launch: int = 0,
    issued: int = 0,
    dependency: int = 0,
    barrier: int = 0,
    memory_queue: int = 0,
    unit_busy: int = 0,
    issue_slot: int = 0,
) -> dict[str, int]:
    return {
        "launch": launch,
        "issued": issued,
        "dependency": dependency,
        "barrier": barrier,
        "memory_queue": memory_queue,
        "unit_busy": unit_busy,
        "issue_slot": issue_slot,
    }


def _memory_v5(
    *,
    l1_hits: int = 0,
    l1_merges: int = 0,
    l1_misses: int = 0,
    useful_bytes: int = 0,
    load_sectors: int = 0,
    store_sectors: int = 0,
    l2_hits: int = 0,
    l2_merges: int = 0,
    l2_misses: int = 0,
    retries: int = 0,
    dram_read_sectors: int = 0,
    dram_write_sectors: int = 0,
) -> dict[str, int]:
    return {
        "l1_hits": l1_hits,
        "l1_merges": l1_merges,
        "l1_misses": l1_misses,
        "useful_bytes": useful_bytes,
        "load_sectors": load_sectors,
        "store_sectors": store_sectors,
        "l2_hits": l2_hits,
        "l2_merges": l2_merges,
        "l2_misses": l2_misses,
        "retries": retries,
        "dram_read_sectors": dram_read_sectors,
        "dram_write_sectors": dram_write_sectors,
    }


def _output_v5(
    *,
    cycles: int,
    grids: list[dict[str, int | None]],
    templates: list[dict[str, Any]],
    ctas_per_sm: list[int],
    peak_resident_ctas: int,
    memory: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "schema": "andante.sm120.engine-output.v3",
        "cycles": cycles,
        "grids": grids,
        "templates": templates,
        "ctas_per_sm": ctas_per_sm,
        "peak_resident_ctas": peak_resident_ctas,
        "memory": _memory_v5() if memory is None else memory,
    }


def serialize_v5_lowered(plan: dict[str, Any], profile: dict[str, Any]) -> str:
    """Emit canonical andante.sm120.lowered.v5 text from a (plan, profile) dict pair."""
    lines: list[str] = ["andante.sm120.lowered.v5"]
    prof_vals: list[int] = []
    for k in _LOWERED_PROFILE_KEYS:
        val = profile[k]["value"]
        prof_vals.append((0 if val == "oldest" else 1) if k == "arbitration" else int(val))
    lines.append("profile " + " ".join(str(v) for v in prof_vals))

    mem_vals: list[int] = []
    for k in _LOWERED_MEMORY_KEYS:
        val = profile[k]["value"]
        mem_vals.append((0 if val == "linear" else 1) if k == "l2_hash" else int(val))
    lines.append("memory " + " ".join(str(v) for v in mem_vals))

    l1_vals = (
        profile["l1_smem_total_bytes"]["value"],
        profile["l1_sets"]["value"],
        profile["l1_ways"]["value"],
        profile["l1_hit_cycles"]["value"],
    )
    lines.append("l1 " + " ".join(str(int(v)) for v in l1_vals))

    lines.append(f"interval {1 if plan['interval']['graph_launch'] else 0}")

    unit_names = sorted(profile["units"]["value"].keys())
    unit_idx = {name: i for i, name in enumerate(unit_names)}
    res_names = sorted({profile["units"]["value"][name].get("resource", name) for name in unit_names})
    res_idx = {rname: i for i, rname in enumerate(res_names)}

    lines.append(f"units {len(unit_names)}")
    for name in unit_names:
        u = profile["units"]["value"][name]
        scope_i = 0 if u["scope"] == "partition" else 1
        rid = res_idx[u.get("resource", name)]
        lines.append(f"unit {scope_i} {u['count']} {u['interval']} {u['latency']} {rid}")

    arr_ids = sorted(plan.get("arrays", {}).keys())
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
        return " ".join(
            [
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
        )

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
            next_slot = 0

            def emit_ops(ops: list[dict[str, Any]], scope_toks: dict[str, int]) -> int:
                nonlocal next_slot
                emitted = 0
                for op in ops:
                    kind = op["op"]
                    if kind in ("issue", "shuffle"):
                        deps = [scope_toks[d] for d in op["after"]]
                        if op["token"] is None:
                            tslot = -1
                        else:
                            tslot = next_slot
                            next_slot += 1
                            scope_toks[op["token"]] = tslot
                        dep_str = f"{len(deps)}" + ("" if not deps else " " + " ".join(str(x) for x in deps))
                        k_id = 0 if kind == "issue" else 11
                        flat_records.append(f"op {k_id} {unit_idx[op['unit']]} {op['n']} {tslot} 0 {dep_str}")
                        emitted += 1
                    elif kind in ("shared_load", "shared_store", "atomic"):
                        deps = [scope_toks[d] for d in op["after"]]
                        if op["token"] is None:
                            tslot = -1
                        else:
                            tslot = next_slot
                            next_slot += 1
                            scope_toks[op["token"]] = tslot
                        dep_str = f"{len(deps)}" + ("" if not deps else " " + " ".join(str(x) for x in deps))
                        k_id = 12 if kind == "shared_load" else (13 if kind == "shared_store" else 14)
                        flat_records.append(f"op {k_id} {unit_idx[op['unit']]} {op['n']} {tslot} 0 {dep_str}")
                        lanes = op["lanes"]
                        lanes_is_idx = 1 if isinstance(lanes, dict) else 0
                        lanes_val = 0 if lanes_is_idx else lanes
                        addr = op["address"]
                        lp = addr["loop"]
                        flat_records.append(
                            " ".join(
                                [
                                    "smem",
                                    str(op["bytes"]),
                                    str(lanes_is_idx),
                                    str(lanes_val),
                                    str(addr["offset"]),
                                    str(addr["warp"]),
                                    str(addr["lane"]),
                                    str(len(lp)),
                                    *(str(c) for c in lp),
                                ]
                            )
                        )
                        if lanes_is_idx:
                            flat_records.append(format_idx_line(lanes))
                        emitted += 1
                    elif kind == "wait":
                        deps = [scope_toks[d] for d in op["tokens"]]
                        flat_records.append(f"op 1 0 0 -1 0 {len(deps)} " + " ".join(str(x) for x in deps))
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
                        kind_id = 4 if kind == "load" else (5 if kind == "store" else 6)
                        d_val = 1 if (kind == "load" and op.get("cache", "cg") == "ca") else 0
                        dep_str = f"{len(deps)}" + ("" if not deps else " " + " ".join(str(x) for x in deps))
                        flat_records.append(
                            f"op {kind_id} {unit_idx[op['unit']]} {buf_idx[op['buffer']]} {tslot} {d_val} {dep_str}"
                        )
                        lanes = op["lanes"]
                        lanes_is_idx = 1 if isinstance(lanes, dict) else 0
                        lanes_val = 0 if lanes_is_idx else lanes
                        addr = op["address"]
                        gather = addr.get("gather")
                        has_gather = 1 if gather is not None else 0
                        lp = addr["loop"]
                        flat_records.append(
                            " ".join(
                                [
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
                            )
                        )
                        if lanes_is_idx:
                            flat_records.append(format_idx_line(lanes))
                        if gather is not None:
                            gi = gather["index"]
                            glp = gi["loop"]
                            flat_records.append(
                                " ".join(
                                    [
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
                                )
                            )
                        if kind == "cp_async":
                            flat_records.append(format_slot_line(op["slot"]))
                        emitted += 1
                    elif kind in ("panel_acquire", "panel_commit", "panel_wait", "panel_release"):
                        if kind == "panel_acquire":
                            flat_records.append("op 7 0 0 -1 0 0")
                        elif kind == "panel_commit":
                            flat_records.append(f"op 8 {op['producers']} {op['readers']} -1 0 0")
                        elif kind == "panel_wait":
                            flat_records.append("op 9 0 0 -1 0 0")
                        else:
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
    return subprocess.run(argv, cwd=REPO_ROOT, capture_output=True, text=True, check=False)


# ---------------------------------------------------------------------------
# Hand-derived Stage 2b (v5) fixtures
# ---------------------------------------------------------------------------

def _case_shared_resource_pool_pair(arrays_dir: Path) -> list[tuple[str, dict, dict, dict]]:
    """Two SM-scoped units sharing one resource serialize (10 cycles) vs distinct resources (8 cycles).

    Also verifies shared partition-scoped resource contention across two warps on one partition.
    """
    cases: list[tuple[str, dict, dict, dict]] = []
    for name, u_slow_res, exp_cycles, exp_busy in (
        ("v5_shared_sm_resource_serializes", "pool", 10, 2),
        ("v5_distinct_sm_resources_parallel", "pool_b", 8, 0),
    ):
        prof = make_profile_v4(
            sms=1,
            partitions_per_sm=2,
            units={
                "u_fast": {"scope": "sm", "count": 1, "interval": 2, "latency": 4, "resource": "pool"},
                "u_slow": {"scope": "sm", "count": 1, "interval": 5, "latency": 7, "resource": u_slow_res},
            },
        )
        plan = make_plan_v5(
            labels={"case": name},
            templates={
                "T": make_template_v4(
                    threads=64,
                    roles=[
                        make_role(1, [op_issue(unit="u_fast", n=1, token="t0"), op_wait(["t0"])]),
                        make_role(1, [op_issue(unit="u_slow", n=1, token="t1"), op_wait(["t1"])]),
                    ],
                )
            },
            grids=[make_grid("g0", "T")],
        )
        # Shared: c=0 W0 grants u_fast (busy [0,2), t0 at 4), W1 unit_busy; c=1 W1 unit_busy;
        # c=2 W1 grants u_slow (t1 at 2+7=9); c=4 W0 finishes (dep=3); c=9 W1 finishes (dep=6); retire c=10.
        # Distinct: both grant c=0; W0 finishes c=4 (dep=3), W1 finishes c=7 (dep=6); retire c=8.
        exp = _output_v5(
            cycles=exp_cycles,
            grids=[{"start": 0, "end": exp_cycles}],
            templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=9, unit_busy=exp_busy)}],
            ctas_per_sm=[1],
            peak_resident_ctas=1,
        )
        cases.append((name, plan, prof, exp))

    # Partition-scoped shared resource contention between shuffle and issue.
    prof_part = make_profile_v4(
        sms=1,
        partitions_per_sm=1,
        issue_per_partition=2,
        units={
            "u_alu": {"scope": "partition", "count": 1, "interval": 2, "latency": 4, "resource": "shared_pipe"},
            "u_shuf": {"scope": "partition", "count": 1, "interval": 3, "latency": 5, "resource": "shared_pipe"},
        },
    )
    plan_part = make_plan_v5(
        labels={"case": "v5_shared_partition_resource_shuffle"},
        templates={
            "T": make_template_v4(
                threads=64,
                roles=[
                    make_role(1, [op_issue(unit="u_alu", n=1, token="t0"), op_wait(["t0"])]),
                    make_role(1, [op_shuffle(unit="u_shuf", n=1, token="t1"), op_wait(["t1"])]),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    # c=0: W0 u_alu (free 2, t0=4), W1 unit_busy; c=1: W1 unit_busy; c=2: W1 u_shuf (t1=2+5=7);
    # c=4: W0 finishes (dep=3); c=7: W1 finishes (dep=4); retire c=8.
    exp_part = _output_v5(
        cycles=8,
        grids=[{"start": 0, "end": 8}],
        templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=7, unit_busy=2)}],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
    )
    cases.append(("v5_shared_partition_resource_shuffle", plan_part, prof_part, exp_part))
    return cases


def _case_shuffle_multigroup_and_stalls(arrays_dir: Path) -> tuple[str, dict, dict, dict]:
    """shuffle multi-group (n=2) + 2 unit instances + issue_per_partition=1 exercises issue_slot & unit_busy.

    Derivation:
    - c=0: W0 grants group 1/2 on inst 0 (free=2), slots_left=0 -> W1 stalls issue_slot (inst 1 was free).
    - c=1: W0 grants group 2/2 on inst 1 (free=3, s0 ready at 1+5=6), slots_left=0; W1 sees both insts busy -> unit_busy!
    - c=2: inst 0 frees, W1 grants on inst 0 (s1 ready at 2+5=7).
    - c=6: W0 finishes (c=2..5 dep=4); c=7: W1 finishes (c=3..6 dep=4); retire c=8.
    """
    prof = make_profile_v4(
        sms=1,
        partitions_per_sm=1,
        issue_per_partition=1,
        units={"u_shuf": {"scope": "partition", "count": 2, "interval": 2, "latency": 5, "resource": "u_shuf"}},
    )
    plan = make_plan_v5(
        labels={"case": "v5_shuffle_multigroup_and_stalls"},
        templates={
            "T": make_template_v4(
                threads=64,
                roles=[
                    make_role(1, [op_shuffle(unit="u_shuf", n=2, token="s0"), op_wait(["s0"])]),
                    make_role(1, [op_shuffle(unit="u_shuf", n=1, token="s1"), op_wait(["s1"])]),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    exp = _output_v5(
        cycles=8,
        grids=[{"start": 0, "end": 8}],
        templates=[
            {"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=3, dependency=8, unit_busy=1, issue_slot=1)}
        ],
        ctas_per_sm=[1],
        peak_resident_ctas=1,
    )
    return "v5_shuffle_multigroup_and_stalls", plan, prof, exp


def _case_shared_load_32b_strides_and_partial(arrays_dir: Path) -> list[tuple[str, dict, dict, dict]]:
    """shared_load 32-bit strides s1..s32, broadcast (dedup=1), partial warp, and dynamic zero lanes."""
    prof = make_profile_v4(
        sms=1,
        partitions_per_sm=1,
        units={"u_smem": {"scope": "sm", "count": 1, "interval": 2, "latency": 28, "resource": "u_smem"}},
    )
    cases: list[tuple[str, dict, dict, dict]] = []
    # n=2 groups: grp 0 at c=0, grp 1 at c=eff_int -> token at eff_int + eff_lat -> retire at eff_int + eff_lat + 1.
    for tag, lane_stride, eff_int, eff_lat in (
        ("s1", 4, 2, 28),
        ("s2", 8, 2, 28),
        ("s4", 16, 4, 30),
        ("s8", 32, 8, 34),
        ("s32", 128, 32, 58),
        ("broadcast", 0, 2, 28),
    ):
        name = f"v5_shared_load_32b_{tag}"
        plan = make_plan_v5(
            labels={"case": name},
            templates={
                "T": make_template_v4(
                    threads=32,
                    roles=[
                        make_role(
                            1,
                            [
                                op_shared_load(
                                    unit="u_smem",
                                    bytes=4,
                                    lanes=32,
                                    n=2,
                                    address=make_smem_address(lane=lane_stride),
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
        exp_cycles = eff_int + eff_lat + 1
        exp = _output_v5(
            cycles=exp_cycles,
            grids=[{"start": 0, "end": exp_cycles}],
            templates=[
                {
                    "occupancy": 4,
                    "limit": "blocks",
                    "stalls": _stalls(issued=2, dependency=eff_lat - 1, unit_busy=eff_int - 1),
                }
            ],
            ctas_per_sm=[1],
            peak_resident_ctas=1,
        )
        cases.append((name, plan, prof, exp))

    # Partial warp (threads=16, s4 -> active_lanes=16 -> 2 rounds -> eff_int=2, eff_lat=28 -> 29 cycles).
    plan_partial = make_plan_v5(
        labels={"case": "v5_shared_load_partial_warp_16"},
        templates={
            "T": make_template_v4(
                threads=16,
                roles=[
                    make_role(
                        1,
                        [
                            op_shared_load(
                                unit="u_smem",
                                bytes=4,
                                lanes=32,
                                n=1,
                                address=make_smem_address(lane=16),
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
    cases.append(
        (
            "v5_shared_load_partial_warp_16",
            plan_partial,
            prof,
            _output_v5(
                cycles=29,
                grids=[{"start": 0, "end": 29}],
                templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1, dependency=27)}],
                ctas_per_sm=[1],
                peak_resident_ctas=1,
            ),
        )
    )

    # Dynamic lanes = [0]: 0 rounds -> eff_int = unit.interval (2), eff_lat = unit.latency (28).
    arr_z = write_array_bin(arrays_dir, "smem_z/z.bin", "int32", [1], [0])
    plan_z = make_plan_v5(
        labels={"case": "v5_shared_load_dynamic_lanes_0"},
        arrays={"z": arr_z},
        templates={
            "T": make_template_v4(
                threads=32,
                roles=[
                    make_role(
                        1,
                        [
                            op_shared_load(
                                unit="u_smem",
                                bytes=4,
                                lanes=make_index("z"),
                                n=2,
                                address=make_smem_address(lane=128),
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
    cases.append(
        (
            "v5_shared_load_dynamic_lanes_0",
            plan_z,
            prof,
            _output_v5(
                cycles=31,
                grids=[{"start": 0, "end": 31}],
                templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=27, unit_busy=1)}],
                ctas_per_sm=[1],
                peak_resident_ctas=1,
            ),
        )
    )
    return cases


def _case_shared_load_128b_and_store_atomic(arrays_dir: Path) -> list[tuple[str, dict, dict, dict]]:
    """128-bit shared_load (4 phases), non-coalescing shared_store/atomic broadcasts, and 4-lanes/word."""
    prof = make_profile_v4(
        sms=1,
        partitions_per_sm=1,
        units={"u_smem": {"scope": "sm", "count": 1, "interval": 2, "latency": 28, "resource": "u_smem"}},
    )
    cases: list[tuple[str, dict, dict, dict]] = []

    # 128-bit shared_load (bytes=16, 4 phases x 8 lanes x 4 words):
    # - s1 (lane=16): 1 round/phase * 4 = 4 rounds -> eff_int=4, eff_lat=30 -> n=2 -> 35 cycles
    # - s8 (lane=128): 8 rounds/phase * 4 = 32 rounds -> eff_int=32, eff_lat=58 -> n=2 -> 91 cycles
    # - broadcast (lane=0): dedup -> 1 round/phase * 4 = 4 rounds -> eff_int=4, eff_lat=30 -> n=2 -> 35 cycles
    for tag, lane_stride, eff_int, eff_lat in (
        ("s1", 16, 4, 30),
        ("s8", 128, 32, 58),
        ("broadcast", 0, 4, 30),
    ):
        name = f"v5_shared_load_128b_{tag}"
        plan = make_plan_v5(
            labels={"case": name},
            templates={
                "T": make_template_v4(
                    threads=32,
                    roles=[
                        make_role(
                            1,
                            [
                                op_shared_load(
                                    unit="u_smem",
                                    bytes=16,
                                    lanes=32,
                                    n=2,
                                    address=make_smem_address(lane=lane_stride),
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
        exp_cycles = eff_int + eff_lat + 1
        cases.append(
            (
                name,
                plan,
                prof,
                _output_v5(
                    cycles=exp_cycles,
                    grids=[{"start": 0, "end": exp_cycles}],
                    templates=[
                        {
                            "occupancy": 4,
                            "limit": "blocks",
                            "stalls": _stalls(issued=2, dependency=eff_lat - 1, unit_busy=eff_int - 1),
                        }
                    ],
                    ctas_per_sm=[1],
                    peak_resident_ctas=1,
                ),
            )
        )

    # Non-coalescing shared_store and atomic broadcasts (lane=0): 32 rounds -> eff_int=32, eff_lat=58.
    for name, builder, nbytes, n_grp in (
        ("v5_shared_store_32b_broadcast_no_dedup", op_shared_store, 4, 1),
        ("v5_atomic_32b_broadcast_no_dedup", op_atomic, 4, 2),
        ("v5_atomic_64b_broadcast_no_dedup", op_atomic, 8, 1),
    ):
        plan = make_plan_v5(
            labels={"case": name},
            templates={
                "T": make_template_v4(
                    threads=32,
                    roles=[
                        make_role(
                            1,
                            [
                                builder(
                                    unit="u_smem",
                                    bytes=nbytes,
                                    lanes=32,
                                    n=n_grp,
                                    address=make_smem_address(lane=0),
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
        eff_int, eff_lat = 32, 58
        exp_cycles = (eff_int if n_grp == 2 else 0) + eff_lat + 1
        cases.append(
            (
                name,
                plan,
                prof,
                _output_v5(
                    cycles=exp_cycles,
                    grids=[{"start": 0, "end": exp_cycles}],
                    templates=[
                        {
                            "occupancy": 4,
                            "limit": "blocks",
                            "stalls": _stalls(
                                issued=n_grp,
                                dependency=eff_lat - 1,
                                unit_busy=(eff_int - 1) if n_grp == 2 else 0,
                            ),
                        }
                    ],
                    ctas_per_sm=[1],
                    peak_resident_ctas=1,
                ),
            )
        )

    # 4 byte-lanes per 4B word (bytes=1, lane=1, lanes=32): shared_load deduplicates (1 round -> 29),
    # whereas shared_store serializes 4 writes/word (4 rounds -> 31).
    for name, builder, exp_cycles, exp_dep in (
        ("v5_shared_load_4lanes_per_word_dedup", op_shared_load, 29, 27),
        ("v5_shared_store_4lanes_per_word_4rounds", op_shared_store, 31, 29),
    ):
        plan = make_plan_v5(
            labels={"case": name},
            templates={
                "T": make_template_v4(
                    threads=32,
                    roles=[
                        make_role(
                            1,
                            [
                                builder(
                                    unit="u_smem",
                                    bytes=1,
                                    lanes=32,
                                    n=1,
                                    address=make_smem_address(lane=1),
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
        cases.append(
            (
                name,
                plan,
                prof,
                _output_v5(
                    cycles=exp_cycles,
                    grids=[{"start": 0, "end": exp_cycles}],
                    templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=1, dependency=exp_dep)}],
                    ctas_per_sm=[1],
                    peak_resident_ctas=1,
                ),
            )
        )
    return cases


def _case_l1d_mechanics(arrays_dir: Path) -> list[tuple[str, dict, dict, dict]]:
    """Comprehensive hand-derived Stage 2b L1D tests covering hits, merges, two-pass, bypass, shrink, store-inval."""
    cases: list[tuple[str, dict, dict, dict]] = []

    # 1. Hit latency: miss at c=0 [t=1,f=22,d=23,ret=24], hit at c=24 [24+4=28], retire c=29.
    prof1 = make_profile_v4(
        sms=1,
        partitions_per_sm=2,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=8,
        l2_lookup_queue=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=20 * 65536,
        dram_service_q16=0,
        sm_sector_q16=16384,
        l1_smem_total_bytes=4096,
        l1_sets=2,
        l1_ways=2,
        l1_hit_cycles=4,
    )
    plan1 = make_plan_v5(
        labels={"case": "v5_l1d_hit_latency"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                roles=[
                    make_role(
                        1,
                        [
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=0), cache="ca", token="t0"),
                            op_load_v5(
                                bytes=4, lanes=1, address=make_address_v4(offset=0), cache="ca", after=["t0"], token="t1"
                            ),
                            op_wait(["t1"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    cases.append(
        (
            "v5_l1d_hit_latency",
            plan1,
            prof1,
            _output_v5(
                cycles=29,
                grids=[{"start": 0, "end": 29}],
                templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=26)}],
                ctas_per_sm=[1],
                peak_resident_ctas=1,
                memory=_memory_v5(
                    l1_hits=1, l1_misses=1, useful_bytes=8, load_sectors=1, l2_misses=1, dram_read_sectors=1
                ),
            ),
        )
    )

    # 2. Merge while queued in sm.port (ready_at==INF -> waiter) AND merge while in-flight at L2 (ready_at finite).
    # sm_sector_q16=90000: c=0 W0 misses [0, 128]; 0 accepted c=0 (ret=24), 128 queued in port at c=1!
    # c=1: W1 issues load(128) -> queued merge (waiters[2], hit_floor=6); port accepts 128 at c=1 (ret=25).
    # c=2: W2 issues load(0) -> finite merge (ready_at=24 -> max(7,24)=24).
    prof2 = make_profile_v4(
        sms=1,
        partitions_per_sm=3,
        regs_per_sm=3072,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=8,
        l2_lookup_queue=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=20 * 65536,
        dram_service_q16=0,
        sm_sector_q16=90000,
        l1_smem_total_bytes=4096,
        l1_sets=2,
        l1_ways=2,
        l1_hit_cycles=5,
    )
    plan2 = make_plan_v5(
        labels={"case": "v5_l1d_merge_queued_and_inflight"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T": make_template_v4(
                threads=96,
                roles=[
                    make_role(
                        1,
                        [
                            op_load_v5(
                                bytes=4, lanes=2, address=make_address_v4(offset=0, lane=128), cache="ca", token="t0"
                            ),
                            op_wait(["t0"]),
                        ],
                    ),
                    make_role(
                        1,
                        [
                            op_issue(),
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=128), cache="ca", token="t1"),
                            op_wait(["t1"]),
                        ],
                    ),
                    make_role(
                        1,
                        [
                            op_issue(n=2),
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=0), cache="ca", token="t2"),
                            op_wait(["t2"]),
                        ],
                    ),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    cases.append(
        (
            "v5_l1d_merge_queued_and_inflight",
            plan2,
            prof2,
            _output_v5(
                cycles=26,
                grids=[{"start": 0, "end": 26}],
                templates=[{"occupancy": 2, "limit": "warps", "stalls": _stalls(issued=6, dependency=68)}],
                ctas_per_sm=[1],
                peak_resident_ctas=1,
                memory=_memory_v5(
                    l1_merges=2, l1_misses=2, useful_bytes=16, load_sectors=2, l2_misses=2, dram_read_sectors=2
                ),
            ),
        )
    )

    # 3. Merge where hit_floor > ret_cycle (l1_hit_cycles=30, dram_latency=4 -> miss returns c=8, merge at c=1 finishes c=31).
    prof3 = make_profile_v4(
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
        sm_sector_q16=16384,
        l1_smem_total_bytes=4096,
        l1_sets=2,
        l1_ways=2,
        l1_hit_cycles=30,
    )
    plan3 = make_plan_v5(
        labels={"case": "v5_l1d_merge_hit_floor_dominates"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                threads=64,
                roles=[
                    make_role(1, [op_load_v5(bytes=4, lanes=1, cache="ca", token="t0"), op_wait(["t0"])]),
                    make_role(1, [op_issue(), op_load_v5(bytes=4, lanes=1, cache="ca", token="t1"), op_wait(["t1"])]),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    # W0: c=0 iss, c=1..7 dep(7), c=8 finish; W1: c=0,1 iss(2), c=2..30 dep(29), c=31 finish; retire c=32.
    cases.append(
        (
            "v5_l1d_merge_hit_floor_dominates",
            plan3,
            prof3,
            _output_v5(
                cycles=32,
                grids=[{"start": 0, "end": 32}],
                templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=3, dependency=36)}],
                ctas_per_sm=[1],
                peak_resident_ctas=1,
                memory=_memory_v5(
                    l1_merges=1, l1_misses=1, useful_bytes=8, load_sectors=1, l2_misses=1, dram_read_sectors=1
                ),
            ),
        )
    )

    # 4. Two-pass protects hit from miss eviction in same instruction (active_ways=1):
    # First op warms tag=128 [ret c=14]. Second op at c=14 accesses [0, 128]:
    # Pass 1 hits 128 (c=14+2=16), Pass 2 misses 0 (evicts 128, t=15,f=26,d=27,ret=28) -> l1_hits=1, l1_misses=2!
    prof4 = make_profile_v4(
        sms=1,
        partitions_per_sm=1,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=4,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=0,
        sm_sector_q16=16384,
        l1_smem_total_bytes=128,
        l1_sets=1,
        l1_ways=1,
        l1_hit_cycles=2,
    )
    plan4 = make_plan_v5(
        labels={"case": "v5_l1d_two_pass_protects_hit"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T": make_template_v4(
                roles=[
                    make_role(
                        1,
                        [
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=128), cache="ca", token="t0"),
                            op_load_v5(
                                bytes=4,
                                lanes=2,
                                address=make_address_v4(offset=0, lane=128),
                                cache="ca",
                                after=["t0"],
                                token="t1",
                            ),
                            op_wait(["t1"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    cases.append(
        (
            "v5_l1d_two_pass_protects_hit",
            plan4,
            prof4,
            _output_v5(
                cycles=29,
                grids=[{"start": 0, "end": 29}],
                templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=2, dependency=26)}],
                ctas_per_sm=[1],
                peak_resident_ctas=1,
                memory=_memory_v5(
                    l1_hits=1, l1_misses=2, useful_bytes=12, load_sectors=2, l2_misses=2, dram_read_sectors=2
                ),
            ),
        )
    )

    # 5. All ways pinned bypass: active_ways=1; c=0 misses tag=0 (pinned until c=14), c=1 misses tag=128 -> BYPASS (ret=15),
    # c=2 loads tag=0 -> MERGES on still-resident pinned tag=0 (t2 returns c=14); CTA retires at c=15 (waits for load 128)!
    plan5 = make_plan_v5(
        labels={"case": "v5_l1d_pinned_ways_bypass"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T": make_template_v4(
                roles=[
                    make_role(
                        1,
                        [
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=0), cache="ca"),
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=128), cache="ca"),
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=0), cache="ca", token="t2"),
                            op_wait(["t2"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    cases.append(
        (
            "v5_l1d_pinned_ways_bypass",
            plan5,
            prof4,
            _output_v5(
                cycles=15,
                grids=[{"start": 0, "end": 15}],
                templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=3, dependency=11)}],
                ctas_per_sm=[1],
                peak_resident_ctas=1,
                memory=_memory_v5(
                    l1_merges=1, l1_misses=2, useful_bytes=12, load_sectors=2, l2_misses=2, dram_read_sectors=2
                ),
            ),
        )
    )

    # 6. Dynamic SMEM carve-out shrink on CTA admission + waiter resolution after dropped fill_id:
    # l1_smem_total_bytes=512, l1_sets=1, l1_ways=3 -> active_ways=3 when CTA0 (128B smem) admits at c=0.
    # c=0: W0 loads [0, 128, 256] (sm_sector_q16=90000 submits 0 at c=0 [ret=14], queues 128(id=2) & 256(id=3));
    #      W1 merges on 128 (waiters[2]), W2 merges on 256 (waiters[3]) -> LRU order = [256(MRU), 128, 0(LRU)].
    # c=1 Phase 4: CTA1 (256B smem, g1 on stream=1!) admits -> smem_used=384 -> active_ways shrinks 3->1 -> drops 128 & 0!
    # c=1 port accepts 128(id=2) [t=2,f=13,d=14,ret=15] -> resolve_fill skips dropped line AND unblocks W1 at c=15!
    #   Meanwhile CTA1 W0 (at c=1) loads 128 -> MISSES L1D because 128 was dropped (bypass, pinned 256).
    # c=2: port accepts 256(id=3) [t=3,f=14,d=15,ret=16] -> W2 unblocks c=16 -> CTA0 retires c=17 (W0 iss=1, W1 dep=14, W2 dep=15 -> dep=29).
    # c=3: port accepts CTA1 128 [t=4, f=13>4 -> L2 merge, d=16 (15 taken), ready=17] -> finishes c=17 (c=2..16 dep=15), retires c=18!
    prof6 = make_profile_v4(
        sms=1,
        partitions_per_sm=3,
        regs_per_sm=3072,
        smem_per_sm=512,
        smem_per_block_optin=512,
        smem_alloc_unit=128,
        cta_dispatch_q16=65536,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=8,
        l2_lookup_queue=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=10 * 65536,
        dram_service_q16=0,
        sm_sector_q16=90000,
        l1_smem_total_bytes=512,
        l1_sets=1,
        l1_ways=3,
        l1_hit_cycles=2,
    )
    plan6 = make_plan_v5(
        labels={"case": "v5_l1d_smem_shrink_drops_lru_waiter_resolves"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T0": make_template_v4(
                threads=96,
                static_smem=128,
                roles=[
                    make_role(1, [op_load_v5(bytes=4, lanes=3, address=make_address_v4(lane=128), cache="ca")]),
                    make_role(
                        1,
                        [
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=128), cache="ca", token="tw1"),
                            op_wait(["tw1"]),
                        ],
                    ),
                    make_role(
                        1,
                        [
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=256), cache="ca", token="tw2"),
                            op_wait(["tw2"]),
                        ],
                    ),
                ],
            ),
            "T1": make_template_v4(
                threads=32,
                static_smem=256,
                roles=[
                    make_role(
                        1,
                        [
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=128), cache="ca", token="tc"),
                            op_wait(["tc"]),
                        ],
                    )
                ],
            ),
        },
        grids=[make_grid("g0", "T0", stream=0), make_grid("g1", "T1", stream=1)],
    )
    # T0: W0 iss=1 dep=0; W1 iss=1 c=1..14 dep(14); W2 iss=1 c=1..15 dep(15) -> iss=3, dep=29; g0.start=0, end=17.
    # T1: admitted c=1, iss=1, c=2..16 dep(15), finishes c=17, retires c=18 -> g1.start=1, end=18.
    cases.append(
        (
            "v5_l1d_smem_shrink_drops_lru_waiter_resolves",
            plan6,
            prof6,
            _output_v5(
                cycles=18,
                grids=[{"start": 0, "end": 17}, {"start": 1, "end": 18}],
                templates=[
                    {"occupancy": 2, "limit": "warps", "stalls": _stalls(issued=3, dependency=29)},
                    {"occupancy": 2, "limit": "smem", "stalls": _stalls(issued=1, dependency=15)},
                ],
                ctas_per_sm=[2],
                peak_resident_ctas=2,
                memory=_memory_v5(
                    l1_merges=2,
                    l1_misses=4,
                    useful_bytes=24,
                    load_sectors=4,
                    l2_merges=1,
                    l2_misses=3,
                    dram_read_sectors=3,
                ),
            ),
        )
    )

    # 7. Store write-invalidation (both post-fill AND while queued in sm.port with waiter attached).
    prof7 = make_profile_v4(
        sms=1,
        partitions_per_sm=3,
        regs_per_sm=3072,
        l2_partitions=1,
        l2_sets=8,
        l2_ways=4,
        l2_mshrs=8,
        l2_lookup_queue=8,
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=0,
        sm_sector_q16=90000,
        l1_smem_total_bytes=4096,
        l1_sets=2,
        l1_ways=2,
        l1_hit_cycles=2,
    )
    # W0 loads [0, 128]; W1 merges on queued 128; W2 stores 0 and 128 to invalidate both L1 sectors, then reloads them.
    plan7 = make_plan_v5(
        labels={"case": "v5_l1d_store_invalidation_filled_and_queued"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T": make_template_v4(
                threads=96,
                roles=[
                    make_role(
                        1,
                        [
                            op_load_v5(
                                bytes=4, lanes=2, address=make_address_v4(offset=0, lane=128), cache="ca", token="t0"
                            ),
                            op_wait(["t0"]),
                        ],
                    ),
                    make_role(
                        1,
                        [
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=128), cache="ca", token="t1"),
                            op_wait(["t1"]),
                        ],
                    ),
                    make_role(
                        1,
                        [
                            op_issue(),
                            op_store_v4(bytes=16, lanes=2, address=make_address_v4(offset=0, lane=16), token="st0"),
                            op_store_v4(
                                bytes=16, lanes=2, address=make_address_v4(offset=128, lane=16), after=["st0"], token="st1"
                            ),
                            op_load_v5(
                                bytes=4, lanes=1, address=make_address_v4(offset=0), cache="ca", after=["st1"], token="t2"
                            ),
                            op_load_v5(
                                bytes=4, lanes=1, address=make_address_v4(offset=128), cache="ca", after=["t2"], token="t3"
                            ),
                            op_wait(["t3"]),
                        ],
                    ),
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    # c=0: W0 misses [0(id=1), 128(id=2)], port submits 0(id=1, ret=8), next_q=90000; W1 merges 128 (waiters[2]); W2 issue.
    # c=1: W2 stores 0 (invalidates L1 sec 0), port submits 128(id=2, ret=9, resolves W1 -> ret=9), next_q=155536 (<196608 at c=2!).
    # c=2: port submits store 0 (t=3 < f=6 -> L2 merge, sec.fill becomes t=3, ready=4), next_q=2*65536+90000 (skips c=3). W2 gets st0 c=4.
    # c=4: W2 stores 128 (invalidates L1 sec 128!), port submits store 128 (t=5 < f=7 -> L2 merge, sec.fill=5, ready=6). W2 gets st1 c=6.
    # c=6: W2 loads 0 (.ca -> L1 MISS -> L2 hit ready=8); c=8: W2 loads 128 (.ca -> L1 MISS -> L2 hit ready=10), finishes c=10, retires c=11!
    cases.append(
        (
            "v5_l1d_store_invalidation_filled_and_queued",
            plan7,
            prof7,
            _output_v5(
                cycles=11,
                grids=[{"start": 0, "end": 11}],
                templates=[{"occupancy": 2, "limit": "warps", "stalls": _stalls(issued=7, dependency=21)}],
                ctas_per_sm=[1],
                peak_resident_ctas=1,
                memory=_memory_v5(
                    l1_merges=1,
                    l1_misses=4,
                    useful_bytes=84,
                    load_sectors=4,
                    store_sectors=2,
                    l2_hits=2,
                    l2_merges=2,
                    l2_misses=2,
                    dram_read_sectors=2,
                ),
            ),
        )
    )

    # 8. .cg load and cp_async completely bypass L1D (no read, no alloc, no invalidation, no L1 counters).
    plan8 = make_plan_v5(
        labels={"case": "v5_l1d_cg_and_cp_async_bypass"},
        buffers={"buf": make_buffer(0, 512)},
        templates={
            "T": make_template_v4(
                threads=32,
                panel_slots=1,
                roles=[
                    make_role(
                        1,
                        [
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=0), cache="ca", token="t0"),
                            op_load_v5(
                                bytes=4, lanes=1, address=make_address_v4(offset=0), cache="cg", after=["t0"], token="t1"
                            ),
                            op_panel_acquire(make_slot()),
                            op_cp_async(bytes=4, lanes=1, address=make_address_v4(offset=128), slot=make_slot()),
                            op_panel_commit(make_slot(), producers=1, readers=1),
                            op_panel_wait(make_slot()),
                            op_panel_release(make_slot()),
                            op_load_v5(
                                bytes=4, lanes=1, address=make_address_v4(offset=0), cache="ca", after=["t1"], token="t2"
                            ),
                            op_wait(["t2"]),
                        ],
                    )
                ],
            )
        },
        grids=[make_grid("g0", "T")],
    )
    # c=0: .ca(0) misses L1 & L2 -> ret c=14 (l1_misses=1, l2_misses=1).
    # c=14: .cg(0) bypasses L1, HITS L2 (t=15 -> ready=16, ret=16), panel_acquire passes!
    # c=15: cp_async(128) (no after=["t1"]!) grants -> bypasses L1, misses L2 (t=16, f=27, d=28, ret=29), commits (c=16).
    # c=29: panel_wait passes, releases (Free c=30), .ca(0) HITS L1D (l1_hits=1, ret 29+2=31)!
    # c=31: finishes -> retires c=32! Stalls: c=0 iss, c=1..13 dep(13), c=14 iss, c=15 iss, c=16..28 dep(13), c=29 iss, c=30 dep(1) -> iss=4, dep=27!
    cases.append(
        (
            "v5_l1d_cg_and_cp_async_bypass",
            plan8,
            prof4,
            _output_v5(
                cycles=32,
                grids=[{"start": 0, "end": 32}],
                templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=4, dependency=27)}],
                ctas_per_sm=[1],
                peak_resident_ctas=1,
                memory=_memory_v5(
                    l1_hits=1,
                    l1_misses=1,
                    useful_bytes=16,
                    load_sectors=3,
                    l2_hits=1,
                    l2_misses=2,
                    dram_read_sectors=2,
                ),
            ),
        )
    )

    # 9. active_lanes == 0 on .ca (0 L1 counters, now + unit.latency) AND active_ways == 0 fallback (all L1 misses).
    arr_z = write_array_bin(arrays_dir, "l1_z/z.bin", "int32", [1], [0])
    prof9 = make_profile_v4(
        sms=1,
        partitions_per_sm=1,
        units={"u0": {"scope": "partition", "count": 1, "interval": 1, "latency": 5}},
        rop_cycles=0,
        return_cycles=0,
        dram_latency_q16=4 * 65536,
        dram_service_q16=0,
        l1_smem_total_bytes=256,
        l1_sets=4,  # 4 * 128 = 512 > 256 -> active_ways == 0 even with 0 cta_smem!
        l1_ways=2,
        l1_hit_cycles=1,
    )
    plan9 = make_plan_v5(
        labels={"case": "v5_l1d_zero_lanes_and_zero_active_ways"},
        arrays={"z": arr_z},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                roles=[
                    make_role(
                        1,
                        [
                            op_load_v5(bytes=4, lanes=make_index("z"), cache="ca", token="tz"),
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=0), cache="ca", after=["tz"], token="t1"),
                            op_load_v5(bytes=4, lanes=1, address=make_address_v4(offset=0), cache="ca", after=["t1"], token="t2"),
                            op_wait(["t2"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    # c=0: zero-lane .ca -> ret at 0+5=5 (0 L1 counters).
    # c=5: load(0) active_ways=0 -> l1_misses=1, L2 miss [t=6, f=11, d=12, ret=13].
    # c=13: load(0) active_ways=0 -> l1_misses=2, L2 HIT [t=14, ready=15, ret=15] -> finish c=15 -> retire c=16!
    # Stalls: c=0 iss, c=1..4 dep(4), c=5 iss, c=6..12 dep(7), c=13 iss, c=14 dep(1) -> iss=3, dep=12!
    cases.append(
        (
            "v5_l1d_zero_lanes_and_zero_active_ways",
            plan9,
            prof9,
            _output_v5(
                cycles=16,
                grids=[{"start": 0, "end": 16}],
                templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=3, dependency=12)}],
                ctas_per_sm=[1],
                peak_resident_ctas=1,
                memory=_memory_v5(
                    l1_misses=2, useful_bytes=8, load_sectors=2, l2_hits=1, l2_misses=1, dram_read_sectors=1
                ),
            ),
        )
    )

    # 10. Partial-sector store invalidates ONLY its touched sector in a multi-sector L1 line.
    plan10 = make_plan_v5(
        labels={"case": "v5_l1d_store_invalidates_only_touched_sector"},
        buffers={"buf": make_buffer(0, 256)},
        templates={
            "T": make_template_v4(
                roles=[
                    make_role(
                        1,
                        [
                            op_load_v5(
                                bytes=4, lanes=2, address=make_address_v4(offset=0, lane=32), cache="ca", token="t0"
                            ),
                            op_store_v4(
                                bytes=4, lanes=1, address=make_address_v4(offset=4), after=["t0"], token="st"
                            ),
                            op_load_v5(
                                bytes=4,
                                lanes=2,
                                address=make_address_v4(offset=0, lane=32),
                                cache="ca",
                                after=["st"],
                                token="t1",
                            ),
                            op_wait(["t1"]),
                        ],
                    )
                ]
            )
        },
        grids=[make_grid("g0", "T")],
    )
    # Using prof4 (l1_ways=1, l1_sets=1, l1_hit_cycles=2, dram_latency=10):
    # c=0: t0 misses [0, 32] -> ret c=15; c=15: st invalidates ONLY sec 0 (ret c=17, sec 32 stays valid);
    # c=17: t1 Pass 1 HITS 32 (c=19), Pass 2 MISSES 0 (L2 hit ret c=19) -> finishes c=19, retires c=20.
    cases.append(
        (
            "v5_l1d_store_invalidates_only_touched_sector",
            plan10,
            prof4,
            _output_v5(
                cycles=20,
                grids=[{"start": 0, "end": 20}],
                templates=[{"occupancy": 4, "limit": "blocks", "stalls": _stalls(issued=3, dependency=16)}],
                ctas_per_sm=[1],
                peak_resident_ctas=1,
                memory=_memory_v5(
                    l1_hits=1,
                    l1_misses=3,
                    useful_bytes=20,
                    load_sectors=3,
                    store_sectors=1,
                    l2_hits=2,
                    l2_misses=2,
                    dram_read_sectors=2,
                ),
            ),
        )
    )
    return cases


def build_stage2b_hand_cases(arrays_dir: Path) -> list[tuple[str, dict, dict, dict]]:
    return [
        *_case_shared_resource_pool_pair(arrays_dir),
        _case_shuffle_multigroup_and_stalls(arrays_dir),
        *_case_shared_load_32b_strides_and_partial(arrays_dir),
        *_case_shared_load_128b_and_store_atomic(arrays_dir),
        *_case_l1d_mechanics(arrays_dir),
    ]


# ---------------------------------------------------------------------------
# Deterministic pseudo-random v5 generator
# ---------------------------------------------------------------------------

def _gen_random_v5_case(rng: random.Random, case_id: int, arrays_dir: Path) -> tuple[dict, dict]:
    """Generate one legal deterministic v5 (plan, profile) with resource sharing, bank conflicts and L1D."""
    sms = rng.randint(1, 2)
    partitions = rng.choice([1, 2, 4])
    reg_alloc_unit = 128
    regs_per_sm = reg_alloc_unit * 8 * partitions

    max_warps = rng.randint(3, 5)
    l1_sets = rng.choice([1, 2, 4])
    l1_ways = rng.randint(1, 3)
    l1_smem_total = rng.choice([128 * l1_sets * l1_ways, 128 * l1_sets * l1_ways + 256])
    smem_per_sm = l1_smem_total

    # 3 units possibly sharing 1 or 2 underlying resources.
    res_pool = rng.choice(["r0", "r1"])
    units = {
        "u0": {"scope": "partition", "count": rng.randint(1, 2), "interval": 1, "latency": 2, "resource": "u0"},
        "u1": {"scope": "sm", "count": 1, "interval": rng.randint(1, 2), "latency": rng.randint(3, 5), "resource": "sm_r0"},
        "u2": {
            "scope": "sm",
            "count": 1,
            "interval": rng.randint(2, 4),
            "latency": rng.randint(4, 7),
            "resource": "sm_r0" if res_pool == "r0" else "sm_r1",
        },
    }

    profile = make_profile_v4(
        core_mhz=rng.choice([1000, 1500, 2000]),
        sms=sms,
        partitions_per_sm=partitions,
        max_threads_per_block=max_warps * 32,
        max_blocks_per_sm=4,
        max_warps_per_sm=max_warps,
        regs_per_sm=regs_per_sm,
        reg_alloc_unit=reg_alloc_unit,
        smem_per_sm=smem_per_sm,
        smem_per_block_optin=smem_per_sm,
        smem_alloc_unit=128,
        cta_dispatch_q16=rng.choice([32768, 65536]),
        issue_per_partition=rng.randint(1, 2),
        arbitration=rng.choice(["oldest", "round_robin"]),
        units=units,
        l2_mhz=rng.choice([1000, 1200]),
        l2_partitions=rng.choice([1, 2]),
        l2_sets=rng.choice([1, 2, 4]),
        l2_ways=rng.randint(1, 2),
        l2_mshrs=rng.randint(1, 4),
        l2_merge_limit=rng.randint(1, 3),
        l2_lookup_queue=rng.randint(1, 4),
        rop_cycles=rng.randint(0, 1),
        return_cycles=rng.randint(0, 1),
        dram_latency_q16=rng.randint(1, 6) * 65536,
        dram_service_q16=rng.choice([0, 65536]),
        sm_sector_q16=rng.choice([16384, 65536, 90000]),
        sm_line_q16=rng.choice([0, 16384]),
        sm_queue_sectors=32,
        dram_row_window=rng.choice([0, 2]),
        l1_smem_total_bytes=l1_smem_total,
        l1_sets=l1_sets,
        l1_ways=l1_ways,
        l1_hit_cycles=rng.randint(1, 4),
    )

    arr_lanes = write_array_bin(
        arrays_dir,
        f"fuzz5_{case_id}/lanes.bin",
        "int32",
        [4],
        [rng.choice([0, 1, 7, 16, 32]) for _ in range(4)],
    )
    buffers = {"buf": make_buffer(0, 8192)}

    cta_warps = rng.randint(2, min(4, max_warps))
    threads = (cta_warps - 1) * 32 + rng.choice([8, 16, 32])
    static_smem = rng.choice([0, 128])
    tok_id = 0

    def next_tok() -> str:
        nonlocal tok_id
        tok_id += 1
        return f"tk{tok_id}"

    roles = []
    for _ in range(cta_warps):
        prog: list[dict[str, Any]] = []
        vis: list[str] = []
        for _ in range(rng.randint(2, 5)):
            kind = rng.choice(["shuffle", "shared_load", "shared_store", "atomic", "load_ca", "load_cg", "store"])
            after = rng.sample(vis, k=rng.randint(0, min(1, len(vis)))) if vis and rng.random() < 0.5 else []
            tok = next_tok() if rng.random() < 0.6 else None
            if kind == "shuffle":
                prog.append(op_shuffle(unit=rng.choice(["u0", "u1", "u2"]), n=rng.randint(1, 2), after=after, token=tok))
            elif kind in ("shared_load", "shared_store", "atomic"):
                nbytes = rng.choice([4, 8]) if kind == "atomic" else rng.choice([1, 2, 4, 8, 16])
                lanes_arg: int | dict[str, Any] = make_index("lanes", warp=0) if rng.random() < 0.4 else rng.choice([1, 8, 32])
                addr = make_smem_address(
                    offset=nbytes * rng.randint(0, 4),
                    warp=nbytes * rng.randint(0, 2),
                    lane=nbytes * rng.choice([0, 1, 2, 4, 8]),
                )
                builder = op_shared_load if kind == "shared_load" else (op_shared_store if kind == "shared_store" else op_atomic)
                prog.append(
                    builder(
                        unit=rng.choice(["u1", "u2"]),
                        bytes=nbytes,
                        lanes=lanes_arg,
                        n=rng.randint(1, 2),
                        address=addr,
                        after=after,
                        token=tok,
                    )
                )
            elif kind in ("load_ca", "load_cg"):
                nbytes = rng.choice([4, 8, 16])
                lanes_arg = make_index("lanes") if rng.random() < 0.4 else rng.choice([1, 4, 16])
                addr_g = make_address_v4(
                    offset=nbytes * rng.randint(0, 2),
                    warp=128,
                    lane=nbytes * rng.choice([0, 1, 4, 8]),
                )
                prog.append(
                    op_load_v5(
                        unit="u0",
                        bytes=nbytes,
                        lanes=lanes_arg,
                        address=addr_g,
                        cache="ca" if kind == "load_ca" else "cg",
                        after=after,
                        token=tok,
                    )
                )
            else:
                addr_g = make_address_v4(offset=0, warp=128, lane=16)
                prog.append(op_store_v4(unit="u0", bytes=16, lanes=rng.choice([1, 2, 4]), address=addr_g, after=after, token=tok))
            if tok is not None:
                vis.append(tok)
        roles.append(make_role(1, prog))

    plan = make_plan_v5(
        labels={"fuzz_v5": case_id},
        arrays={"lanes": arr_lanes},
        buffers=buffers,
        templates={"T0": make_template_v4(threads=threads, static_smem=static_smem, roles=roles)},
        grids=[make_grid("g0", "T0", ctas=rng.randint(1, 2))],
    )
    return plan, profile


# ---------------------------------------------------------------------------
# Reference-only v5 unit tests (run directly without requiring C++ / IR v5)
# ---------------------------------------------------------------------------

class TestStage2bV5Reference(unittest.TestCase):
    """Verify v5 small-step mechanics directly against reference_engine.py."""

    def test_hand_derived_v5_cases_reference(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, plan, prof, expected in build_stage2b_hand_cases(tmp_dir):
                with self.subTest(case=name):
                    lowered = serialize_v5_lowered(plan, prof)
                    actual = ref_run_lowered(lowered, arrays_dir=tmp_dir)
                    self.assertEqual(actual, expected)
                    self.assertEqual(_compact_json(actual), _compact_json(expected))
                    self.assertEqual(
                        list(actual["memory"].keys())[:3],
                        ["l1_hits", "l1_merges", "l1_misses"],
                    )
                    occ = ref_occupancy(lowered, arrays_dir=tmp_dir)
                    self.assertEqual(occ["schema"], "andante.sm120.occupancy.v1")

    def test_v5_60_random_fuzz_reference(self) -> None:
        rng = random.Random(20261212)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for i in range(60):
                plan, prof = _gen_random_v5_case(rng, i, tmp_dir)
                lowered = serialize_v5_lowered(plan, prof)
                out = ref_run(lowered, arrays_dir=tmp_dir)
                self.assertEqual(out["schema"], "andante.sm120.engine-output.v3")
                mem = out["memory"]
                self.assertEqual(mem["load_sectors"] + mem["store_sectors"], mem["l2_hits"] + mem["l2_merges"] + mem["l2_misses"])

    def test_v5_runtime_errors_and_deadlocks_reference(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            prof = make_profile_v4(
                sms=1,
                partitions_per_sm=2,
                units={"u_smem": {"scope": "sm", "count": 1, "interval": 1, "latency": 1, "resource": "u_smem"}},
                l1_smem_total_bytes=256,
                l1_sets=1,
                l1_ways=1,
                l1_hit_cycles=1,
            )
            # Negative runtime shared-memory address (from negative loop iteration or negative lanes=-1).
            arr_neg = write_array_bin(tmp_dir, "err/neg.bin", "int32", [1], [-1])
            plan_bad_lanes = make_plan_v5(
                arrays={"n": arr_neg},
                templates={
                    "T": make_template_v4(
                        roles=[make_role(1, [op_shared_load(unit="u_smem", lanes=make_index("n"))])]
                    )
                },
                grids=[make_grid("g", "T")],
            )
            with self.assertRaises(EngineError):
                ref_run(serialize_v5_lowered(plan_bad_lanes, prof), arrays_dir=tmp_dir)

            # Negative runtime shared-memory address constructed directly in lowered text inside valid range.
            # (Bypass static addr_min check via dynamic 0-max loop -> no, runtime addr < 0 only reachable if
            # lowered has negative addr with max_lanes=0? No, check negative runtime smem addr directly when
            # dynamic loop has [1] and addr negative -> actually static check already catches addr_min < 0!).
            # Test dynamic lanes=33 (> 32) on smem fails loudly at runtime:
            arr_33 = write_array_bin(tmp_dir, "err/l33.bin", "int32", [1], [33])
            plan_l33 = make_plan_v5(
                arrays={"l": arr_33},
                templates={
                    "T": make_template_v4(
                        roles=[make_role(1, [op_shared_load(unit="u_smem", lanes=make_index("l"))])]
                    )
                },
                grids=[make_grid("g", "T")],
            )
            with self.assertRaises(EngineError):
                ref_run(serialize_v5_lowered(plan_l33, prof), arrays_dir=tmp_dir)

            # Deadlock on barrier after W1 grants 1-cycle shared_load at c=0 reports exact deadlock cycle 1.
            plan_dl = make_plan_v5(
                templates={
                    "T": make_template_v4(
                        threads=64,
                        roles=[
                            make_role(1, [op_barrier(0, 2), op_shuffle(unit="u_smem")]),
                            make_role(1, [op_shared_load(unit="u_smem", lanes=1)]),
                        ],
                    )
                },
                grids=[make_grid("g", "T")],
            )
            with self.assertRaises(EngineError) as ctx:
                ref_run(serialize_v5_lowered(plan_dl, prof), arrays_dir=tmp_dir)
            self.assertIn("deadlock at cycle 1:", str(ctx.exception))


class TestStage2bV5CorruptionsReference(unittest.TestCase):
    """Verify strict lowered.v5 parsing & cross-version rejection rules."""

    def _corruptions(self, tmp_dir: Path) -> list[tuple[str, str, Path | None]]:
        arr_i32 = write_array_bin(tmp_dir, "arrs/i32.bin", "int32", [2], [1, 2])
        prof = make_profile_v4(
            sms=1,
            partitions_per_sm=2,
            units={
                "u0": {"scope": "sm", "count": 1, "interval": 1, "latency": 2, "resource": "pool"},
                "u1": {"scope": "sm", "count": 1, "interval": 2, "latency": 4, "resource": "pool"},
            },
            l1_smem_total_bytes=512,
            l1_sets=2,
            l1_ways=2,
            l1_hit_cycles=2,
        )
        base_plan = make_plan_v5(
            arrays={"a": arr_i32},
            buffers={"buf": make_buffer(0, 512)},
            templates={
                "T": make_template_v4(
                    threads=64,
                    roles=[
                        make_role(
                            1,
                            [
                                op_shuffle(unit="u0", token="ts"),
                                op_shared_load(
                                    unit="u1",
                                    bytes=4,
                                    lanes=make_index("a"),
                                    address=make_smem_address(offset=0, warp=0, lane=4),
                                    after=["ts"],
                                ),
                                op_atomic(unit="u1", bytes=4, lanes=4, address=make_smem_address(offset=0, lane=4)),
                            ],
                        ),
                        make_role(
                            1,
                            [op_load_v5(unit="u0", bytes=4, lanes=1, address=make_address_v4(offset=0), cache="ca")],
                        ),
                    ],
                )
            },
            grids=[make_grid("g0", "T")],
        )
        base_txt = serialize_v5_lowered(base_plan, prof)
        ref_run(base_txt, arrays_dir=tmp_dir)

        def must_replace(src: str, old: str, new: str) -> str:
            self.assertIn(old, src, f"Missing pattern {old!r}")
            out = src.replace(old, new, 1)
            self.assertNotEqual(out, src)
            return out

        cases: list[tuple[str, str, Path | None]] = [
            # l1 record rejections
            ("v5_missing_l1_record", must_replace(base_txt, "l1 512 2 2 2\n", ""), tmp_dir),
            ("v5_l1_misplaced_after_interval", must_replace(base_txt, "l1 512 2 2 2\ninterval 0\n", "interval 0\nl1 512 2 2 2\n"), tmp_dir),
            ("v5_l1_smem_neg", must_replace(base_txt, "l1 512 2 2 2", "l1 -1 2 2 2"), tmp_dir),
            ("v5_l1_sets_not_pow2", must_replace(base_txt, "l1 512 2 2 2", "l1 512 3 2 2"), tmp_dir),
            ("v5_l1_sets_gt_1024", must_replace(base_txt, "l1 512 2 2 2", "l1 512 2048 2 2"), tmp_dir),
            ("v5_l1_ways_0", must_replace(base_txt, "l1 512 2 2 2", "l1 512 2 0 2"), tmp_dir),
            ("v5_l1_ways_33", must_replace(base_txt, "l1 512 2 2 2", "l1 512 2 33 2"), tmp_dir),
            ("v5_l1_hit_cycles_0", must_replace(base_txt, "l1 512 2 2 2", "l1 512 2 2 0"), tmp_dir),
            # resource_id checks
            ("v5_unit_missing_resource_id", must_replace(base_txt, "unit 1 1 1 2 0", "unit 1 1 1 2"), tmp_dir),
            ("v5_unit_resource_id_oob", must_replace(base_txt, "unit 1 1 2 4 0", "unit 1 1 2 4 2"), tmp_dir),
            ("v5_unit_resource_id_gap", must_replace(base_txt, "unit 1 1 1 2 0\nunit 1 1 2 4 0", "unit 1 1 1 2 1\nunit 1 1 2 4 1"), tmp_dir),
            ("v5_unit_shared_resource_scope_mismatch", must_replace(base_txt, "unit 1 1 2 4 0", "unit 0 1 2 4 0"), tmp_dir),
            ("v5_unit_shared_resource_count_mismatch", must_replace(base_txt, "unit 1 1 2 4 0", "unit 1 2 2 4 0"), tmp_dir),
            # load d=1 when l1_smem_total_bytes==0, and bad d=2
            ("v5_load_ca_when_l1_smem_0", must_replace(base_txt, "l1 512 2 2 2", "l1 0 2 2 2"), tmp_dir),
            ("v5_load_bad_d2", must_replace(base_txt, "op 4 0 0 -1 1 0", "op 4 0 0 -1 2 0"), tmp_dir),
            # smem validation: bytes, lanes, alignment, negative addr, depth, atomic bytes=16
            ("v5_atomic_bytes_16_rejected", must_replace(base_txt, "op 14 1 1 -1 0 0\nsmem 4 0 4 0 0 4 0", "op 14 1 1 -1 0 0\nsmem 16 0 4 0 0 4 0"), tmp_dir),
            ("v5_atomic_bytes_2_rejected", must_replace(base_txt, "op 14 1 1 -1 0 0\nsmem 4 0 4 0 0 4 0", "op 14 1 1 -1 0 0\nsmem 2 0 4 0 0 4 0"), tmp_dir),
            ("v5_smem_unaligned_offset", must_replace(base_txt, "smem 4 0 4 0 0 4 0", "smem 4 0 4 2 0 4 0"), tmp_dir),
            ("v5_smem_unaligned_lane", must_replace(base_txt, "smem 4 0 4 0 0 4 0", "smem 4 0 4 0 0 2 0"), tmp_dir),
            ("v5_smem_negative_static_addr", must_replace(base_txt, "smem 4 0 4 0 0 4 0", "smem 4 0 4 -4 0 4 0"), tmp_dir),
            ("v5_smem_lanes_0_static", must_replace(base_txt, "smem 4 0 4 0 0 4 0", "smem 4 0 0 0 0 4 0"), tmp_dir),
            ("v5_smem_lanes_33_static", must_replace(base_txt, "smem 4 0 4 0 0 4 0", "smem 4 0 33 0 0 4 0"), tmp_dir),
            ("v5_smem_lanes_val_nonzero_idx", must_replace(base_txt, "smem 4 1 0 0 0 4 0", "smem 4 1 1 0 0 4 0"), tmp_dir),
            ("v5_smem_depth_mismatch", must_replace(base_txt, "smem 4 0 4 0 0 4 0", "smem 4 0 4 0 0 4 1 0"), tmp_dir),
            ("v5_shuffle_nonzero_d", must_replace(base_txt, "op 11 0 1 0 0 0", "op 11 0 1 0 1 0"), tmp_dir),
        ]

        # Cross-version v3/v4 rejection of v5 records & ops.
        v4_plan = make_plan_v5(
            buffers={"buf": make_buffer(0, 256)},
            templates={"T": make_template_v4(roles=[make_role(1, [op_load_v5(unit="u0", cache="cg")])])},
            grids=[make_grid("g", "T")],
        )
        v4_prof = make_profile_v4(sms=1, partitions_per_sm=1, units={"u0": {"scope": "sm", "count": 1, "interval": 1, "latency": 1, "resource": "u0"}})
        v4_base = must_replace(
            must_replace(
                must_replace(
                    serialize_v5_lowered(v4_plan, v4_prof),
                    "andante.sm120.lowered.v5",
                    "andante.sm120.lowered.v4",
                ),
                "l1 0 1 1 1\n",
                "",
            ),
            "unit 1 1 1 1 0\n",
            "unit 1 1 1 1\n",
        )
        # Check v4_base itself is valid!
        ref_run(v4_base)
        cases.append(("v4_rejects_l1_record", must_replace(v4_base, "interval 0\n", "l1 0 1 1 1\ninterval 0\n"), None))
        cases.append(("v4_rejects_5int_unit", must_replace(v4_base, "unit 1 1 1 1\n", "unit 1 1 1 1 0\n"), None))
        cases.append(("v4_rejects_load_d1", must_replace(v4_base, "op 4 0 0 -1 0 0", "op 4 0 0 -1 1 0"), None))
        cases.append(("v4_rejects_op11_shuffle", must_replace(v4_base, "op 4 0 0 -1 0 0\nmem 4 0 1 0 0 0 0 0 0", "op 11 0 1 -1 0 0"), None))
        cases.append(("v4_rejects_op12_shared_load", must_replace(v4_base, "op 4 0 0 -1 0 0\nmem 4 0 1 0 0 0 0 0 0", "op 12 0 1 -1 0 0\nsmem 4 0 1 0 0 0 0"), None))

        v3_base = must_replace(
            must_replace(
                must_replace(
                    must_replace(v4_base, "andante.sm120.lowered.v4", "andante.sm120.lowered.v3"),
                    "arrays 0\n",
                    "",
                ),
                "template 32 1 0 0 0 1 1",
                "template 32 1 0 0 1 1",
            ),
            "mem 4 0 1 0 0 0 0 0 0",
            "mem 4 1 0 0 0 0 0",
        )
        ref_run(v3_base)
        cases.append(("v3_rejects_l1_record", must_replace(v3_base, "interval 0\n", "l1 0 1 1 1\ninterval 0\n"), None))
        cases.append(("v3_rejects_5int_unit", must_replace(v3_base, "unit 1 1 1 1\n", "unit 1 1 1 1 0\n"), None))
        cases.append(("v3_rejects_load_d1", must_replace(v3_base, "op 4 0 0 -1 0 0", "op 4 0 0 -1 1 0"), None))
        cases.append(("v3_rejects_op11_shuffle", must_replace(v3_base, "op 4 0 0 -1 0 0\nmem 4 1 0 0 0 0 0", "op 11 0 1 -1 0 0"), None))
        cases.append(("v3_rejects_op14_atomic", must_replace(v3_base, "op 4 0 0 -1 0 0\nmem 4 1 0 0 0 0 0", "op 14 0 1 -1 0 0\nsmem 4 0 1 0 0 0 0"), None))
        return cases

    def test_corrupted_v5_and_cross_version_rejected_reference(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, bad_txt, arr_dir in self._corruptions(tmp_dir):
                with self.subTest(case=name):
                    with self.assertRaises(EngineError, msg=f"Reference accepted corrupted {name}"):
                        ref_parse_lowered(bad_txt, arrays_dir=arr_dir)
                    with self.assertRaises(EngineError, msg=f"Reference run accepted corrupted {name}"):
                        ref_run(bad_txt, arrays_dir=arr_dir)
                    with self.assertRaises(EngineError, msg=f"Reference occupancy accepted corrupted {name}"):
                        ref_occupancy(bad_txt, arrays_dir=arr_dir)


class TestStage2bV5IRLowering(unittest.TestCase):
    """Verify Python v5 plan/profile IR lowering matches reference serializer across all hand & fuzz cases."""

    def test_hand_derived_v5_cases_ir_lowering(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, plan, prof, expected in build_stage2b_hand_cases(tmp_dir):
                with self.subTest(case=name):
                    plan_path = tmp_dir / f"{name}_plan.json"
                    plan_path.write_text(json.dumps(plan), encoding="utf-8")
                    ir_lowered = lower(plan_path, prof)
                    self.assertEqual(ir_lowered, serialize_v5_lowered(plan, prof))
                    self.assertEqual(ref_run_lowered(ir_lowered, arrays_dir=tmp_dir), expected)

    def test_v5_60_random_fuzz_ir_lowering(self) -> None:
        rng = random.Random(20261212)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for i in range(60):
                plan, prof = _gen_random_v5_case(rng, i, tmp_dir)
                plan_path = tmp_dir / f"fuzz5_{i}_plan.json"
                plan_path.write_text(json.dumps(plan), encoding="utf-8")
                ir_lowered = lower(plan_path, prof)
                self.assertEqual(ir_lowered, serialize_v5_lowered(plan, prof))
                out = ref_run(ir_lowered, arrays_dir=tmp_dir)
                self.assertEqual(out["schema"], "andante.sm120.engine-output.v3")


class TestStage2bV5CppParity(unittest.TestCase):
    """Unconditional C++ sm120-engine v5 parity suite (runs once runtime/ v5 lands)."""

    def test_cpp_matches_reference_on_all_v5_hand_cases(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, plan, prof, expected in build_stage2b_hand_cases(tmp_dir):
                with self.subTest(case=name):
                    lowered = serialize_v5_lowered(plan, prof)
                    ref_out = ref_run(lowered, arrays_dir=tmp_dir)
                    self.assertEqual(ref_out, expected)
                    ref_occ = ref_occupancy(lowered, arrays_dir=tmp_dir)

                    run_p = _run_cpp_cli("run", lowered, tmp_dir, arrays_dir=tmp_dir, name=f"{name}.lowered")
                    self.assertEqual(run_p.returncode, 0, f"{name} C++ failed: {run_p.stderr}")
                    self.assertEqual(run_p.stdout.rstrip("\n"), _compact_json(ref_out))

                    occ_p = _run_cpp_cli("occupancy", lowered, tmp_dir, arrays_dir=tmp_dir, name=f"{name}.lowered")
                    self.assertEqual(occ_p.returncode, 0, occ_p.stderr)
                    self.assertEqual(occ_p.stdout.rstrip("\n"), _compact_json(ref_occ))

    def test_cpp_matches_reference_on_60_v5_fuzz_plans(self) -> None:
        _require_cpp(self)
        rng = random.Random(20261212)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for i in range(60):
                plan, prof = _gen_random_v5_case(rng, i, tmp_dir)
                lowered = serialize_v5_lowered(plan, prof)
                ref_bytes = _compact_json(ref_run(lowered, arrays_dir=tmp_dir))
                occ_bytes = _compact_json(ref_occupancy(lowered, arrays_dir=tmp_dir))

                run_p = _run_cpp_cli("run", lowered, tmp_dir, arrays_dir=tmp_dir, name=f"fuzz5_{i}.lowered")
                self.assertEqual(run_p.returncode, 0, f"Fuzz {i} C++ error: {run_p.stderr}\n{lowered}")
                self.assertEqual(run_p.stdout.rstrip("\n"), ref_bytes)

                occ_p = _run_cpp_cli("occupancy", lowered, tmp_dir, arrays_dir=tmp_dir, name=f"fuzz5_{i}.lowered")
                self.assertEqual(occ_p.returncode, 0)
                self.assertEqual(occ_p.stdout.rstrip("\n"), occ_bytes)

    def test_cpp_rejects_all_v5_corruptions(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            corruptions = TestStage2bV5CorruptionsReference()._corruptions(tmp_dir)
            for name, bad_txt, arr_dir in corruptions:
                with self.subTest(case=name):
                    proc = _run_cpp_cli("run", bad_txt, tmp_dir, arrays_dir=arr_dir, name=f"bad_{name}.lowered")
                    self.assertEqual(proc.returncode, 2, f"C++ accepted corrupted {name}")
                    self.assertEqual(proc.stdout, "")
                    self.assertTrue(bool(proc.stderr.strip()))


if __name__ == "__main__":
    unittest.main()

"""Unit, C++ parity, fuzz, invariance, error, prediction and scaling tests for SM120 engine."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from ..predict import predict_plan as run_predict
from .engine_fixtures import (
    all_valid_fixtures,
    deadlock_fixtures,
    fixture_cross_stream_and_same_stream,
    fixture_grid_skip_backfill,
    fixture_mem_dirty_eviction_writeback,
    fixture_mem_hit_after_miss,
    fixture_mem_xor7_vs_linear_pair,
    fixture_mixed_template_partition_placement,
    fixture_occupancy_tie_break,
    lower_fixture,
    make_address,
    make_buffer,
    make_grid,
    make_plan,
    make_profile,
    make_role,
    make_template,
    op_barrier,
    op_issue,
    op_load,
    op_loop,
    op_store,
    op_wait,
)
from .reference_engine import (
    EngineError,
    HASH_LINEAR,
    HASH_XOR7,
    LoweredMemory,
    l2_map_address,
    occupancy as ref_occupancy,
    run as ref_run,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNTIME_DIR = REPO_ROOT / "model" / "sm120" / "runtime"
BUILD_SCRIPT = RUNTIME_DIR / "build.sh"
ENGINE_BIN = RUNTIME_DIR / "build" / "sm120-engine"

_CPP_BUILT = False
_CPP_SKIP_REASON: str | None = None


def _has_cpp_compiler() -> bool:
    for compiler in ("c++", "g++", "clang++"):
        if shutil.which(compiler) is not None:
            return True
    return False


def setUpModule() -> None:
    global _CPP_BUILT, _CPP_SKIP_REASON
    if not BUILD_SCRIPT.is_file():
        _CPP_SKIP_REASON = f"Missing C++ build script at {BUILD_SCRIPT}"
        return
    if not _has_cpp_compiler():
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


def _require_cpp(test: unittest.TestCase) -> None:
    if not _CPP_BUILT:
        test.skipTest(_CPP_SKIP_REASON or "sm120-engine binary not built")


def _compact_json(obj: object) -> str:
    return json.dumps(obj, separators=(",", ":"))


def _run_cpp_cli(
    cmd: str,
    lowered_text: str,
    tmp_dir: Path,
    name: str = "input.lowered",
) -> subprocess.CompletedProcess[str]:
    path = tmp_dir / name
    path.write_text(lowered_text, encoding="utf-8")
    return subprocess.run(
        [str(ENGINE_BIN), cmd, str(path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _rename_plan_labels_and_ids(plan: dict) -> dict:
    """Return a copy of plan with permuted labels, renamed IDs (order preserved) and renamed tokens."""
    out = copy.deepcopy(plan)
    out["labels"] = {
        "renamed": True,
        "notes": ["permuted", "metadata", "does", "not", "matter"],
        "original_keys_reversed": list(reversed(list(out["labels"].keys()))),
    }

    # Rename buffers preserving sorted ID order so buffer indices remain identical.
    sorted_buf_ids = sorted(out["buffers"].keys())
    buf_map = {bid: f"renamed_buf_{i:03d}" for i, bid in enumerate(sorted_buf_ids)}
    out["buffers"] = {buf_map[bid]: copy.deepcopy(out["buffers"][bid]) for bid in sorted_buf_ids}

    tmpl_map = {tid: f"renamed_tmpl_{i:03d}" for i, tid in enumerate(out["templates"])}
    new_templates = {}
    for tid, tmpl in out["templates"].items():
        new_tmpl = copy.deepcopy(tmpl)
        for r_idx, role in enumerate(new_tmpl["roles"]):
            tok_counter = [0]

            def rewrite_ops(ops: list[dict], scope_map: dict[str, str]) -> list[dict]:
                rewritten: list[dict] = []
                for op in ops:
                    kind = op["op"]
                    if kind == "issue":
                        new_after = [scope_map[t] for t in op["after"]]
                        if op["token"] is None:
                            new_tok = None
                        else:
                            new_tok = f"r{r_idx}_tk_{tok_counter[0]}"
                            tok_counter[0] += 1
                            scope_map[op["token"]] = new_tok
                        rewritten.append(
                            op_issue(unit=op["unit"], n=op["n"], after=new_after, token=new_tok)
                        )
                    elif kind in ("load", "store"):
                        new_after = [scope_map[t] for t in op["after"]]
                        if op["token"] is None:
                            new_tok = None
                        else:
                            new_tok = f"r{r_idx}_tk_{tok_counter[0]}"
                            tok_counter[0] += 1
                            scope_map[op["token"]] = new_tok
                        builder = op_load if kind == "load" else op_store
                        rewritten.append(
                            builder(
                                unit=op["unit"],
                                buffer=buf_map[op["buffer"]],
                                bytes=op["bytes"],
                                lanes=op["lanes"],
                                address=copy.deepcopy(op["address"]),
                                after=new_after,
                                token=new_tok,
                            )
                        )
                    elif kind == "wait":
                        rewritten.append(op_wait([scope_map[t] for t in op["tokens"]]))
                    elif kind == "barrier":
                        rewritten.append(op_barrier(op["id"], op["warps"]))
                    elif kind == "loop":
                        inner_map = dict(scope_map)
                        rewritten.append(op_loop(op["count"], rewrite_ops(op["body"], inner_map)))
                return rewritten

            role["program"] = rewrite_ops(role["program"], {})
        new_templates[tmpl_map[tid]] = new_tmpl
    out["templates"] = new_templates

    grid_map = {g["id"]: f"renamed_grid_{i:03d}" for i, g in enumerate(out["grids"])}
    new_grids = []
    for g in out["grids"]:
        new_grids.append(
            make_grid(
                grid_map[g["id"]],
                tmpl_map[g["template"]],
                stream=g["stream"],
                after=[grid_map[a] for a in g["after"]],
                ctas=g["ctas"],
            )
        )
    out["grids"] = new_grids
    return out


def _generate_random_mem_op(
    rng: random.Random,
    *,
    unit_names: list[str],
    buf_ids: list[str],
    buf_sizes: dict[str, int],
    visible: list[str],
    tok_counter: list[int],
    local_tokens: list[str],
    max_ctas: int,
    role_first_warp: int,
    role_warps: int,
    role_min_active_threads: int,
    wide_mem_mode: bool,
    loop_counts: list[int],
) -> dict:
    """Construct a legal load or full-sector store within buffer affine bounds."""
    unit = rng.choice(unit_names)
    buf_id = rng.choice(buf_ids)
    buf_bytes = buf_sizes[buf_id]

    valid_store_bytes = [b for b in (2, 4, 8, 16) if (role_min_active_threads * b) % 32 == 0]
    can_store = bool(valid_store_bytes) and buf_bytes >= 32
    is_store = can_store and rng.random() < (0.45 if role_min_active_threads < 32 else 0.35)

    if is_store:
        nbytes = rng.choice(valid_store_bytes)
        lanes_per_sec = 32 // nbytes
        max_groups = 32 // lanes_per_sec
        lanes = lanes_per_sec * rng.randint(1, min(4, max_groups))
        lane_coef = nbytes
        align = 32
    else:
        nbytes = rng.choice([1, 2, 4, 8, 16])
        lanes = 32 if (wide_mem_mode and rng.random() < 0.7) else rng.randint(1, 32)
        align = nbytes
        if wide_mem_mode and rng.random() < 0.7:
            lane_coef = 32
        else:
            lane_choices = [0, 0, nbytes, 32, -nbytes, -32] if nbytes <= 8 else [0, 0, 16, 32, -16, -32]
            lane_coef = rng.choice(lane_choices)

    cta_coef = rng.choice([0, align, 2 * align, -align])
    warp_coef = rng.choice([0, align, 2 * align, -align])
    loop_coefs = [rng.choice([0, align, 2 * align, -align]) for _ in loop_counts]

    def extrema(c_coef: int, w_coef: int, l_coef: int, lp_coefs: list[int]) -> tuple[int, int]:
        lo = 0
        hi = 0
        terms = [
            (c_coef, 0, max_ctas - 1),
            (w_coef, role_first_warp, role_first_warp + role_warps - 1),
            (l_coef, 0, lanes - 1),
            *((coef, 0, cnt - 1) for coef, cnt in zip(lp_coefs, loop_counts)),
        ]
        for coef, v_min, v_max in terms:
            if coef >= 0:
                lo += coef * v_min
                hi += coef * v_max
            else:
                lo += coef * v_max
                hi += coef * v_min
        return lo, hi

    lo_rel, hi_rel = extrema(cta_coef, warp_coef, lane_coef, loop_coefs)
    span_needed = hi_rel - lo_rel + nbytes
    if span_needed > buf_bytes:
        # Shrink stride coefficients so the access always fits inside the buffer.
        cta_coef = 0
        warp_coef = 0
        loop_coefs = [0 for _ in loop_counts]
        if is_store:
            lanes = lanes_per_sec
        else:
            max_lanes_fit = max(1, min(lanes, buf_bytes // max(nbytes, abs(lane_coef) or nbytes)))
            lanes = max_lanes_fit
        lo_rel, hi_rel = extrema(cta_coef, warp_coef, lane_coef, loop_coefs)
        if hi_rel - lo_rel + nbytes > buf_bytes:
            lane_coef = 0
            lo_rel, hi_rel = 0, 0

    off_min = ((-lo_rel) + align - 1) // align * align
    off_max = ((buf_bytes - nbytes - hi_rel) // align) * align
    if off_min > off_max:
        offset = ((-lo_rel) + align - 1) // align * align
        buf_sizes[buf_id] = max(buf_bytes, offset + hi_rel + nbytes)
    else:
        offset = rng.randint(off_min // align, off_max // align) * align

    after = (
        rng.sample(visible, k=rng.randint(0, min(2, len(visible))))
        if visible and rng.random() < 0.55
        else []
    )
    if rng.random() < 0.7:
        tok_name = f"t{tok_counter[0]}"
        tok_counter[0] += 1
        local_tokens.append(tok_name)
    else:
        tok_name = None

    addr = make_address(offset=offset, cta=cta_coef, warp=warp_coef, lane=lane_coef, loop=loop_coefs)
    if is_store:
        return op_store(unit=unit, buffer=buf_id, bytes=nbytes, lanes=lanes, address=addr, after=after, token=tok_name)
    return op_load(unit=unit, buffer=buf_id, bytes=nbytes, lanes=lanes, address=addr, after=after, token=tok_name)


def _generate_random_program(
    rng: random.Random,
    *,
    unit_names: list[str],
    buf_ids: list[str],
    buf_sizes: dict[str, int],
    checkpoints: list[tuple],
    outer_tokens: list[str],
    tok_counter: list[int],
    depth: int,
    max_ops: int,
    max_ctas: int,
    role_first_warp: int,
    role_warps: int,
    role_min_active_threads: int,
    wide_mem_mode: bool,
    loop_counts: list[int],
) -> list[dict]:
    """Generate a legal random op list for one role with issue, wait, barrier, loop, load and store."""
    ops: list[dict] = []
    local_tokens: list[str] = []
    cp_idx = 0
    num_ops = rng.randint(1 if wide_mem_mode and depth == 0 else 0, max_ops)

    def emit_checkpoint(cp: tuple) -> None:
        visible = outer_tokens + local_tokens
        if cp[0] == "bar":
            _, bid, bwarps = cp
            ops.append(op_barrier(bid, bwarps))
        elif cp[0] == "loop_bar":
            _, count, inner_cps = cp
            body = _generate_random_program(
                rng,
                unit_names=unit_names,
                buf_ids=buf_ids,
                buf_sizes=buf_sizes,
                checkpoints=inner_cps,
                outer_tokens=visible,
                tok_counter=tok_counter,
                depth=depth + 1,
                max_ops=3,
                max_ctas=max_ctas,
                role_first_warp=role_first_warp,
                role_warps=role_warps,
                role_min_active_threads=role_min_active_threads,
                wide_mem_mode=wide_mem_mode,
                loop_counts=loop_counts + [count],
            )
            ops.append(op_loop(count, body))

    for step in range(num_ops):
        if cp_idx < len(checkpoints) and rng.random() < 0.4:
            emit_checkpoint(checkpoints[cp_idx])
            cp_idx += 1

        visible = outer_tokens + local_tokens
        choices = ["mem", "mem"] if wide_mem_mode else ["issue", "mem", "mem"]
        if visible:
            choices.append("wait")
        if depth < 2 and not wide_mem_mode:
            choices.append("loop")
        kind = rng.choice(choices)

        if kind == "issue":
            unit = rng.choice(unit_names)
            n = rng.randint(1, 3)
            after = (
                rng.sample(visible, k=rng.randint(0, min(2, len(visible))))
                if visible and rng.random() < 0.6
                else []
            )
            if rng.random() < 0.65:
                tok_name = f"t{tok_counter[0]}"
                tok_counter[0] += 1
                local_tokens.append(tok_name)
            else:
                tok_name = None
            ops.append(op_issue(unit=unit, n=n, after=after, token=tok_name))
        elif kind == "mem":
            ops.append(
                _generate_random_mem_op(
                    rng,
                    unit_names=unit_names,
                    buf_ids=buf_ids,
                    buf_sizes=buf_sizes,
                    visible=visible,
                    tok_counter=tok_counter,
                    local_tokens=local_tokens,
                    max_ctas=max_ctas,
                    role_first_warp=role_first_warp,
                    role_warps=role_warps,
                    role_min_active_threads=role_min_active_threads,
                    wide_mem_mode=wide_mem_mode,
                    loop_counts=loop_counts,
                )
            )
        elif kind == "wait":
            tokens = rng.sample(visible, k=rng.randint(1, min(3, len(visible))))
            ops.append(op_wait(tokens))
        else:
            count = rng.randint(1, 3)
            body = _generate_random_program(
                rng,
                unit_names=unit_names,
                buf_ids=buf_ids,
                buf_sizes=buf_sizes,
                checkpoints=[],
                outer_tokens=visible,
                tok_counter=tok_counter,
                depth=depth + 1,
                max_ops=3,
                max_ctas=max_ctas,
                role_first_warp=role_first_warp,
                role_warps=role_warps,
                role_min_active_threads=role_min_active_threads,
                wide_mem_mode=wide_mem_mode,
                loop_counts=loop_counts + [count],
            )
            ops.append(op_loop(count, body))

        if depth == 0 and kind == "loop" and rng.random() < 0.25:
            sibling_name = f"sib_{step}"
            ops.append(
                op_loop(
                    rng.randint(1, 2),
                    [op_issue(rng.choice(unit_names), n=1, token=sibling_name), op_wait([sibling_name])],
                )
            )
            ops.append(
                op_loop(
                    1,
                    [op_issue(rng.choice(unit_names), n=1, token=sibling_name)],
                )
            )

    while cp_idx < len(checkpoints):
        emit_checkpoint(checkpoints[cp_idx])
        cp_idx += 1

    return ops


def _generate_random_legal_case(
    rng: random.Random,
    case_id: int,
    *,
    allow_deadlock: bool = False,
) -> tuple[dict, dict]:
    """Generate one legal random (plan, profile) v2 pair with memory ops and small L2 geometry."""
    wide_mem_mode = (not allow_deadlock) and (rng.random() < 0.2)
    core_mhz, l2_mhz = rng.choice([
        (1000, 1000),
        (2000, 1000),
        (1000, 2000),
        (2895, 2317),
        (2550, 2000),
        (1777, 1013),
        (1500, 1200),
    ])
    sms = 1 if wide_mem_mode else rng.randint(1, 3)
    partitions = rng.choice([2, 4]) if wide_mem_mode else rng.choice([1, 2, 3, 4])
    reg_alloc_unit = rng.choice([128, 256])
    regs_per_part = reg_alloc_unit * rng.randint(4, 12)
    regs_per_sm = regs_per_part * partitions

    smem_alloc_unit = rng.choice([128, 256])
    smem_reserved = rng.choice([0, smem_alloc_unit])
    smem_per_sm = rng.randint(4, 16) * smem_alloc_unit + smem_reserved
    smem_per_block_optin = smem_per_sm

    max_blocks = rng.randint(2, 5) if wide_mem_mode else rng.randint(1, 5)
    max_warps = rng.randint(8, 12) if wide_mem_mode else rng.randint(4, 8)
    barriers_per_cta = rng.randint(1, 4)

    use_xor7 = rng.random() < 0.30
    if use_xor7:
        l2_partitions = 128
        l2_sets = 256
        l2_hash = "xor7"
    else:
        l2_partitions = rng.choice([1, 2, 4])
        l2_sets = rng.choice([1, 2, 4])
        l2_hash = "linear"

    num_units = 1 if wide_mem_mode else rng.randint(1, 3)
    units: dict[str, dict] = {}
    for u_i in range(num_units):
        interval = 1 if wide_mem_mode else rng.randint(1, 3)
        latency = interval + (0 if wide_mem_mode else rng.randint(0, 4))
        units[f"u{u_i}"] = {
            "scope": "partition" if wide_mem_mode else rng.choice(["partition", "sm"]),
            "count": 4 if wide_mem_mode else rng.randint(1, 2),
            "interval": interval,
            "latency": latency,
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
        max_regs_per_thread=128,
        reg_alloc_unit=reg_alloc_unit,
        smem_per_sm=smem_per_sm,
        smem_per_block_optin=smem_per_block_optin,
        smem_reserved_per_block=smem_reserved,
        smem_alloc_unit=smem_alloc_unit,
        barriers_per_cta=barriers_per_cta,
        grid_launch_cycles=rng.randint(0, 2),
        cta_launch_cycles=rng.randint(0, 2),
        cta_dispatch_per_cycle=rng.randint(1, 4),
        issue_per_partition=4 if wide_mem_mode else rng.randint(1, 3),
        barrier_release_cycles=rng.randint(0, 2),
        arbitration=rng.choice(["oldest", "round_robin"]),
        units=units,
        l2_mhz=l2_mhz,
        dram_mhz=rng.choice([1000, 2500]),
        l2_partitions=l2_partitions,
        l2_sets=l2_sets,
        l2_ways=rng.randint(1, 2),
        l2_mshrs=rng.randint(1, 3),
        l2_merge_limit=rng.randint(1, 3),
        l2_lookup_queue=rng.randint(1, 3),
        l2_hash=l2_hash,
        dram_channels=rng.choice([1, 2]),
        rop_cycles=rng.randint(0, 2),
        return_cycles=rng.randint(0, 2),
        dram_latency_q16=rng.randint(0, 6) * 65536 + rng.choice([0, 1, 32768]),
        dram_service_q16=rng.randint(0, 2) * 65536 + rng.choice([0, 16384]),
        sm_sectors_per_cycle=1 if wide_mem_mode else rng.randint(1, 4),
        sm_queue_sectors=32 if wide_mem_mode else rng.choice([32, 36]),
    )

    num_bufs = rng.randint(1, 3)
    buf_ids = [f"b{i}" for i in range(num_bufs)]
    if wide_mem_mode:
        buf_sizes = {bid: rng.choice([4096, 16384, 65536]) for bid in buf_ids}
    else:
        buf_sizes = {bid: rng.choice([256, 512, 1024, 4096]) for bid in buf_ids}

    num_templates = 1 if wide_mem_mode else rng.randint(1, 3)
    tmpl_ids = [f"T{t_i}" for t_i in range(num_templates)]
    num_grids = max(num_templates, rng.randint(1, 4))
    chosen_tmpls = list(tmpl_ids)
    while len(chosen_tmpls) < num_grids:
        chosen_tmpls.append(rng.choice(tmpl_ids))
    rng.shuffle(chosen_tmpls)

    grid_ctas = [rng.randint(1, 4) for _ in range(num_grids)]
    max_ctas_by_tmpl = {tid: 1 for tid in tmpl_ids}
    for tid, ctas in zip(chosen_tmpls, grid_ctas):
        if ctas > max_ctas_by_tmpl[tid]:
            max_ctas_by_tmpl[tid] = ctas

    templates: dict[str, dict] = {}
    for tid in tmpl_ids:
        cta_warps = rng.randint(4, min(8, max_warps)) if wide_mem_mode else rng.randint(1, min(4, max_warps))
        if cta_warps > 1 and rng.random() < 0.4:
            partial_threads = rng.choice([1, 2, 4, 7, 8, 12, 16, 17, 24, 31])
            threads = (cta_warps - 1) * 32 + partial_threads
        else:
            threads = cta_warps * 32

        warps_needed_per_part = (cta_warps + partitions - 1) // partitions
        max_rpw = (regs_per_part // warps_needed_per_part // reg_alloc_unit) * reg_alloc_unit
        max_rpt = max(1, min(128, max_rpw // 32))
        regs_pt = rng.randint(1, max_rpt)

        max_req_smem = max(0, smem_per_sm - smem_reserved)
        total_req_smem = rng.randint(0, max_req_smem)
        static_smem = rng.randint(0, total_req_smem)
        dynamic_smem = total_req_smem - static_smem

        role_warps: list[int] = []
        rem = cta_warps
        while rem > 0:
            take = rem if len(role_warps) == 2 else rng.randint(1, rem)
            role_warps.append(take)
            rem -= take

        role_checkpoints: list[list[tuple]] = [[] for _ in role_warps]
        min_bars = 1 if (allow_deadlock and len(role_warps) >= 2 and barriers_per_cta >= 1) else 0
        num_bars = 0 if wide_mem_mode else rng.randint(min_bars, min(2, barriers_per_cta))
        for bid in rng.sample(range(barriers_per_cta), k=num_bars):
            participants = [
                r_idx for r_idx in range(len(role_warps)) if rng.random() < 0.7
            ]
            if not participants:
                participants = [rng.randrange(len(role_warps))]
            if allow_deadlock and len(role_warps) >= 2 and len(participants) == len(role_warps) and rng.random() < 0.5:
                participants.pop()
            participant_warps = sum(role_warps[r_idx] for r_idx in participants)
            if allow_deadlock and participant_warps < cta_warps and rng.random() < 0.6:
                bwarps = rng.randint(participant_warps + 1, cta_warps)
            else:
                bwarps = participant_warps

            if rng.random() < 0.55 or (allow_deadlock and len(participants) >= 2):
                loop_count = rng.randint(1, 3)
                cp: tuple = ("loop_bar", loop_count, [("bar", bid, bwarps)])
            else:
                cp = ("bar", bid, bwarps)
            for r_idx in participants:
                if allow_deadlock and cp[0] == "loop_bar" and rng.random() < 0.35:
                    role_checkpoints[r_idx].append(("loop_bar", rng.randint(1, 3), [("bar", bid, bwarps)]))
                else:
                    role_checkpoints[r_idx].append(cp)

        roles = []
        role_first_warp = 0
        for r_idx, r_w in enumerate(role_warps):
            role_last_warp = role_first_warp + r_w - 1
            if (threads % 32 != 0) and (role_last_warp == cta_warps - 1):
                role_min_active_threads = threads % 32
            else:
                role_min_active_threads = 32
            prog = _generate_random_program(
                rng,
                unit_names=unit_names,
                buf_ids=buf_ids,
                buf_sizes=buf_sizes,
                checkpoints=role_checkpoints[r_idx],
                outer_tokens=[],
                tok_counter=[0],
                depth=0,
                max_ops=4,
                max_ctas=max_ctas_by_tmpl[tid],
                role_first_warp=role_first_warp,
                role_warps=r_w,
                role_min_active_threads=role_min_active_threads,
                wide_mem_mode=wide_mem_mode,
                loop_counts=[],
            )
            roles.append(make_role(r_w, prog))
            role_first_warp += r_w

        templates[tid] = make_template(
            threads=threads,
            regs_per_thread=regs_pt,
            static_smem=static_smem,
            dynamic_smem=dynamic_smem,
            roles=roles,
        )

    # Pack buffers non-overlapping with 256-byte alignment, frequently at high bases up to (1<<46).
    if rng.random() < 0.35:
        cursor_base = rng.choice([1 << 42, (1 << 46) - (1 << 24), 1 << 46])
    else:
        cursor_base = 0
    buffers: dict[str, dict[str, int]] = {}
    for bid in buf_ids:
        aligned_size = ((buf_sizes[bid] + 255) // 256) * 256
        if cursor_base + aligned_size > (1 << 47):
            cursor_base = (1 << 46) - (1 << 24)
        buffers[bid] = make_buffer(cursor_base, aligned_size)
        cursor_base += aligned_size + rng.choice([0, 256, 4096])

    grids: list[dict] = []
    for g_i in range(num_grids):
        after_count = rng.randint(0, min(2, g_i)) if g_i > 0 else 0
        after = [f"g{idx}" for idx in sorted(rng.sample(range(g_i), k=after_count))]
        grids.append(
            make_grid(
                f"g{g_i}",
                chosen_tmpls[g_i],
                stream=rng.randint(0, 2),
                after=after,
                ctas=grid_ctas[g_i],
            )
        )

    plan = make_plan(labels={"fuzz_id": case_id}, buffers=buffers, templates=templates, grids=grids)
    return plan, profile


class TestL2AddressMapping(unittest.TestCase):
    """Hand-computed spot checks for linear and xor7 L2 partition/set mapping."""

    def _mem(self, *, l2_partitions: int, l2_sets: int, l2_hash: int) -> LoweredMemory:
        return LoweredMemory(
            l2_mhz=1000,
            l2_partitions=l2_partitions,
            l2_sets=l2_sets,
            l2_ways=1,
            l2_mshrs=1,
            l2_merge_limit=1,
            l2_lookup_queue=1,
            l2_hash=l2_hash,
            dram_channels=1,
            rop_cycles=0,
            return_cycles=0,
            dram_latency_q16=0,
            dram_service_q16=0,
            sm_sectors_per_cycle=4,
            sm_queue_sectors=32,
        )

    def test_linear_mapping_spot_checks(self) -> None:
        cfg = self._mem(l2_partitions=4, l2_sets=8, l2_hash=HASH_LINEAR)
        # partition = (A >> 7) & 3, set = (A >> 9) & 7
        self.assertEqual(l2_map_address(cfg, 0), (0, 0))
        self.assertEqual(l2_map_address(cfg, 96), (0, 0))
        self.assertEqual(l2_map_address(cfg, 128), (1, 0))
        self.assertEqual(l2_map_address(cfg, 512), (0, 1))
        self.assertEqual(l2_map_address(cfg, (3 << 7) | (5 << 9)), (3, 5))

        cfg128 = self._mem(l2_partitions=128, l2_sets=256, l2_hash=HASH_LINEAR)
        self.assertEqual(l2_map_address(cfg128, 1 << 42), (0, 0))
        self.assertEqual(l2_map_address(cfg128, (1 << 42) + (1 << 22)), (0, 0))

    def test_xor7_mapping_spot_checks(self) -> None:
        cfg = self._mem(l2_partitions=128, l2_sets=256, l2_hash=HASH_XOR7)
        # Hand-derived from memory.md formulas:
        # A=0 -> a=0, seed=0, fold=0 -> p=0; line=0, b=0, fold2=0 -> s=0
        self.assertEqual(l2_map_address(cfg, 0), (0, 0))
        # A=128 -> a=0, seed=1, fold=0 -> p=1; line=0 -> s=0
        self.assertEqual(l2_map_address(cfg, 128), (1, 0))
        # A=256 -> a=1, seed=8, fold=0, p=(8^0^1^0^8)&127=1; line=0 -> s=0
        self.assertEqual(l2_map_address(cfg, 256), (1, 0))
        # A=4096 -> a=16, seed=0, fold=0, p=(16^2^128)&127=18; line=1, b=0 -> s=1
        self.assertEqual(l2_map_address(cfg, 4096), (18, 1))
        # A=1<<42 -> a=(1<<34)&u32=0 -> p=0; line=1<<28, b=1<<20 -> fold2&255=128^32^8^4^2=174 -> s=174
        self.assertEqual(l2_map_address(cfg, 1 << 42), (0, 174))
        # A=(1<<46)+128 -> a=0, seed=1 -> p=1; line=1<<32 (u64!), b=1<<24 -> fold2&255=128^64^32=224 -> s=224
        self.assertEqual(l2_map_address(cfg, (1 << 46) + 128), (1, 224))
        # A=(1<<42)+(1<<22) -> a=16384 -> p=124 (avoids partition 0 conflict)
        self.assertEqual(l2_map_address(cfg, (1 << 42) + (1 << 22))[0], 124)


class TestReferenceFixtures(unittest.TestCase):
    """Verify the pure-Python reference engine against hand-derived fixture outputs."""

    def test_valid_fixtures_match_hand_derivations(self) -> None:
        for case in all_valid_fixtures():
            with self.subTest(case=case.name):
                lowered = lower_fixture(case.plan, case.profile)
                actual = ref_run(lowered)
                self.assertIsNotNone(case.expected)
                self.assertEqual(actual, case.expected)
                self.assertEqual(_compact_json(actual), _compact_json(case.expected))

                occ = ref_occupancy(lowered)
                expected_occ = {
                    "schema": "andante.sm120.occupancy.v1",
                    "templates": [
                        {"occupancy": t["occupancy"], "limit": t["limit"]}
                        for t in case.expected["templates"]  # type: ignore[index]
                    ],
                }
                self.assertEqual(occ, expected_occ)
                self.assertEqual(_compact_json(occ), _compact_json(expected_occ))

    def test_wave_break_170sm_ratio(self) -> None:
        """Confirm 168 vs 172 CTAs on 170 SMs produces a >2x wave break from admission alone."""
        cases = {c.name: c for c in all_valid_fixtures()}
        out_168 = ref_run(lower_fixture(cases["wave_break_170sm_168ctas"].plan, cases["wave_break_170sm_168ctas"].profile))
        out_172 = ref_run(lower_fixture(cases["wave_break_170sm_172ctas"].plan, cases["wave_break_170sm_172ctas"].profile))
        self.assertEqual(out_168["cycles"], 4)
        self.assertEqual(out_172["cycles"], 9)
        self.assertGreater(out_172["cycles"] / out_168["cycles"], 2.0)

    def test_deadlock_fixtures_raise(self) -> None:
        for case in deadlock_fixtures():
            with self.subTest(case=case.name):
                lowered = lower_fixture(case.plan, case.profile)
                with self.assertRaises(EngineError) as ctx:
                    ref_run(lowered)
                self.assertIn(case.expected_error or "deadlock at cycle", str(ctx.exception))


class TestCppParity(unittest.TestCase):
    """Compare C++ sm120-engine stdout byte-for-byte against the Python reference."""

    def test_cpp_matches_reference_on_all_fixtures(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for case in all_valid_fixtures():
                with self.subTest(case=case.name):
                    lowered = lower_fixture(case.plan, case.profile)
                    expected_run_bytes = _compact_json(ref_run(lowered))
                    expected_occ_bytes = _compact_json(ref_occupancy(lowered))

                    run_proc = _run_cpp_cli("run", lowered, tmp_dir, f"{case.name}.lowered")
                    self.assertEqual(
                        run_proc.returncode,
                        0,
                        f"{case.name} run failed (rc={run_proc.returncode}): {run_proc.stderr}",
                    )
                    self.assertEqual(run_proc.stderr, "")
                    self.assertTrue(run_proc.stdout.endswith("\n"))
                    self.assertEqual(run_proc.stdout[:-1], expected_run_bytes)

                    occ_proc = _run_cpp_cli("occupancy", lowered, tmp_dir, f"{case.name}.lowered")
                    self.assertEqual(
                        occ_proc.returncode,
                        0,
                        f"{case.name} occupancy failed (rc={occ_proc.returncode}): {occ_proc.stderr}",
                    )
                    self.assertEqual(occ_proc.stderr, "")
                    self.assertTrue(occ_proc.stdout.endswith("\n"))
                    self.assertEqual(occ_proc.stdout[:-1], expected_occ_bytes)

    def test_cpp_matches_reference_on_200_fuzz_plans(self) -> None:
        _require_cpp(self)
        rng = random.Random(20261210)
        with TemporaryDirectory() as tmp:
            lowered_path = Path(tmp) / "fuzz.lowered"
            for i in range(200):
                plan, profile = _generate_random_legal_case(rng, i)
                lowered = lower_fixture(plan, profile)
                ref_bytes = _compact_json(ref_run(lowered))
                occ_bytes = _compact_json(ref_occupancy(lowered))

                lowered_path.write_text(lowered, encoding="utf-8")
                run_proc = subprocess.run(
                    [str(ENGINE_BIN), "run", str(lowered_path)],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    run_proc.returncode,
                    0,
                    f"Fuzz case {i} C++ failed (rc={run_proc.returncode}): {run_proc.stderr}\n{lowered}",
                )
                self.assertEqual(
                    run_proc.stdout.rstrip("\n"),
                    ref_bytes,
                    f"Fuzz case {i} run mismatch:\nlowered:\n{lowered}",
                )

                occ_proc = subprocess.run(
                    [str(ENGINE_BIN), "occupancy", str(lowered_path)],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(occ_proc.returncode, 0)
                self.assertEqual(
                    occ_proc.stdout.rstrip("\n"),
                    occ_bytes,
                    f"Fuzz case {i} occupancy mismatch:\nlowered:\n{lowered}",
                )

    def test_cpp_matches_reference_on_mixed_deadlock_fuzz(self) -> None:
        _require_cpp(self)
        rng = random.Random(20261211)
        with TemporaryDirectory() as tmp:
            lowered_path = Path(tmp) / "fuzz_deadlock.lowered"
            for i in range(40):
                plan, profile = _generate_random_legal_case(rng, i, allow_deadlock=True)
                lowered = lower_fixture(plan, profile)
                lowered_path.write_text(lowered, encoding="utf-8")

                ref_err: str | None = None
                ref_bytes: str | None = None
                try:
                    ref_bytes = _compact_json(ref_run(lowered))
                except EngineError as exc:
                    ref_err = str(exc)

                proc = subprocess.run(
                    [str(ENGINE_BIN), "run", str(lowered_path)],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if ref_err is not None:
                    self.assertEqual(proc.returncode, 2, f"Fuzz deadlock {i} C++ rc={proc.returncode}:\n{lowered}")
                    self.assertEqual(proc.stdout, "")
                    prefix = ref_err.split(":", 1)[0] + ":"
                    self.assertIn(prefix, proc.stderr, f"Fuzz deadlock {i} cycle mismatch: ref={ref_err!r}, cpp={proc.stderr!r}\n{lowered}")
                else:
                    self.assertEqual(proc.returncode, 0, f"Fuzz case {i} C++ error: {proc.stderr}\n{lowered}")
                    self.assertEqual(proc.stdout.rstrip("\n"), ref_bytes)

    def test_predict_smoke_matches_reference(self) -> None:
        _require_cpp(self)
        case = fixture_mem_dirty_eviction_writeback()
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            plan_path = tmp_dir / "plan.json"
            prof_path = tmp_dir / "profile.json"
            plan_path.write_text(json.dumps(case.plan), encoding="utf-8")
            prof_path.write_text(json.dumps(case.profile), encoding="utf-8")

            pred = run_predict(plan_path, prof_path, engine_path=ENGINE_BIN)
            self.assertEqual(pred["schema"], "andante.sm120.prediction.v2")
            ref_out = ref_run(lower_fixture(case.plan, case.profile))
            for key in ("cycles", "grids", "templates", "ctas_per_sm", "peak_resident_ctas", "memory"):
                self.assertEqual(pred[key], ref_out[key])


class TestLabelPermutationInvariance(unittest.TestCase):
    """Renaming labels, buffers, template IDs, grid IDs and tokens leaves lowered plan and predictions identical."""

    def _cases(self) -> list:
        return [
            fixture_grid_skip_backfill(),
            fixture_occupancy_tie_break(),
            fixture_cross_stream_and_same_stream(),
            fixture_mixed_template_partition_placement(),
            fixture_mem_hit_after_miss(),
            fixture_mem_dirty_eviction_writeback(),
            *fixture_mem_xor7_vs_linear_pair(),
        ]

    def test_label_and_id_renaming_invariance_reference(self) -> None:
        for case in self._cases():
            with self.subTest(case=case.name):
                renamed_plan = _rename_plan_labels_and_ids(case.plan)
                orig_lowered = lower_fixture(case.plan, case.profile)
                renamed_lowered = lower_fixture(renamed_plan, case.profile)
                self.assertEqual(orig_lowered, renamed_lowered)
                self.assertEqual(_compact_json(ref_run(orig_lowered)), _compact_json(ref_run(renamed_lowered)))

    def test_label_and_id_renaming_invariance_cpp(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for case in self._cases():
                with self.subTest(case=case.name):
                    renamed_plan = _rename_plan_labels_and_ids(case.plan)
                    orig_lowered = lower_fixture(case.plan, case.profile)
                    renamed_lowered = lower_fixture(renamed_plan, case.profile)
                    p1 = _run_cpp_cli("run", orig_lowered, tmp_dir, f"{case.name}_orig.lowered")
                    p2 = _run_cpp_cli("run", renamed_lowered, tmp_dir, f"{case.name}_ren.lowered")
                    self.assertEqual(p1.returncode, 0)
                    self.assertEqual(p2.returncode, 0)
                    self.assertEqual(p1.stdout, p2.stdout)


class TestErrorsAndDeadlock(unittest.TestCase):
    """Verify exit code 2 and error messages on deadlock, partial-sector store and corrupted lowered files."""

    def _corruptions(self) -> list[tuple[str, str]]:
        base_case = fixture_cross_stream_and_same_stream()
        valid_lowered = lower_fixture(base_case.plan, base_case.profile)
        valid_lines = valid_lowered.strip().split("\n")

        def lower_simple(
            ops: list[dict],
            *,
            threads: int = 32,
            roles: list[dict] | None = None,
            grids: list[dict] | None = None,
            buffers: dict[str, dict[str, int]] | None = None,
            profile: dict | None = None,
        ) -> str:
            if roles is None:
                roles = [make_role(1, ops)]
            if grids is None:
                grids = [make_grid("g", "T")]
            if buffers is None:
                buffers = {}
            if profile is None:
                profile = make_profile()
            return lower_fixture(
                make_plan(
                    buffers=buffers,
                    templates={"T": make_template(threads=threads, roles=roles)},
                    grids=grids,
                ),
                profile,
            )

        mem_sample = lower_simple(
            [op_load(buffer="buf", bytes=4, lanes=1, address=make_address())],
            buffers={"buf": make_buffer(0, 256)},
        )
        two_bufs_sample = lower_simple(
            [],
            buffers={"b0": make_buffer(0, 512), "b1": make_buffer(512, 256)},
        )
        loop_mem_sample = lower_simple(
            [op_loop(2, [op_load(buffer="buf", bytes=4, lanes=1, address=make_address(loop=[4]))])],
            buffers={"buf": make_buffer(0, 256)},
        )

        return [
            ("empty_file", ""),
            ("bad_header", "\n".join(["wrong.header.v2", *valid_lines[1:]]) + "\n"),
            ("missing_end", "\n".join(valid_lines[:-1]) + "\n"),
            ("trailing_garbage", valid_lowered + "extra 1 2 3\n"),
            ("unknown_tag", valid_lowered.replace("units ", "bogus ")),
            ("wrong_profile_fields", "\n".join([valid_lines[0], valid_lines[1] + " 99", *valid_lines[2:]]) + "\n"),
            ("bad_warp_size", valid_lowered.replace(" 32 ", " 64 ", 1)),
            (
                "non_divisible_regs",
                lower_simple([], profile=make_profile(partitions_per_sm=2, regs_per_sm=2048)).replace(" 2048 ", " 2049 ", 1),
            ),
            (
                "out_of_range_unit_idx",
                lower_simple([op_issue("u0")]).replace("op 0 0 1 -1 0 0", "op 0 5 1 -1 0 0"),
            ),
            (
                "out_of_range_grid_after",
                lower_simple([]).replace("grid 0 0 1 0", "grid 0 0 1 1 0"),
            ),
            ("double_space", valid_lowered.replace("units ", "units  ", 1)),
            (
                "negative_token_dep",
                lower_simple([op_issue("u0", token="t"), op_wait(["t"])]).replace("op 1 0 0 -1 0 1 0", "op 1 0 0 -1 0 1 -1"),
            ),
            (
                "barrier_warps_gt_cta_warps",
                lower_simple([op_barrier(0, 1)]).replace("op 2 0 1 -1 0 0", "op 2 0 2 -1 0 0"),
            ),
            (
                "duplicate_deps_wait",
                lower_simple([op_issue("u0", token="t"), op_wait(["t"])]).replace("op 1 0 0 -1 0 1 0", "op 1 0 0 -1 0 2 0 0"),
            ),
            (
                "duplicate_deps_issue",
                lower_simple([op_issue("u0", token="t"), op_issue("u0", after=["t"])]).replace("op 0 0 1 -1 0 1 0", "op 0 0 1 -1 0 2 0 0"),
            ),
            (
                "duplicate_grid_after",
                lower_simple([], grids=[make_grid("g0", "T"), make_grid("g1", "T", after=["g0"])]).replace(
                    "grid 0 0 1 1 0", "grid 0 0 1 2 0 0"
                ),
            ),
            (
                "slot_redefined",
                lower_simple([op_issue("u0", token="t0"), op_issue("u0", token="t1")]).replace("op 0 0 1 1 0 0", "op 0 0 1 0 0 0"),
            ),
            (
                "forward_reference",
                lower_simple([op_issue("u0", token="t0"), op_wait(["t0"])])
                .replace("op 0 0 1 0 0 0\nop 1 0 0 -1 0 1 0", "op 1 0 0 -1 0 1 0\nop 0 0 1 0 0 0"),
            ),
            (
                "self_reference",
                lower_simple([op_issue("u0", token="t0")]).replace("op 0 0 1 0 0 0", "op 0 0 1 0 0 1 0"),
            ),
            (
                "slot_used_after_loop",
                lower_simple([op_loop(1, [op_issue("u0", token="t0")]), op_issue("u0")]).replace(
                    "op 0 0 1 -1 0 0", "op 1 0 0 -1 0 1 0"
                ),
            ),
            (
                "non_contiguous_role_ops_gap",
                lower_simple(
                    [],
                    threads=64,
                    roles=[make_role(1, [op_issue("u0")]), make_role(1, [op_issue("u0")])],
                ).replace("role 1 0 1\nrole 1 1 1", "role 1 0 1\nrole 1 0 1"),
            ),
            (
                "non_contiguous_role_ops_order",
                lower_simple(
                    [],
                    threads=64,
                    roles=[make_role(1, [op_issue("u0")]), make_role(1, [op_issue("u0")])],
                ).replace("role 1 0 1\nrole 1 1 1", "role 1 1 1\nrole 1 0 1"),
            ),
            (
                "integer_gt_int32_max",
                lower_simple([]).replace("grid 0 0 1 0", "grid 0 0 2147483648 0"),
            ),
            (
                "barriers_per_cta_gt_1024",
                lower_simple([], profile=make_profile(barriers_per_cta=1024)).replace(" 1024 ", " 1025 ", 1),
            ),
            # v2 memory-record and buffer/mem corruptions
            ("missing_memory_record", "\n".join([valid_lines[0], valid_lines[1], *valid_lines[3:]]) + "\n"),
            ("bad_l2_mhz_low", valid_lowered.replace("memory 1000 ", "memory 99 ", 1)),
            ("l2_partitions_not_pow2", valid_lowered.replace("memory 1000 4 4 ", "memory 1000 3 4 ", 1)),
            ("l2_sets_not_pow2", valid_lowered.replace("memory 1000 4 4 ", "memory 1000 4 5 ", 1)),
            ("l2_ways_gt_31", valid_lowered.replace("memory 1000 4 4 2 ", "memory 1000 4 4 32 ", 1)),
            ("l2_mshrs_gt_255", valid_lowered.replace("memory 1000 4 4 2 4 ", "memory 1000 4 4 2 256 ", 1)),
            ("xor7_wrong_geometry", valid_lowered.replace("memory 1000 4 4 2 4 4 4 0 ", "memory 1000 4 4 2 4 4 4 1 ", 1)),
            ("sm_queue_lt_32", valid_lowered.replace(" 4 32\n", " 4 31\n", 1)),
            ("buffer_unaligned_base", mem_sample.replace("buffer 0 256", "buffer 128 256")),
            ("buffer_zero_bytes", mem_sample.replace("buffer 0 256", "buffer 0 0")),
            ("buffer_exceeds_2_47", mem_sample.replace("buffer 0 256", f"buffer {1 << 47} 256")),
            ("overlapping_buffers", two_bufs_sample.replace("buffer 512 256", "buffer 256 256")),
            ("load_missing_mem_record", mem_sample.replace("mem 4 1 0 0 0 0 0\n", "")),
            ("mem_bad_bytes", mem_sample.replace("mem 4 1 0 0 0 0 0", "mem 3 1 0 0 0 0 0")),
            ("mem_bad_lanes_33", mem_sample.replace("mem 4 1 0 0 0 0 0", "mem 4 33 0 0 0 0 0")),
            ("mem_unaligned_offset", mem_sample.replace("mem 4 1 0 0 0 0 0", "mem 4 1 2 0 0 0 0")),
            ("mem_unaligned_lane_coeff", mem_sample.replace("mem 4 1 0 0 0 0 0", "mem 4 1 0 0 0 2 0")),
            ("mem_depth_mismatch_top", mem_sample.replace("mem 4 1 0 0 0 0 0", "mem 4 1 0 0 0 0 1 0")),
            ("mem_depth_mismatch_loop", loop_mem_sample.replace("mem 4 1 0 0 0 0 1 4", "mem 4 1 0 0 0 0 0")),
            ("mem_out_of_bounds_high", mem_sample.replace("mem 4 1 0 0 0 0 0", "mem 4 1 256 0 0 0 0")),
            ("mem_out_of_bounds_negative", mem_sample.replace("mem 4 1 0 0 0 0 0", "mem 4 1 -4 0 0 0 0")),
            ("mem_coeff_gt_2_47", mem_sample.replace("mem 4 1 0 0 0 0 0", f"mem 4 1 {(1 << 47) + 4} 0 0 0 0")),
            # Follow-up reader & leading-zero corruptions
            (
                "unused_template",
                lower_fixture(
                    make_plan(
                        templates={
                            "T0": make_template(roles=[make_role(1, [])]),
                            "T1": make_template(roles=[make_role(1, [])]),
                        },
                        grids=[make_grid("g0", "T0"), make_grid("g1", "T1")],
                    ),
                    make_profile(),
                ).replace("grid 0 1 1 0", "grid 0 0 1 0"),
            ),
            ("leading_zero_int", valid_lowered.replace("units 1\n", "units 01\n", 1)),
            ("leading_zero_mem_offset", mem_sample.replace("mem 4 1 0 0 0 0 0", "mem 4 1 -00 0 0 0 0")),
            ("dram_channels_0", valid_lowered.replace(" 4 4 2 4 4 4 0 1 ", " 4 4 2 4 4 4 0 0 ", 1)),
            ("l2_merge_limit_0", valid_lowered.replace(" 4 4 2 4 4 4 0 1 ", " 4 4 2 4 0 4 0 1 ", 1)),
            ("l2_lookup_queue_0", valid_lowered.replace(" 4 4 2 4 4 4 0 1 ", " 4 4 2 4 4 0 0 1 ", 1)),
            (
                "negative_dram_latency_q16",
                valid_lowered.replace(f" {10 * 65536} {2 * 65536} ", f" -1 {2 * 65536} ", 1),
            ),
            ("negative_rop_cycles", valid_lowered.replace(" 1 1 1 655360 ", " -1 1 655360 ", 1)),
            ("mem_nonzero_d", mem_sample.replace("op 4 0 0 -1 0 0", "op 4 0 0 -1 1 0")),
            ("mem_bytes_32", mem_sample.replace("mem 4 1 0 0 0 0 0", "mem 32 1 0 0 0 0 0")),
            ("mem_negative_lanes", mem_sample.replace("mem 4 1 0 0 0 0 0", "mem 4 -1 0 0 0 0 0")),
        ]

    def test_cpp_deadlock_exit_2(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for case in deadlock_fixtures():
                with self.subTest(case=case.name):
                    lowered = lower_fixture(case.plan, case.profile)
                    proc = _run_cpp_cli("run", lowered, tmp_dir, f"{case.name}.lowered")
                    self.assertEqual(proc.returncode, 2)
                    self.assertEqual(proc.stdout, "")
                    self.assertIn(case.expected_error or "deadlock at cycle", proc.stderr)

    def test_partial_sector_store_rejected_both(self) -> None:
        plan = make_plan(
            buffers={"buf": make_buffer(0, 256)},
            templates={
                "T": make_template(
                    roles=[make_role(1, [op_issue(), op_store(buffer="buf", bytes=4, lanes=1, address=make_address())])]
                )
            },
            grids=[make_grid("g", "T")],
        )
        lowered = lower_fixture(plan, make_profile())
        expected_msg = "unsupported partial-sector store at template 0 role 0 op 1"

        with self.assertRaises(EngineError) as ctx:
            ref_run(lowered)
        self.assertIn(expected_msg, str(ctx.exception))

        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            proc = _run_cpp_cli("run", lowered, Path(tmp), "partial_store.lowered")
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(proc.stdout, "")
            self.assertIn(expected_msg, proc.stderr)

    def test_partial_sector_store_stalls_before_grant(self) -> None:
        """Partial-sector store check happens at grant, after dependency and memory_queue stalls."""
        profile = make_profile(
            sms=1,
            partitions_per_sm=4,
            sm_sectors_per_cycle=1,
            sm_queue_sectors=32,
            units={
                "u_fast": {"scope": "partition", "count": 1, "interval": 1, "latency": 2},
                "u_slow": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
            },
        )
        # Variant 1: Role 0 partial store stalls on dependency (c=1) then memory_queue (c=2..7), fails at grant (c=8).
        plan_single = make_plan(
            buffers={"buf": make_buffer(0, 2048)},
            templates={
                "T": make_template(
                    threads=64,
                    roles=[
                        make_role(
                            1,
                            [
                                op_issue(unit="u_fast", token="t0"),
                                op_store(
                                    unit="u_fast",
                                    buffer="buf",
                                    bytes=4,
                                    lanes=8,
                                    address=make_address(lane=32),
                                    after=["t0"],
                                ),
                            ],
                        ),
                        make_role(
                            1,
                            [op_load(unit="u_fast", buffer="buf", bytes=4, lanes=32, address=make_address(lane=32))],
                        ),
                    ],
                )
            },
            grids=[make_grid("g", "T")],
        )
        # Variant 2: Role 2 (1-sector partial store after lat=4) fits in queue at c=4 BEFORE Role 0 (8-sector, c=8),
        # proving Role 0 was NOT rejected during its dependency (c=1) or memory_queue (c=2..3) stalls.
        plan_race = make_plan(
            buffers={"buf": make_buffer(0, 2048)},
            templates={
                "T": make_template(
                    threads=96,
                    roles=[
                        make_role(
                            1,
                            [
                                op_issue(unit="u_fast", token="t0"),
                                op_store(
                                    unit="u_fast",
                                    buffer="buf",
                                    bytes=4,
                                    lanes=8,
                                    address=make_address(lane=32),
                                    after=["t0"],
                                ),
                            ],
                        ),
                        make_role(
                            1,
                            [op_load(unit="u_fast", buffer="buf", bytes=4, lanes=32, address=make_address(lane=32))],
                        ),
                        make_role(
                            1,
                            [
                                op_issue(unit="u_slow", token="t2"),
                                op_store(
                                    unit="u_slow",
                                    buffer="buf",
                                    bytes=4,
                                    lanes=1,
                                    address=make_address(),
                                    after=["t2"],
                                ),
                            ],
                        ),
                    ],
                )
            },
            grids=[make_grid("g", "T")],
        )
        for label, plan, expected_msg in (
            ("role0_grant_after_stalls", plan_single, "unsupported partial-sector store at template 0 role 0 op 1"),
            ("role2_wins_grant_race", plan_race, "unsupported partial-sector store at template 0 role 2 op 1"),
        ):
            with self.subTest(variant=label):
                lowered = lower_fixture(plan, profile)
                with self.assertRaises(EngineError) as ctx:
                    ref_run(lowered)
                self.assertIn(expected_msg, str(ctx.exception))

                _require_cpp(self)
                with TemporaryDirectory() as tmp:
                    proc = _run_cpp_cli("run", lowered, Path(tmp), f"{label}.lowered")
                    self.assertEqual(proc.returncode, 2)
                    self.assertEqual(proc.stdout, "")
                    self.assertIn(expected_msg, proc.stderr)

    def test_partial_sector_store_deadlock_before_grant(self) -> None:
        """A partial-sector store behind a deadlocked barrier fails with deadlock, not partial-store error."""
        plan = make_plan(
            buffers={"buf": make_buffer(0, 256)},
            templates={
                "T": make_template(
                    threads=64,
                    roles=[
                        make_role(1, [op_barrier(0, 2), op_store(buffer="buf", bytes=4, lanes=1, address=make_address())]),
                        make_role(1, [op_issue()]),
                    ],
                )
            },
            grids=[make_grid("g", "T")],
        )
        lowered = lower_fixture(plan, make_profile())
        with self.assertRaises(EngineError) as ctx:
            ref_run(lowered)
        self.assertIn("deadlock at cycle 1:", str(ctx.exception))
        self.assertNotIn("partial-sector store", str(ctx.exception))

        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            proc = _run_cpp_cli("run", lowered, Path(tmp), "partial_store_deadlock.lowered")
            self.assertEqual(proc.returncode, 2)
            self.assertEqual(proc.stdout, "")
            self.assertIn("deadlock at cycle 1:", proc.stderr)
            self.assertNotIn("partial-sector store", proc.stderr)

    def test_corrupted_lowered_files_rejected_reference(self) -> None:
        for label, bad_text in self._corruptions():
            with self.subTest(corruption=label):
                with self.assertRaises(EngineError):
                    ref_run(bad_text)
                with self.assertRaises(EngineError):
                    ref_occupancy(bad_text)

    def test_corrupted_lowered_files_rejected_cpp(self) -> None:
        _require_cpp(self)
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for label, bad_text in self._corruptions():
                with self.subTest(corruption=label):
                    for cmd in ("run", "occupancy"):
                        proc = _run_cpp_cli(cmd, bad_text, tmp_dir, f"bad_{label}.lowered")
                        self.assertEqual(
                            proc.returncode,
                            2,
                            f"{label} ({cmd}) expected exit 2, got {proc.returncode}; stdout={proc.stdout!r}",
                        )
                        self.assertEqual(proc.stdout, "")
                        self.assertTrue(proc.stderr.strip(), f"{label} ({cmd}) missing stderr message")


class TestScalingBoundedMemory(unittest.TestCase):
    """Verify increasing CTAs at fixed occupancy keeps C++ runtime fast and peak RSS bounded."""

    def test_100k_ctas_bounded_rss_and_runtime(self) -> None:
        _require_cpp(self)
        profile = make_profile(
            sms=170,
            partitions_per_sm=4,
            max_blocks_per_sm=1,
            max_warps_per_sm=8,
            regs_per_sm=16384,
            cta_dispatch_per_cycle=256,
        )

        def measure_child(ctas: int, tmp_dir: Path) -> tuple[dict, int, float]:
            plan = make_plan(
                labels={"scaling_ctas": ctas},
                templates={"T": make_template(threads=32, roles=[make_role(1, [op_issue("u0", n=2)])])},
                grids=[make_grid("g0", "T", ctas=ctas)],
            )
            lowered = lower_fixture(plan, profile)
            lpath = tmp_dir / f"scale_{ctas}.lowered"
            lpath.write_text(lowered, encoding="utf-8")

            probe_code = (
                "import resource, subprocess, sys, time\n"
                "t0 = time.monotonic()\n"
                "p = subprocess.run(sys.argv[1:], capture_output=True, text=True)\n"
                "dt = time.monotonic() - t0\n"
                "rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss\n"
                "if p.returncode != 0:\n"
                "    sys.stderr.write(p.stderr)\n"
                "    sys.exit(p.returncode)\n"
                "print(f'{rss}\\t{dt:.6f}\\t{p.stdout.strip()}')\n"
            )
            res = subprocess.run(
                [sys.executable, "-B", "-c", probe_code, str(ENGINE_BIN), "run", str(lpath)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"Scaling {ctas} CTAs failed: {res.stderr}")
            rss_s, dt_s, out_json = res.stdout.strip().split("\t", 2)
            return json.loads(out_json), int(rss_s), float(dt_s)

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_1k, rss_1k, _ = measure_child(1_000, tmp_dir)
            out_100k, rss_100k, dt_100k = measure_child(100_000, tmp_dir)

        self.assertEqual(sum(out_1k["ctas_per_sm"]), 1_000)
        self.assertEqual(sum(out_100k["ctas_per_sm"]), 100_000)
        self.assertEqual(out_1k["peak_resident_ctas"], 170)
        self.assertEqual(out_100k["peak_resident_ctas"], 170)
        self.assertEqual(out_100k["templates"][0]["stalls"]["issued"], 200_000)
        self.assertEqual(out_100k["cycles"], 589 * 3 - 1)
        self.assertLess(dt_100k, 10.0, f"100k CTA simulation took too long: {dt_100k:.2f}s")
        self.assertLessEqual(
            rss_100k,
            max(rss_1k * 2, rss_1k + (16 * 1024 * 1024 if sys.platform == "darwin" else 16 * 1024)),
            f"Peak RSS grew excessively from 1k ({rss_1k}) to 100k ({rss_100k}) CTAs",
        )


if __name__ == "__main__":
    unittest.main()

"""Independent cycle-by-cycle reference engine for andante.sm120.lowered.v3."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import heapq
import json
import re
import sys
from typing import Any

LOWERED_HEADER = "andante.sm120.lowered.v3"
OUTPUT_SCHEMA = "andante.sm120.engine-output.v2"
OCCUPANCY_SCHEMA = "andante.sm120.occupancy.v1"

OP_ISSUE = 0
OP_WAIT = 1
OP_BARRIER = 2
OP_LOOP = 3
OP_LOAD = 4
OP_STORE = 5

SCOPE_PARTITION = 0
SCOPE_SM = 1

ARB_OLDEST = 0
ARB_ROUND_ROBIN = 1

HASH_LINEAR = 0
HASH_XOR7 = 1

_INT_RE = re.compile(r"^(?:0|-?[1-9][0-9]*)$")
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1
_MAX_ADDR = 1 << 47
_MAX_BARRIERS_PER_CTA = 1024
_VALID_MEM_BYTES = frozenset({1, 2, 4, 8, 16})


class EngineError(ValueError):
    """Raised on malformed lowered plans, invalid semantics or deadlock."""


@dataclass(frozen=True)
class LoweredProfile:
    core_mhz: int
    sms: int
    partitions_per_sm: int
    warp_size: int
    max_threads_per_block: int
    max_blocks_per_sm: int
    max_warps_per_sm: int
    regs_per_sm: int
    max_regs_per_thread: int
    reg_alloc_unit: int
    smem_per_sm: int
    smem_per_block_optin: int
    smem_reserved_per_block: int
    smem_alloc_unit: int
    barriers_per_cta: int
    grid_launch_cycles: int
    cta_launch_cycles: int
    cta_dispatch_q16: int
    issue_per_partition: int
    barrier_release_cycles: int
    arbitration: int
    barrier_cycles_per_warp: int
    graph_launch_cycles: int


@dataclass(frozen=True)
class LoweredMemory:
    l2_mhz: int
    l2_partitions: int
    l2_sets: int
    l2_ways: int
    l2_mshrs: int
    l2_merge_limit: int
    l2_lookup_queue: int
    l2_hash: int
    dram_channels: int
    rop_cycles: int
    return_cycles: int
    dram_latency_q16: int
    dram_service_q16: int
    sm_sector_q16: int
    sm_line_q16: int
    sm_queue_sectors: int
    l2_writeback_entries: int
    dram_banks: int
    dram_row_bytes: int
    dram_row_miss_q16: int
    dram_row_window: int


@dataclass(frozen=True)
class LoweredUnit:
    scope: int
    count: int
    interval: int
    latency: int


@dataclass(frozen=True)
class LoweredBuffer:
    base: int
    bytes: int


@dataclass(frozen=True)
class LoweredMemSpec:
    bytes: int
    lanes: int
    offset: int
    cta: int
    warp: int
    lane: int
    depth: int
    loop_coeffs: tuple[int, ...]


@dataclass(frozen=True)
class LoweredOp:
    kind: int
    a: int
    b: int
    c: int
    d: int
    deps: tuple[int, ...]
    mem: LoweredMemSpec | None = None


@dataclass(frozen=True)
class LoweredRole:
    warps: int
    first_op: int
    op_count: int


@dataclass(frozen=True)
class _MemCheckRecord:
    op_idx: int
    buffer_idx: int
    mem: LoweredMemSpec
    role_first_warp: int
    role_warps: int
    loop_counts: tuple[int, ...]


@dataclass(frozen=True)
class LoweredTemplate:
    threads: int
    regs_per_thread: int
    static_smem: int
    dynamic_smem: int
    roles: tuple[LoweredRole, ...]
    ops: tuple[LoweredOp, ...]
    warps: int
    reg_per_warp: int
    cta_regs: int
    cta_smem: int
    occupancy: int
    limit: str
    loop_tokens: dict[int, tuple[int, ...]]


@dataclass(frozen=True)
class LoweredGrid:
    stream: int
    template: int
    ctas: int
    after: tuple[int, ...]


@dataclass(frozen=True)
class LoweredPlan:
    profile: LoweredProfile
    memory: LoweredMemory
    interval_graph_launch: bool
    units: tuple[LoweredUnit, ...]
    buffers: tuple[LoweredBuffer, ...]
    templates: tuple[LoweredTemplate, ...]
    grids: tuple[LoweredGrid, ...]


def _parse_int(token: str, context: str, *, min_val: int = _INT32_MIN, max_val: int = _INT32_MAX) -> int:
    if not _INT_RE.match(token):
        raise EngineError(f"Expected canonical integer in {context}, got {token!r}")
    val = int(token)
    if val < min_val or val > max_val:
        raise EngineError(
            f"Integer {val} in {context} out of range [{min_val}, {max_val}]"
        )
    return val


def _split_record(line: str, expected_tag: str, line_no: int) -> list[str]:
    if not line:
        raise EngineError(f"Empty record at line {line_no}")
    parts = line.split(" ")
    if any(p == "" for p in parts):
        raise EngineError(f"Invalid spacing at line {line_no}: {line!r}")
    if parts[0] != expected_tag:
        raise EngineError(f"Expected {expected_tag!r} at line {line_no}, got {parts[0]!r}")
    return parts


def _parse_fixed_ints(
    line: str,
    expected_tag: str,
    count: int,
    line_no: int,
    *,
    min_val: int = _INT32_MIN,
    max_val: int = _INT32_MAX,
) -> list[int]:
    parts = _split_record(line, expected_tag, line_no)
    if len(parts) != 1 + count:
        raise EngineError(
            f"Record {expected_tag!r} at line {line_no} expects {count} integer fields, "
            f"got {len(parts) - 1}"
        )
    return [_parse_int(tok, f"{expected_tag} line {line_no}", min_val=min_val, max_val=max_val) for tok in parts[1:]]


def _is_power_of_two(val: int) -> bool:
    return val >= 1 and (val & (val - 1)) == 0


def _compute_occupancy(
    profile: LoweredProfile,
    threads: int,
    regs_per_thread: int,
    static_smem: int,
    dynamic_smem: int,
) -> tuple[int, int, int, int, int, str]:
    if not (1 <= threads <= profile.max_threads_per_block):
        raise EngineError(
            f"Template threads {threads} out of range [1, {profile.max_threads_per_block}]"
        )
    if not (1 <= regs_per_thread <= profile.max_regs_per_thread):
        raise EngineError(
            f"Template regs_per_thread {regs_per_thread} out of range [1, {profile.max_regs_per_thread}]"
        )
    if static_smem < 0 or dynamic_smem < 0:
        raise EngineError(f"Template shared memory must be non-negative: {static_smem}, {dynamic_smem}")
    if static_smem + dynamic_smem > profile.smem_per_block_optin:
        raise EngineError(
            f"Template static_smem + dynamic_smem ({static_smem + dynamic_smem}) exceeds "
            f"smem_per_block_optin ({profile.smem_per_block_optin})"
        )

    warps = (threads + profile.warp_size - 1) // profile.warp_size
    if warps > profile.max_warps_per_sm:
        raise EngineError(f"Template warps {warps} exceeds max_warps_per_sm {profile.max_warps_per_sm}")

    regs_per_partition = profile.regs_per_sm // profile.partitions_per_sm
    reg_per_warp = (
        (regs_per_thread * profile.warp_size + profile.reg_alloc_unit - 1)
        // profile.reg_alloc_unit
    ) * profile.reg_alloc_unit
    cta_regs = warps * reg_per_warp
    warps_per_part_by_regs = regs_per_partition // reg_per_warp
    regs_cap = (profile.partitions_per_sm * warps_per_part_by_regs) // warps
    if regs_cap < 1:
        raise EngineError(
            f"Template needs {reg_per_warp} regs/warp across {warps} warps, exceeding "
            f"per-partition capacity ({regs_per_partition} regs/partition x {profile.partitions_per_sm})"
        )

    raw_smem = static_smem + dynamic_smem + profile.smem_reserved_per_block
    cta_smem = (
        (raw_smem + profile.smem_alloc_unit - 1) // profile.smem_alloc_unit
    ) * profile.smem_alloc_unit
    if cta_smem > profile.smem_per_sm:
        raise EngineError(f"Template cta_smem {cta_smem} exceeds smem_per_sm {profile.smem_per_sm}")

    candidates: list[tuple[str, int]] = [
        ("blocks", profile.max_blocks_per_sm),
        ("warps", profile.max_warps_per_sm // warps),
        ("regs", regs_cap),
    ]
    if cta_smem > 0:
        candidates.append(("smem", profile.smem_per_sm // cta_smem))

    limit_name, occ = min(candidates, key=lambda item: item[1])
    if occ < 1:
        raise EngineError(f"Template is unlaunchable: occupancy {occ} limited by {limit_name}")
    return warps, reg_per_warp, cta_regs, cta_smem, occ, limit_name


def _validate_role_ops(
    ops: tuple[LoweredOp, ...],
    start: int,
    end: int,
    visible_tokens: set[int],
    used_token_slots: set[int],
    loop_tokens: dict[int, tuple[int, ...]],
    role_first_warp: int,
    role_warps: int,
    loop_counts: tuple[int, ...],
    mem_checks: list[_MemCheckRecord],
) -> set[int]:
    """Walk ops[start:end], validate loop bounds, token scope, and memory depth."""
    defined_here: set[int] = set()
    idx = start
    while idx < end:
        op = ops[idx]
        if op.kind in (OP_ISSUE, OP_LOAD, OP_STORE):
            for dep in op.deps:
                if dep not in visible_tokens and dep not in defined_here:
                    raise EngineError(f"Op {idx} references undefined or out-of-scope token {dep}")
            if op.kind in (OP_LOAD, OP_STORE):
                assert op.mem is not None
                if op.mem.depth != len(loop_counts):
                    raise EngineError(
                        f"Memory op {idx} has loop depth {op.mem.depth}, expected {len(loop_counts)}"
                    )
                mem_checks.append(
                    _MemCheckRecord(
                        op_idx=idx,
                        buffer_idx=op.b,
                        mem=op.mem,
                        role_first_warp=role_first_warp,
                        role_warps=role_warps,
                        loop_counts=loop_counts,
                    )
                )
            if op.c >= 0:
                if op.c in used_token_slots:
                    raise EngineError(f"Token slot {op.c} defined multiple times in role")
                used_token_slots.add(op.c)
                defined_here.add(op.c)
            idx += 1
        elif op.kind == OP_WAIT:
            for dep in op.deps:
                if dep not in visible_tokens and dep not in defined_here:
                    raise EngineError(f"Wait op {idx} references undefined or out-of-scope token {dep}")
            idx += 1
        elif op.kind == OP_BARRIER:
            idx += 1
        elif op.kind == OP_LOOP:
            body_start = idx + 1
            body_end = body_start + op.b
            if body_end > end:
                raise EngineError(
                    f"Loop at op {idx} with body_count={op.b} overflows enclosing range {end}"
                )
            inner_visible = visible_tokens | defined_here
            body_defined = _validate_role_ops(
                ops,
                body_start,
                body_end,
                inner_visible,
                used_token_slots,
                loop_tokens,
                role_first_warp,
                role_warps,
                loop_counts + (op.a,),
                mem_checks,
            )
            loop_tokens[idx] = tuple(sorted(body_defined))
            idx = body_end
        else:
            raise EngineError(f"Unknown op kind {op.kind}")
    return defined_here


def _check_mem_affine_bounds(
    check: _MemCheckRecord,
    buf: LoweredBuffer,
    max_ctas: int,
    t_idx: int,
) -> None:
    mem = check.mem
    lo = buf.base + mem.offset
    hi = buf.base + mem.offset
    terms = [
        (mem.cta, 0, max_ctas - 1),
        (mem.warp, check.role_first_warp, check.role_first_warp + check.role_warps - 1),
        (mem.lane, 0, mem.lanes - 1),
    ]
    for coef, count in zip(mem.loop_coeffs, check.loop_counts):
        terms.append((coef, 0, count - 1))
    for coef, v_min, v_max in terms:
        if coef >= 0:
            lo += coef * v_min
            hi += coef * v_max
        else:
            lo += coef * v_max
            hi += coef * v_min
    if lo < buf.base or hi + mem.bytes > buf.base + buf.bytes:
        raise EngineError(
            f"Memory op {check.op_idx} in template {t_idx} accesses [{lo}, {hi + mem.bytes}) "
            f"outside buffer {check.buffer_idx} [{buf.base}, {buf.base + buf.bytes})"
        )


def parse_lowered(text: str) -> LoweredPlan:
    """Parse and strictly validate an andante.sm120.lowered.v3 document."""
    if not isinstance(text, str):
        raise EngineError("Lowered input must be a string")
    try:
        text.encode("ascii")
    except UnicodeEncodeError as exc:
        raise EngineError(f"Lowered input must be ASCII: {exc}") from exc
    if "\r" in text:
        raise EngineError("CR characters are not allowed in lowered input")
    if text.endswith("\n"):
        text = text[:-1]
    if not text:
        raise EngineError("Lowered input is empty")

    lines = text.split("\n")
    pos = 0

    def next_line() -> tuple[int, str]:
        nonlocal pos
        if pos >= len(lines):
            raise EngineError("Unexpected end of lowered input")
        line_no = pos + 1
        line = lines[pos]
        pos += 1
        return line_no, line

    ln, header = next_line()
    if header != LOWERED_HEADER:
        raise EngineError(f"Invalid header at line {ln}: expected {LOWERED_HEADER!r}, got {header!r}")

    ln, prof_line = next_line()
    pf = _parse_fixed_ints(prof_line, "profile", 23, ln)
    profile = LoweredProfile(
        core_mhz=pf[0],
        sms=pf[1],
        partitions_per_sm=pf[2],
        warp_size=pf[3],
        max_threads_per_block=pf[4],
        max_blocks_per_sm=pf[5],
        max_warps_per_sm=pf[6],
        regs_per_sm=pf[7],
        max_regs_per_thread=pf[8],
        reg_alloc_unit=pf[9],
        smem_per_sm=pf[10],
        smem_per_block_optin=pf[11],
        smem_reserved_per_block=pf[12],
        smem_alloc_unit=pf[13],
        barriers_per_cta=pf[14],
        grid_launch_cycles=pf[15],
        cta_launch_cycles=pf[16],
        cta_dispatch_q16=pf[17],
        issue_per_partition=pf[18],
        barrier_release_cycles=pf[19],
        arbitration=pf[20],
        barrier_cycles_per_warp=pf[21],
        graph_launch_cycles=pf[22],
    )
    if not (100 <= profile.core_mhz <= 5000):
        raise EngineError(f"core_mhz {profile.core_mhz} out of range [100, 5000]")
    if profile.warp_size != 32:
        raise EngineError(f"warp_size must be 32, got {profile.warp_size}")
    for name, val in (
        ("sms", profile.sms),
        ("partitions_per_sm", profile.partitions_per_sm),
        ("max_threads_per_block", profile.max_threads_per_block),
        ("max_blocks_per_sm", profile.max_blocks_per_sm),
        ("max_warps_per_sm", profile.max_warps_per_sm),
        ("regs_per_sm", profile.regs_per_sm),
        ("max_regs_per_thread", profile.max_regs_per_thread),
        ("reg_alloc_unit", profile.reg_alloc_unit),
        ("smem_alloc_unit", profile.smem_alloc_unit),
        ("cta_dispatch_q16", profile.cta_dispatch_q16),
        ("issue_per_partition", profile.issue_per_partition),
    ):
        if val < 1:
            raise EngineError(f"Profile field {name} must be >= 1, got {val}")
    for name, val in (
        ("smem_per_sm", profile.smem_per_sm),
        ("smem_per_block_optin", profile.smem_per_block_optin),
        ("smem_reserved_per_block", profile.smem_reserved_per_block),
        ("barriers_per_cta", profile.barriers_per_cta),
        ("grid_launch_cycles", profile.grid_launch_cycles),
        ("cta_launch_cycles", profile.cta_launch_cycles),
        ("barrier_release_cycles", profile.barrier_release_cycles),
        ("barrier_cycles_per_warp", profile.barrier_cycles_per_warp),
        ("graph_launch_cycles", profile.graph_launch_cycles),
    ):
        if val < 0:
            raise EngineError(f"Profile field {name} must be >= 0, got {val}")
    if profile.barriers_per_cta > _MAX_BARRIERS_PER_CTA:
        raise EngineError(
            f"barriers_per_cta {profile.barriers_per_cta} exceeds maximum {_MAX_BARRIERS_PER_CTA}"
        )
    if profile.arbitration not in (ARB_OLDEST, ARB_ROUND_ROBIN):
        raise EngineError(f"Invalid arbitration policy {profile.arbitration}")
    if profile.regs_per_sm % profile.partitions_per_sm != 0:
        raise EngineError(
            f"regs_per_sm ({profile.regs_per_sm}) must divide evenly by "
            f"partitions_per_sm ({profile.partitions_per_sm})"
        )

    ln, mem_line = next_line()
    mf = _parse_fixed_ints(mem_line, "memory", 21, ln)
    memory = LoweredMemory(
        l2_mhz=mf[0],
        l2_partitions=mf[1],
        l2_sets=mf[2],
        l2_ways=mf[3],
        l2_mshrs=mf[4],
        l2_merge_limit=mf[5],
        l2_lookup_queue=mf[6],
        l2_hash=mf[7],
        dram_channels=mf[8],
        rop_cycles=mf[9],
        return_cycles=mf[10],
        dram_latency_q16=mf[11],
        dram_service_q16=mf[12],
        sm_sector_q16=mf[13],
        sm_line_q16=mf[14],
        sm_queue_sectors=mf[15],
        l2_writeback_entries=mf[16],
        dram_banks=mf[17],
        dram_row_bytes=mf[18],
        dram_row_miss_q16=mf[19],
        dram_row_window=mf[20],
    )
    if not (100 <= memory.l2_mhz <= 5000):
        raise EngineError(f"l2_mhz {memory.l2_mhz} out of range [100, 5000]")
    if not _is_power_of_two(memory.l2_partitions):
        raise EngineError(f"l2_partitions must be a power of two, got {memory.l2_partitions}")
    if not _is_power_of_two(memory.l2_sets):
        raise EngineError(f"l2_sets must be a power of two, got {memory.l2_sets}")
    if not (1 <= memory.l2_ways <= 31):
        raise EngineError(f"l2_ways {memory.l2_ways} out of range [1, 31]")
    if not (1 <= memory.l2_mshrs <= 1024):
        raise EngineError(f"l2_mshrs {memory.l2_mshrs} out of range [1, 1024]")
    for name, val in (
        ("l2_merge_limit", memory.l2_merge_limit),
        ("l2_lookup_queue", memory.l2_lookup_queue),
        ("dram_channels", memory.dram_channels),
        ("sm_sector_q16", memory.sm_sector_q16),
        ("dram_banks", memory.dram_banks),
    ):
        if val < 1:
            raise EngineError(f"Memory field {name} must be >= 1, got {val}")
    for name, val in (
        ("rop_cycles", memory.rop_cycles),
        ("return_cycles", memory.return_cycles),
        ("dram_latency_q16", memory.dram_latency_q16),
        ("dram_service_q16", memory.dram_service_q16),
        ("sm_line_q16", memory.sm_line_q16),
        ("dram_row_miss_q16", memory.dram_row_miss_q16),
    ):
        if val < 0:
            raise EngineError(f"Memory field {name} must be >= 0, got {val}")
    if not (0 <= memory.dram_row_window <= 1024):
        raise EngineError(
            f"dram_row_window {memory.dram_row_window} out of range [0, 1024]"
        )
    if memory.sm_queue_sectors < 32:
        raise EngineError(f"sm_queue_sectors must be >= 32, got {memory.sm_queue_sectors}")
    if memory.l2_writeback_entries < 4:
        raise EngineError(f"l2_writeback_entries must be >= 4, got {memory.l2_writeback_entries}")
    if memory.dram_row_bytes < 128 or not _is_power_of_two(memory.dram_row_bytes):
        raise EngineError(
            f"dram_row_bytes must be a power of two >= 128, got {memory.dram_row_bytes}"
        )
    if memory.l2_hash not in (HASH_LINEAR, HASH_XOR7):
        raise EngineError(f"Invalid l2_hash policy {memory.l2_hash}")
    if memory.l2_hash == HASH_XOR7 and (memory.l2_partitions != 128 or memory.l2_sets != 256):
        raise EngineError(
            f"xor7 requires 128 partitions and 256 sets, got {memory.l2_partitions} and {memory.l2_sets}"
        )

    ln, interval_line = next_line()
    (graph_launch_int,) = _parse_fixed_ints(interval_line, "interval", 1, ln)
    if graph_launch_int not in (0, 1):
        raise EngineError(f"interval graph_launch must be 0 or 1 at line {ln}, got {graph_launch_int}")
    interval_graph_launch = graph_launch_int == 1

    ln, units_hdr = next_line()
    (num_units,) = _parse_fixed_ints(units_hdr, "units", 1, ln)
    if num_units < 0:
        raise EngineError(f"Unit count must be >= 0, got {num_units}")
    units: list[LoweredUnit] = []
    for _ in range(num_units):
        ln, uline = next_line()
        scope, count, interval, latency = _parse_fixed_ints(uline, "unit", 4, ln)
        if scope not in (SCOPE_PARTITION, SCOPE_SM):
            raise EngineError(f"Invalid unit scope {scope} at line {ln}")
        if count < 1 or interval < 1 or latency < interval:
            raise EngineError(
                f"Invalid unit parameters at line {ln}: count={count}, interval={interval}, latency={latency}"
            )
        units.append(LoweredUnit(scope=scope, count=count, interval=interval, latency=latency))

    ln, bufs_hdr = next_line()
    (num_buffers,) = _parse_fixed_ints(bufs_hdr, "buffers", 1, ln)
    if num_buffers < 0:
        raise EngineError(f"Buffer count must be >= 0, got {num_buffers}")
    buffers: list[LoweredBuffer] = []
    for _ in range(num_buffers):
        ln, bline = next_line()
        base, nbytes = _parse_fixed_ints(bline, "buffer", 2, ln, min_val=0, max_val=_MAX_ADDR)
        if base % 256 != 0:
            raise EngineError(f"Buffer base {base} at line {ln} must be 256-byte aligned")
        if nbytes < 1:
            raise EngineError(f"Buffer bytes {nbytes} at line {ln} must be >= 1")
        if base + nbytes > _MAX_ADDR:
            raise EngineError(f"Buffer end {base + nbytes} at line {ln} exceeds 2^47")
        buffers.append(LoweredBuffer(base=base, bytes=nbytes))

    # Buffers must not overlap.
    intervals = sorted((b.base, b.base + b.bytes) for b in buffers)
    for idx in range(1, len(intervals)):
        if intervals[idx][0] < intervals[idx - 1][1]:
            raise EngineError(
                f"Overlapping buffers: [{intervals[idx - 1][0]}, {intervals[idx - 1][1]}) "
                f"and [{intervals[idx][0]}, {intervals[idx][1]})"
            )

    ln, tmpls_hdr = next_line()
    (num_templates,) = _parse_fixed_ints(tmpls_hdr, "templates", 1, ln)
    if num_templates < 1:
        raise EngineError(f"Template count must be >= 1, got {num_templates}")
    templates: list[LoweredTemplate] = []
    all_mem_checks: list[list[_MemCheckRecord]] = []
    for t_idx in range(num_templates):
        ln, tline = next_line()
        threads, regs_pt, s_smem, d_smem, num_roles, num_ops = _parse_fixed_ints(
            tline, "template", 6, ln
        )
        warps, reg_per_warp, cta_regs, cta_smem, occ, limit_name = _compute_occupancy(
            profile, threads, regs_pt, s_smem, d_smem
        )
        if num_roles < 1 or num_ops < 0:
            raise EngineError(
                f"Template {t_idx} at line {ln}: roles={num_roles}, ops={num_ops} invalid"
            )

        roles: list[LoweredRole] = []
        warp_sum = 0
        expected_op_offset = 0
        for r_idx in range(num_roles):
            ln, rline = next_line()
            r_warps, first_op, op_count = _parse_fixed_ints(rline, "role", 3, ln)
            if r_warps < 1:
                raise EngineError(f"Template {t_idx} role {r_idx} warps must be >= 1, got {r_warps}")
            if first_op < 0 or op_count < 0 or first_op + op_count > num_ops:
                raise EngineError(
                    f"Template {t_idx} role {r_idx} op slice [{first_op}, {first_op + op_count}) "
                    f"out of range [0, {num_ops}]"
                )
            if first_op != expected_op_offset:
                raise EngineError(
                    f"Template {t_idx} role {r_idx} first_op={first_op} expected {expected_op_offset}"
                )
            expected_op_offset += op_count
            warp_sum += r_warps
            roles.append(LoweredRole(warps=r_warps, first_op=first_op, op_count=op_count))

        if warp_sum != warps:
            raise EngineError(
                f"Template {t_idx} role warps sum ({warp_sum}) != template warps ({warps})"
            )
        if expected_op_offset != num_ops:
            raise EngineError(
                f"Template {t_idx} roles cover {expected_op_offset} ops, header says {num_ops}"
            )

        ops: list[LoweredOp] = []
        barrier_warps_by_id: dict[int, int] = {}
        for o_idx in range(num_ops):
            ln, oline = next_line()
            parts = _split_record(oline, "op", ln)
            if len(parts) < 7:
                raise EngineError(f"Op at line {ln} has too few fields: {oline!r}")
            kind = _parse_int(parts[1], f"op line {ln}")
            a = _parse_int(parts[2], f"op line {ln}")
            b = _parse_int(parts[3], f"op line {ln}")
            c = _parse_int(parts[4], f"op line {ln}")
            d = _parse_int(parts[5], f"op line {ln}")
            k = _parse_int(parts[6], f"op line {ln}")
            if k < 0 or len(parts) != 7 + k:
                raise EngineError(
                    f"Op at line {ln} declares deps={k}, expected {7 + k} tokens, got {len(parts)}"
                )
            deps = tuple(_parse_int(tok, f"op deps line {ln}") for tok in parts[7:])
            if len(set(deps)) != len(deps):
                raise EngineError(f"Duplicate dependency token in op at line {ln}")
            if any(dep < 0 for dep in deps):
                raise EngineError(f"Negative dependency token in op at line {ln}")

            mem_spec: LoweredMemSpec | None = None
            if kind == OP_ISSUE:
                if not (0 <= a < num_units):
                    raise EngineError(f"Issue op {o_idx} unit index {a} out of range [0, {num_units})")
                if b < 1 or c < -1 or d != 0:
                    raise EngineError(f"Invalid issue fields (a={a}, b={b}, c={c}, d={d}) at line {ln}")
            elif kind == OP_WAIT:
                if a != 0 or b != 0 or c != -1 or d != 0 or k < 1:
                    raise EngineError(f"Invalid wait fields at line {ln}")
            elif kind == OP_BARRIER:
                if not (0 <= a < profile.barriers_per_cta):
                    raise EngineError(
                        f"Barrier id {a} out of range [0, {profile.barriers_per_cta}) at line {ln}"
                    )
                if not (1 <= b <= warps) or c != -1 or d != 0 or k != 0:
                    raise EngineError(f"Invalid barrier fields at line {ln}")
                prev = barrier_warps_by_id.get(a)
                if prev is not None and prev != b:
                    raise EngineError(
                        f"Template {t_idx} barrier {a} inconsistent warps: {prev} vs {b}"
                    )
                barrier_warps_by_id[a] = b
            elif kind == OP_LOOP:
                if a < 1 or b < 0 or c != -1 or d != 0 or k != 0:
                    raise EngineError(f"Invalid loop fields at line {ln}")
            elif kind in (OP_LOAD, OP_STORE):
                if not (0 <= a < num_units):
                    raise EngineError(f"Memory op {o_idx} unit index {a} out of range [0, {num_units})")
                if not (0 <= b < num_buffers):
                    raise EngineError(f"Memory op {o_idx} buffer index {b} out of range [0, {num_buffers})")
                if c < -1 or d != 0:
                    raise EngineError(f"Invalid memory op fields at line {ln}")
                mln, mline = next_line()
                mparts = _split_record(mline, "mem", mln)
                if len(mparts) < 8:
                    raise EngineError(f"mem record at line {mln} has too few fields: {mline!r}")
                m_bytes = _parse_int(mparts[1], f"mem bytes line {mln}")
                m_lanes = _parse_int(mparts[2], f"mem lanes line {mln}")
                m_offset = _parse_int(
                    mparts[3], f"mem offset line {mln}", min_val=-_MAX_ADDR, max_val=_MAX_ADDR
                )
                m_cta = _parse_int(
                    mparts[4], f"mem cta line {mln}", min_val=-_MAX_ADDR, max_val=_MAX_ADDR
                )
                m_warp = _parse_int(
                    mparts[5], f"mem warp line {mln}", min_val=-_MAX_ADDR, max_val=_MAX_ADDR
                )
                m_lane = _parse_int(
                    mparts[6], f"mem lane line {mln}", min_val=-_MAX_ADDR, max_val=_MAX_ADDR
                )
                m_depth = _parse_int(mparts[7], f"mem depth line {mln}")
                if m_bytes not in _VALID_MEM_BYTES:
                    raise EngineError(f"Invalid mem bytes {m_bytes} at line {mln}")
                if not (1 <= m_lanes <= 32):
                    raise EngineError(f"Invalid mem lanes {m_lanes} at line {mln}")
                if m_depth < 0 or len(mparts) != 8 + m_depth:
                    raise EngineError(
                        f"mem at line {mln} declares depth={m_depth}, got {len(mparts) - 8} coefficients"
                    )
                loop_coeffs = tuple(
                    _parse_int(tok, f"mem loop coeff line {mln}", min_val=-_MAX_ADDR, max_val=_MAX_ADDR)
                    for tok in mparts[8:]
                )
                for coeff_name, coeff in (
                    ("offset", m_offset),
                    ("cta", m_cta),
                    ("warp", m_warp),
                    ("lane", m_lane),
                    *((f"loop[{i}]", c_val) for i, c_val in enumerate(loop_coeffs)),
                ):
                    if coeff % m_bytes != 0:
                        raise EngineError(
                            f"mem {coeff_name}={coeff} at line {mln} is not aligned to bytes={m_bytes}"
                        )
                mem_spec = LoweredMemSpec(
                    bytes=m_bytes,
                    lanes=m_lanes,
                    offset=m_offset,
                    cta=m_cta,
                    warp=m_warp,
                    lane=m_lane,
                    depth=m_depth,
                    loop_coeffs=loop_coeffs,
                )
            else:
                raise EngineError(f"Unsupported op kind {kind} at line {ln}")

            ops.append(LoweredOp(kind=kind, a=a, b=b, c=c, d=d, deps=deps, mem=mem_spec))

        ops_tuple = tuple(ops)
        loop_tokens: dict[int, tuple[int, ...]] = {}
        tmpl_mem_checks: list[_MemCheckRecord] = []
        role_first_warp = 0
        for role in roles:
            used_slots: set[int] = set()
            _validate_role_ops(
                ops_tuple,
                role.first_op,
                role.first_op + role.op_count,
                set(),
                used_slots,
                loop_tokens,
                role_first_warp,
                role.warps,
                (),
                tmpl_mem_checks,
            )
            role_first_warp += role.warps
        all_mem_checks.append(tmpl_mem_checks)

        templates.append(
            LoweredTemplate(
                threads=threads,
                regs_per_thread=regs_pt,
                static_smem=s_smem,
                dynamic_smem=d_smem,
                roles=tuple(roles),
                ops=ops_tuple,
                warps=warps,
                reg_per_warp=reg_per_warp,
                cta_regs=cta_regs,
                cta_smem=cta_smem,
                occupancy=occ,
                limit=limit_name,
                loop_tokens=loop_tokens,
            )
        )

    ln, grids_hdr = next_line()
    (num_grids,) = _parse_fixed_ints(grids_hdr, "grids", 1, ln)
    if num_grids < 1:
        raise EngineError(f"Grid count must be >= 1, got {num_grids}")
    grids: list[LoweredGrid] = []
    max_ctas_by_tmpl: dict[int, int] = {}
    for g_idx in range(num_grids):
        ln, gline = next_line()
        parts = _split_record(gline, "grid", ln)
        if len(parts) < 5:
            raise EngineError(f"Grid at line {ln} has too few fields")
        stream = _parse_int(parts[1], f"grid line {ln}")
        tmpl_idx = _parse_int(parts[2], f"grid line {ln}")
        ctas = _parse_int(parts[3], f"grid line {ln}")
        k = _parse_int(parts[4], f"grid line {ln}")
        if k < 0 or len(parts) != 5 + k:
            raise EngineError(f"Grid at line {ln} declares after={k}, got {len(parts) - 5} indices")
        if stream < 0 or not (0 <= tmpl_idx < num_templates) or ctas < 1:
            raise EngineError(f"Invalid grid parameters at line {ln}")
        after = tuple(_parse_int(tok, f"grid after line {ln}") for tok in parts[5:])
        if len(set(after)) != len(after):
            raise EngineError(f"Duplicate after dependency in grid {g_idx} at line {ln}")
        for dep_g in after:
            if not (0 <= dep_g < g_idx):
                raise EngineError(
                    f"Grid {g_idx} after dependency {dep_g} must be in [0, {g_idx})"
                )
        grids.append(LoweredGrid(stream=stream, template=tmpl_idx, ctas=ctas, after=after))
        prev_max = max_ctas_by_tmpl.get(tmpl_idx, 0)
        if ctas > prev_max:
            max_ctas_by_tmpl[tmpl_idx] = ctas

    for t_idx, tmpl_checks in enumerate(all_mem_checks):
        if t_idx not in max_ctas_by_tmpl:
            raise EngineError(f"Unused template {t_idx} is not referenced by any grid")
        max_ctas = max_ctas_by_tmpl[t_idx]
        for check in tmpl_checks:
            _check_mem_affine_bounds(check, buffers[check.buffer_idx], max_ctas, t_idx)

    ln, end_line = next_line()
    if end_line != "end":
        raise EngineError(f"Expected 'end' at line {ln}, got {end_line!r}")
    if pos != len(lines):
        raise EngineError(f"Unexpected trailing records starting at line {pos + 1}")

    return LoweredPlan(
        profile=profile,
        memory=memory,
        interval_graph_launch=interval_graph_launch,
        units=tuple(units),
        buffers=tuple(buffers),
        templates=tuple(templates),
        grids=tuple(grids),
    )


def occupancy(lowered_text: str) -> dict[str, Any]:
    """Compute per-template occupancy and limiting resource from a lowered plan."""
    plan = parse_lowered(lowered_text)
    return {
        "schema": OCCUPANCY_SCHEMA,
        "templates": [
            {"occupancy": tmpl.occupancy, "limit": tmpl.limit}
            for tmpl in plan.templates
        ],
    }


def l2_map_address(mem_cfg: LoweredMemory, sector_addr: int) -> tuple[int, int]:
    """Map a 32-byte aligned address to (l2_partition, l2_set) per memory.md."""
    if mem_cfg.l2_hash == HASH_LINEAR:
        log2_parts = mem_cfg.l2_partitions.bit_length() - 1
        part = (sector_addr >> 7) & (mem_cfg.l2_partitions - 1)
        set_idx = (sector_addr >> (7 + log2_parts)) & (mem_cfg.l2_sets - 1)
        return part, set_idx

    # xor7 (128 partitions, 256 sets) with 64-bit address/line shifts and immediate u32 truncation of a and b.
    u64 = sector_addr & 0xFFFFFFFFFFFFFFFF
    a = (u64 >> 8) & 0xFFFFFFFF
    seed = (((a & 15) << 3) | ((u64 >> 7) & 1) | ((a >> 7) & 6)) & 0xFFFFFFFF
    fold = (
        (a >> 6)
        ^ (a >> 7)
        ^ (a >> 8)
        ^ (a >> 9)
        ^ (a >> 10)
        ^ (a >> 11)
        ^ (a >> 12)
    ) & 0xFFFFFFFF
    part = (seed ^ fold ^ a ^ (a >> 3) ^ ((a << 3) & 0xFFFFFFFF)) & 127

    line = (((u64 >> 12) & 15) | ((u64 >> 14) & 0xFFFFFFFFFFFFFFF0)) & 0xFFFFFFFFFFFFFFFF
    b = (line >> 8) & 0xFFFFFFFF
    fold2 = (
        b
        ^ (b >> 2)
        ^ (b >> 3)
        ^ (b >> 4)
        ^ (b >> 7)
        ^ (b >> 10)
        ^ (b >> 12)
        ^ (b >> 13)
        ^ (b >> 15)
        ^ (b >> 17)
        ^ (b >> 18)
        ^ (b >> 19)
        ^ ((b << 4) & 0xFFFFFFFF)
    ) & 0xFFFFFFFF
    set_idx = ((line & 0xFFFFFFFF) ^ fold2) & 255
    return part, set_idx


@dataclass
class _L2Sector:
    fill: int = 0
    pending_until: int = 0
    dirty: bool = False
    written_mask: int = 0
    mshr_idx: int = -1


@dataclass
class _L2Line:
    tag: int
    sectors: list[_L2Sector] = field(default_factory=lambda: [_L2Sector() for _ in range(4)])

    def unlocked_tick(self) -> int:
        return max(max(s.fill, s.pending_until) for s in self.sectors)


@dataclass
class _L2MSHR:
    readers: int = 0
    release: int = 0


@dataclass
class _L2Partition:
    sets: list[list[_L2Line]]
    mshrs: list[_L2MSHR]
    lookup: int = 0
    fill: int = 0
    cursor: int = 0
    drain_calendar: set[int] = field(default_factory=set)
    writeback_completions: list[int] = field(default_factory=list)


class _L2Subsystem:
    """Sectored L2 partitions and DRAM channel timing model."""

    def __init__(self, prof: LoweredProfile, mem: LoweredMemory) -> None:
        self.core_mhz = prof.core_mhz
        self.mem = mem
        self.partitions: list[_L2Partition] = [
            _L2Partition(
                sets=[[] for _ in range(mem.l2_sets)],
                mshrs=[_L2MSHR() for _ in range(mem.l2_mshrs)],
            )
            for _ in range(mem.l2_partitions)
        ]
        self.channel_tail: dict[int, int] = {}
        self.open_rows: dict[tuple[int, int], int] = {}
        self.channel_active_rows: dict[int, list[tuple[int, int, int]]] = {}
        self.l2_hits = 0
        self.l2_merges = 0
        self.l2_misses = 0
        self.dram_read_sectors = 0
        self.dram_write_sectors = 0

    def _ticks(self, core_cycles: int) -> int:
        return (core_cycles * self.mem.l2_mhz + self.core_mhz - 1) // self.core_mhz

    def _cycles(self, l2_ticks: int) -> int:
        return (l2_ticks * self.core_mhz + self.mem.l2_mhz - 1) // self.mem.l2_mhz

    def _retry_cycle(self, c: int, k: int) -> int:
        first = ((k - 2) * self.core_mhz) // self.mem.l2_mhz + 1 if k >= 2 else 0
        earliest = first - self.mem.rop_cycles if first > self.mem.rop_cycles else 0
        return max(c + 1, earliest)

    def _transfer(self, ch: int, k: int, n: int, addr: int) -> int:
        arrival_q = (
            ((k + 1) * self.core_mhz * 65536 + self.mem.l2_mhz - 1) // self.mem.l2_mhz
            + self.mem.dram_latency_q16
        )
        bank = (addr // self.mem.dram_row_bytes) % self.mem.dram_banks
        row = addr // (self.mem.dram_row_bytes * self.mem.dram_banks)
        key = (ch, bank)
        active = self.channel_active_rows.get(ch)
        if active:
            active = [entry for entry in active if entry[2] > arrival_q]
        else:
            active = []
        row_hit = self.open_rows.get(key) == row or any(
            eb == bank and er == row for eb, er, _ in active
        )
        if row_hit:
            extra = 0
        else:
            extra = self.mem.dram_row_miss_q16
            self.open_rows[key] = row
        tail = max(self.channel_tail.get(ch, 0), arrival_q) + extra + n * self.mem.dram_service_q16
        self.channel_tail[ch] = tail
        if self.mem.dram_row_window > 0:
            for idx, (eb, er, _) in enumerate(active):
                if eb == bank and er == row:
                    active.pop(idx)
                    break
            else:
                if len(active) == self.mem.dram_row_window:
                    active.pop(0)
            active.append((bank, row, tail))
            self.channel_active_rows[ch] = active
        elif ch in self.channel_active_rows:
            del self.channel_active_rows[ch]
        den = self.core_mhz * 65536
        return (tail * self.mem.l2_mhz + den - 1) // den

    def access(self, sector_addr: int, is_write: bool, byte_mask: int, c: int) -> tuple[bool, int]:
        """Attempt one 32-byte sector access at core cycle c.

        Returns (True, ready_cycle) on acceptance or (False, retry_cycle) on rejection.
        """
        part_idx, set_idx = l2_map_address(self.mem, sector_addr)
        part = self.partitions[part_idx]
        ch = (part_idx * self.mem.dram_channels) // self.mem.l2_partitions
        sec_idx = (sector_addr >> 5) & 3
        tag = sector_addr & ~127

        # 1. Lookup slot.
        arrival = self._ticks(c + self.mem.rop_cycles) + 1
        t = max(arrival, part.lookup)
        if t >= arrival + self.mem.l2_lookup_queue:
            return False, self._retry_cycle(c, t - (self.mem.l2_lookup_queue - 1))

        # 2. Find or replace line.
        ways = part.sets[set_idx]
        found_pos = -1
        for idx, line in enumerate(ways):
            if line.tag == tag:
                found_pos = idx
                break

        victim_pos = -1
        if found_pos < 0 and len(ways) == self.mem.l2_ways:
            min_unlocked: int | None = None
            for idx in range(len(ways) - 1, -1, -1):
                unlocked = ways[idx].unlocked_tick()
                if min_unlocked is None or unlocked < min_unlocked:
                    min_unlocked = unlocked
                if unlocked <= t:
                    victim_pos = idx
                    break
            if victim_pos < 0:
                assert min_unlocked is not None
                return False, self._retry_cycle(c, min_unlocked)
            victim_dirty = sum(1 for sec in ways[victim_pos].sectors if sec.dirty)
            if victim_dirty > 0:
                in_flight = sorted(tick for tick in part.writeback_completions if tick > t)
                busy = len(in_flight)
                if busy + victim_dirty > self.mem.l2_writeback_entries:
                    kth = busy + victim_dirty - self.mem.l2_writeback_entries
                    return False, self._retry_cycle(c, in_flight[kth - 1])

        # 3. Classify.
        f = 0 if found_pos < 0 else ways[found_pos].sectors[sec_idx].fill
        if f == 0:
            outcome = "miss"
        elif f > t:
            outcome = "merge"
        else:
            outcome = "hit"

        # 4. Read MSHR checks.
        chosen_mshr = -1
        if not is_write:
            if outcome == "miss":
                if part.mshrs[part.cursor].release <= t:
                    chosen_mshr = part.cursor
                else:
                    for m_idx, mshr in enumerate(part.mshrs):
                        if mshr.release <= t:
                            chosen_mshr = m_idx
                            break
                if chosen_mshr < 0:
                    min_release = min(m.release for m in part.mshrs)
                    return False, self._retry_cycle(c, min_release)
            elif outcome == "merge":
                bound_idx = ways[found_pos].sectors[sec_idx].mshr_idx
                if part.mshrs[bound_idx].readers >= self.mem.l2_merge_limit:
                    return False, self._retry_cycle(c, f)

        # 5. Commit (no rejection possible past this point).
        part.lookup = t + 1
        if found_pos < 0:
            if victim_pos >= 0:
                victim = ways.pop(victim_pos)
                dirty_cnt = sum(1 for sec in victim.sectors if sec.dirty)
                if dirty_cnt > 0:
                    wb_tick = self._transfer(ch, t, dirty_cnt, victim.tag)
                    self.dram_write_sectors += dirty_cnt
                    part.writeback_completions = [
                        tick for tick in part.writeback_completions if tick > t
                    ]
                    part.writeback_completions.extend([wb_tick] * dirty_cnt)
            target_line = _L2Line(tag=tag)
            ways.insert(0, target_line)
        else:
            target_line = ways.pop(found_pos)
            ways.insert(0, target_line)

        sec = target_line.sectors[sec_idx]
        if outcome == "miss":
            self.l2_misses += 1
        elif outcome == "merge":
            self.l2_merges += 1
        else:
            self.l2_hits += 1

        # 6. Write.
        if is_write:
            sec.dirty = True
            sec.written_mask = (sec.written_mask | byte_mask) & 0xFFFFFFFF
            if sec.written_mask == 0xFFFFFFFF:
                sec.fill = t
            return True, self._cycles(t + 1)

        # 7. Read hit.
        if outcome == "hit":
            return True, self._cycles(t + 1)

        # 8. Read miss.
        if outcome == "miss":
            self.dram_read_sectors += 1
            tx = self._transfer(ch, t, 1, sector_addr)
            f = max(part.fill, tx)
            part.fill = f + 1
            sec.fill = f
            sec.pending_until = f
            sec.written_mask = 0
            sec.mshr_idx = chosen_mshr
            part.cursor = (chosen_mshr + 1) % self.mem.l2_mshrs
            part.mshrs[chosen_mshr].readers = 0
            part.mshrs[chosen_mshr].release = 0

        # 9. Every read miss or merge.
        mshr = part.mshrs[sec.mshr_idx]
        mshr.readers += 1
        d = max(f, mshr.release) + 1
        while d in part.drain_calendar:
            d += 1
        part.drain_calendar.add(d)
        if len(part.drain_calendar) > 1024:
            part.drain_calendar = {tick for tick in part.drain_calendar if tick > part.lookup}
        mshr.release = d
        return True, self._cycles(d + 1)


@dataclass
class _LoopFrame:
    body_start: int
    body_end: int
    remaining_iters: int
    total_iters: int
    body_tokens: tuple[int, ...]


@dataclass
class _BarrierState:
    warps_required: int
    open_arrivals: list[_WarpState] = field(default_factory=list)
    closed_generations: list[list[_WarpState]] = field(default_factory=list)
    pending_releases: list[tuple[int, list[_WarpState]]] = field(default_factory=list)


@dataclass
class _MemOpRequest:
    cta: _CTAState
    warp: _WarpState
    token_slot: int
    token_gen: int
    remaining_sectors: int


@dataclass
class _WarpState:
    cta: _CTAState
    warp_id: int
    partition: int
    role_idx: int
    role_first_op: int
    pc: int
    role_end: int
    issue_rem: int = 0
    loop_stack: list[_LoopFrame] = field(default_factory=list)
    token_visible: dict[int, bool] = field(default_factory=dict)
    token_gen: dict[int, int] = field(default_factory=dict)
    token_pending: dict[int, bool] = field(default_factory=dict)
    waiting_barrier: int | None = None
    finished: bool = False


@dataclass
class _CTAState:
    grid_idx: int
    cta_in_grid: int
    template_idx: int
    sm_idx: int
    seq: int
    admit_cycle: int
    eligible_cycle: int
    warps: list[_WarpState] = field(default_factory=list)
    barriers: dict[int, _BarrierState] = field(default_factory=dict)
    pending_mem_ops: int = 0
    retired: bool = False


@dataclass
class _GridState:
    spec: LoweredGrid
    stream_pred: int | None
    dispatched_ctas: int = 0
    retired_ctas: int = 0
    launchable_cycle: int | None = None
    dispatch_ready: int | None = None
    start: int | None = None
    end: int | None = None
    completed: bool = False


@dataclass
class _SMState:
    index: int
    blocks_used: int = 0
    warps_used: int = 0
    smem_used: int = 0
    part_regs_free: list[int] = field(default_factory=list)
    admission_seq: int = 0
    ctas_admitted: int = 0
    resident_ctas: list[_CTAState] = field(default_factory=list)
    sm_unit_free_at: list[list[int]] = field(default_factory=list)
    part_unit_free_at: list[list[list[int]]] = field(default_factory=list)
    part_last_issued: list[tuple[int, int] | None] = field(default_factory=list)
    port_fifo: deque[tuple[int, bool, int, bool, _MemOpRequest]] = field(default_factory=deque)
    port_used_sectors: int = 0
    port_next_q: int = 0
    port_retry_cycle: int = 0


def _reset_loop_tokens(warp: _WarpState, slots: tuple[int, ...]) -> None:
    for slot in slots:
        warp.token_gen[slot] = warp.token_gen.get(slot, 0) + 1
        warp.token_visible[slot] = False
        warp.token_pending[slot] = False


def _advance_zero_cost(warp: _WarpState, tmpl: LoweredTemplate) -> None:
    """Advance a warp through all consecutive zero-cost steps until blocked or finished."""
    ops = tmpl.ops
    while not warp.finished and warp.waiting_barrier is None and warp.issue_rem == 0:
        while warp.loop_stack and warp.pc == warp.loop_stack[-1].body_end:
            top = warp.loop_stack[-1]
            top.remaining_iters -= 1
            if top.remaining_iters > 0:
                _reset_loop_tokens(warp, top.body_tokens)
                warp.pc = top.body_start
            else:
                warp.loop_stack.pop()

        if warp.pc == warp.role_end:
            warp.finished = True
            return

        op = ops[warp.pc]
        if op.kind == OP_WAIT:
            if all(warp.token_visible.get(dep, False) for dep in op.deps):
                warp.pc += 1
            else:
                return
        elif op.kind == OP_LOOP:
            if op.b == 0:
                warp.pc += 1
            else:
                body_tokens = tmpl.loop_tokens[warp.pc]
                _reset_loop_tokens(warp, body_tokens)
                warp.loop_stack.append(
                    _LoopFrame(
                        body_start=warp.pc + 1,
                        body_end=warp.pc + 1 + op.b,
                        remaining_iters=op.a,
                        total_iters=op.a,
                        body_tokens=body_tokens,
                    )
                )
                warp.pc += 1
        elif op.kind == OP_BARRIER:
            bar = warp.cta.barriers.get(op.a)
            if bar is None:
                bar = _BarrierState(warps_required=op.b)
                warp.cta.barriers[op.a] = bar
            bar.open_arrivals.append(warp)
            if len(bar.open_arrivals) == bar.warps_required:
                bar.closed_generations.append(bar.open_arrivals)
                bar.open_arrivals = []
            warp.waiting_barrier = op.a
            warp.pc += 1
            return
        elif op.kind == OP_ISSUE:
            warp.issue_rem = op.b
            return
        elif op.kind in (OP_LOAD, OP_STORE):
            return
        else:
            raise EngineError(f"Unknown op kind {op.kind}")


def _coalesce_mem_op(
    warp: _WarpState,
    op: LoweredOp,
    tmpl: LoweredTemplate,
    prof: LoweredProfile,
    buffers: tuple[LoweredBuffer, ...],
) -> tuple[int, list[int], dict[int, int]]:
    """Compute (useful_bytes, sorted_sector_addrs, sector_masks) for one load/store."""
    assert op.mem is not None
    mem = op.mem
    buf = buffers[op.b]
    active_lanes = min(mem.lanes, tmpl.threads - prof.warp_size * warp.warp_id)
    base_addr = (
        buf.base
        + mem.offset
        + mem.cta * warp.cta.cta_in_grid
        + mem.warp * warp.warp_id
    )
    for frame, coeff in zip(warp.loop_stack, mem.loop_coeffs):
        iter_idx = frame.total_iters - frame.remaining_iters
        base_addr += coeff * iter_idx

    sector_masks: dict[int, int] = {}
    lane_mask_bits = (1 << mem.bytes) - 1
    for lane in range(active_lanes):
        addr = base_addr + mem.lane * lane
        sec_addr = addr & ~31
        byte_off = addr & 31
        sector_masks[sec_addr] = sector_masks.get(sec_addr, 0) | (lane_mask_bits << byte_off)

    sorted_sectors = sorted(sector_masks.keys())
    useful_bytes = active_lanes * mem.bytes
    return useful_bytes, sorted_sectors, sector_masks


def _unit_free_list(
    sm: _SMState,
    partition: int,
    unit_idx: int,
    units: tuple[LoweredUnit, ...],
) -> list[int]:
    if units[unit_idx].scope == SCOPE_PARTITION:
        return sm.part_unit_free_at[partition][unit_idx]
    return sm.sm_unit_free_at[unit_idx]


def _try_admit(
    sm: _SMState,
    tmpl: LoweredTemplate,
    prof: LoweredProfile,
) -> tuple[list[int], list[int]] | None:
    """Tentatively place CTA warps on most-free-register partitions; return (warp_parts, next_regs) or None."""
    if (
        sm.blocks_used + 1 > prof.max_blocks_per_sm
        or sm.warps_used + tmpl.warps > prof.max_warps_per_sm
        or sm.smem_used + tmpl.cta_smem > prof.smem_per_sm
    ):
        return None
    tentative = list(sm.part_regs_free)
    warp_parts: list[int] = []
    for _ in range(tmpl.warps):
        best_p = 0
        best_free = tentative[0]
        for p in range(1, prof.partitions_per_sm):
            if tentative[p] > best_free:
                best_free = tentative[p]
                best_p = p
        if best_free < tmpl.reg_per_warp:
            return None
        tentative[best_p] -= tmpl.reg_per_warp
        warp_parts.append(best_p)
    return warp_parts, tentative


def _describe_deadlock(
    sms: list[_SMState],
    grids: list[_GridState],
    templates: tuple[LoweredTemplate, ...],
    now: int,
) -> str:
    reasons: list[str] = []
    for sm in sms:
        for cta in sm.resident_ctas:
            tmpl = templates[cta.template_idx]
            for warp in cta.warps:
                if warp.finished:
                    continue
                if warp.waiting_barrier is not None:
                    reasons.append(
                        f"sm {sm.index} cta {cta.seq} warp {warp.warp_id} waiting on barrier {warp.waiting_barrier}"
                    )
                else:
                    op = tmpl.ops[warp.pc]
                    if op.kind in (OP_WAIT, OP_ISSUE, OP_LOAD, OP_STORE):
                        missing = [
                            d for d in op.deps if not warp.token_visible.get(d, False)
                        ]
                        if missing:
                            reasons.append(
                                f"sm {sm.index} cta {cta.seq} warp {warp.warp_id} waiting on tokens {missing}"
                            )
                if len(reasons) >= 4:
                    break
            if len(reasons) >= 4:
                break
        if len(reasons) >= 4:
            break
    if not reasons:
        pending_grids = [i for i, g in enumerate(grids) if not g.completed]
        reasons.append(f"unfinished grids {pending_grids[:4]} cannot make progress")
    return f"deadlock at cycle {now}: {'; '.join(reasons)}"


def run(lowered_text: str) -> dict[str, Any]:
    """Simulate a lowered v3 plan cycle-by-cycle from cycle 0 without event skipping."""
    plan = parse_lowered(lowered_text)
    prof = plan.profile
    mem_cfg = plan.memory
    units = plan.units
    buffers = plan.buffers
    templates = plan.templates

    regs_per_partition = prof.regs_per_sm // prof.partitions_per_sm
    sms: list[_SMState] = []
    for sm_idx in range(prof.sms):
        sm_units = [([0] * u.count if u.scope == SCOPE_SM else []) for u in units]
        part_units = [
            [([0] * u.count if u.scope == SCOPE_PARTITION else []) for u in units]
            for _ in range(prof.partitions_per_sm)
        ]
        sms.append(
            _SMState(
                index=sm_idx,
                part_regs_free=[regs_per_partition] * prof.partitions_per_sm,
                sm_unit_free_at=sm_units,
                part_unit_free_at=part_units,
                part_last_issued=[None] * prof.partitions_per_sm,
            )
        )

    last_on_stream: dict[int, int] = {}
    grids: list[_GridState] = []
    for g_idx, g_spec in enumerate(plan.grids):
        pred = last_on_stream.get(g_spec.stream)
        last_on_stream[g_spec.stream] = g_idx
        grids.append(_GridState(spec=g_spec, stream_pred=pred))

    tmpl_stalls: list[dict[str, int]] = [
        {
            "launch": 0,
            "issued": 0,
            "dependency": 0,
            "barrier": 0,
            "memory_queue": 0,
            "unit_busy": 0,
            "issue_slot": 0,
        }
        for _ in templates
    ]

    l2 = _L2Subsystem(prof, mem_cfg)
    useful_bytes_total = 0
    load_sectors_total = 0
    store_sectors_total = 0
    retries_total = 0

    # Heap of scheduled issue token completions: (ready_cycle, seq, warp, slot, gen)
    token_heap: list[tuple[int, int, _WarpState, int, int]] = []
    # Heap of scheduled memory sector returns: (return_cycle, seq, mem_op)
    mem_return_heap: list[tuple[int, int, _MemOpRequest]] = []
    event_seq = 0
    last_sm = prof.sms - 1
    next_q = 0
    peak_resident_ctas = 0
    now = 0

    while True:
        # 1. Completions: issue tokens and memory sector returns scheduled for now.
        while token_heap and token_heap[0][0] == now:
            _, _, warp, slot, gen = heapq.heappop(token_heap)
            if warp.token_gen.get(slot) == gen:
                warp.token_visible[slot] = True
                warp.token_pending[slot] = False

        while mem_return_heap and mem_return_heap[0][0] == now:
            _, _, mem_op = heapq.heappop(mem_return_heap)
            mem_op.remaining_sectors -= 1
            if mem_op.remaining_sectors == 0:
                mem_op.cta.pending_mem_ops -= 1
                if (
                    mem_op.token_slot >= 0
                    and mem_op.warp.token_gen.get(mem_op.token_slot) == mem_op.token_gen
                ):
                    mem_op.warp.token_visible[mem_op.token_slot] = True
                    mem_op.warp.token_pending[mem_op.token_slot] = False

        # 2. Retirement: CTA retires when all warps finished, every defined token is visible,
        # and every load and store has completed.
        retiring_ctas: list[_CTAState] = []
        for sm in sms:
            remaining_ctas: list[_CTAState] = []
            for cta in sm.resident_ctas:
                all_done = (
                    all(w.finished for w in cta.warps)
                    and not any(pending for w in cta.warps for pending in w.token_pending.values())
                    and cta.pending_mem_ops == 0
                )
                if all_done:
                    cta.retired = True
                    retiring_ctas.append(cta)
                    grid = grids[cta.grid_idx]
                    grid.retired_ctas += 1
                    if grid.retired_ctas == grid.spec.ctas:
                        grid.completed = True
                        grid.end = now
                else:
                    remaining_ctas.append(cta)
            sm.resident_ctas = remaining_ctas

        # 3. Grid launch: launchable when stream predecessor and all after grids completed,
        # and after graph_launch_cycles when interval.graph_launch is true.
        if not plan.interval_graph_launch or now >= prof.graph_launch_cycles:
            for grid in grids:
                if grid.launchable_cycle is None:
                    stream_ok = grid.stream_pred is None or grids[grid.stream_pred].completed
                    after_ok = all(grids[a].completed for a in grid.spec.after)
                    if stream_ok and after_ok:
                        grid.launchable_cycle = now
                        grid.dispatch_ready = now + prof.grid_launch_cycles

        # 4. CTA dispatch: grids with dispatch_ready <= now in submission order, gated by next_q.
        window_end_q = (now + 1) * 65536
        now_q = now * 65536
        for g_idx, grid in enumerate(grids):
            if next_q >= window_end_q:
                break
            if grid.dispatch_ready is None or grid.dispatch_ready > now:
                continue
            tmpl = templates[grid.spec.template]
            while grid.dispatched_ctas < grid.spec.ctas and next_q < window_end_q:
                admitted_sm: _SMState | None = None
                placement: tuple[list[int], list[int]] | None = None
                for offset in range(1, prof.sms + 1):
                    cand_idx = (last_sm + offset) % prof.sms
                    cand_sm = sms[cand_idx]
                    trial = _try_admit(cand_sm, tmpl, prof)
                    if trial is not None:
                        admitted_sm = cand_sm
                        placement = trial
                        break
                if admitted_sm is None or placement is None:
                    break

                warp_parts, next_part_regs = placement
                admitted_sm.blocks_used += 1
                admitted_sm.warps_used += tmpl.warps
                admitted_sm.smem_used += tmpl.cta_smem
                admitted_sm.part_regs_free = next_part_regs

                seq = admitted_sm.admission_seq
                admitted_sm.admission_seq += 1
                admitted_sm.ctas_admitted += 1

                cta = _CTAState(
                    grid_idx=g_idx,
                    cta_in_grid=grid.dispatched_ctas,
                    template_idx=grid.spec.template,
                    sm_idx=admitted_sm.index,
                    seq=seq,
                    admit_cycle=now,
                    eligible_cycle=now + prof.cta_launch_cycles,
                )
                warp_id = 0
                for role_idx, role in enumerate(tmpl.roles):
                    role_end = role.first_op + role.op_count
                    for _ in range(role.warps):
                        part = warp_parts[warp_id]
                        cta.warps.append(
                            _WarpState(
                                cta=cta,
                                warp_id=warp_id,
                                partition=part,
                                role_idx=role_idx,
                                role_first_op=role.first_op,
                                pc=role.first_op,
                                role_end=role_end,
                            )
                        )
                        warp_id += 1

                admitted_sm.resident_ctas.append(cta)
                if grid.start is None:
                    grid.start = now
                grid.dispatched_ctas += 1
                last_sm = admitted_sm.index
                next_q = max(next_q, now_q) + prof.cta_dispatch_q16

        resident_now = sum(len(sm.resident_ctas) for sm in sms)
        if resident_now > peak_resident_ctas:
            peak_resident_ctas = resident_now

        # 5. Barrier release: closed generations from earlier cycle schedule/release warps.
        for sm in sms:
            for cta in sm.resident_ctas:
                for bar in cta.barriers.values():
                    if bar.closed_generations:
                        elig = (
                            now
                            + prof.barrier_release_cycles
                            + prof.barrier_cycles_per_warp * bar.warps_required
                        )
                        for gen_warps in bar.closed_generations:
                            if elig == now:
                                for w in gen_warps:
                                    w.waiting_barrier = None
                            else:
                                bar.pending_releases.append((elig, gen_warps))
                        bar.closed_generations.clear()
                    if bar.pending_releases:
                        still_pending: list[tuple[int, list[_WarpState]]] = []
                        for elig, gen_warps in bar.pending_releases:
                            if elig == now:
                                for w in gen_warps:
                                    w.waiting_barrier = None
                            else:
                                still_pending.append((elig, gen_warps))
                        bar.pending_releases = still_pending

        # 6. Issue: SM index order, partition index order, arbitration order.
        for sm in sms:
            part_warps: list[list[_WarpState]] = [[] for _ in range(prof.partitions_per_sm)]
            for cta in sm.resident_ctas:
                if now < cta.eligible_cycle:
                    unfinished_count = sum(1 for w in cta.warps if not w.finished)
                    tmpl_stalls[cta.template_idx]["launch"] += unfinished_count
                    continue
                for warp in cta.warps:
                    if not warp.finished:
                        part_warps[warp.partition].append(warp)

            for part_idx in range(prof.partitions_per_sm):
                candidates = part_warps[part_idx]
                if not candidates:
                    continue

                if prof.arbitration == ARB_OLDEST or sm.part_last_issued[part_idx] is None:
                    candidates.sort(key=lambda w: (w.cta.seq, w.warp_id))
                else:
                    last_key = sm.part_last_issued[part_idx]
                    assert last_key is not None
                    candidates.sort(
                        key=lambda w: (0 if (w.cta.seq, w.warp_id) > last_key else 1, w.cta.seq, w.warp_id)
                    )

                slots_left = prof.issue_per_partition
                for warp in candidates:
                    stalls = tmpl_stalls[warp.cta.template_idx]
                    tmpl = templates[warp.cta.template_idx]

                    if warp.waiting_barrier is not None:
                        stalls["barrier"] += 1
                        continue

                    _advance_zero_cost(warp, tmpl)
                    if warp.finished:
                        continue
                    if warp.waiting_barrier is not None:
                        stalls["barrier"] += 1
                        continue

                    op = tmpl.ops[warp.pc]
                    if op.kind == OP_WAIT:
                        stalls["dependency"] += 1
                        continue

                    if op.kind == OP_ISSUE:
                        if warp.issue_rem == op.b and not all(
                            warp.token_visible.get(dep, False) for dep in op.deps
                        ):
                            stalls["dependency"] += 1
                            continue

                        free_list = _unit_free_list(sm, part_idx, op.a, units)
                        chosen_inst = -1
                        for inst_idx, free_at in enumerate(free_list):
                            if free_at <= now:
                                chosen_inst = inst_idx
                                break
                        if chosen_inst < 0:
                            stalls["unit_busy"] += 1
                            continue

                        if slots_left <= 0:
                            stalls["issue_slot"] += 1
                            continue

                        unit = units[op.a]
                        free_list[chosen_inst] = now + unit.interval
                        slots_left -= 1
                        sm.part_last_issued[part_idx] = (warp.cta.seq, warp.warp_id)
                        stalls["issued"] += 1

                        warp.issue_rem -= 1
                        if warp.issue_rem == 0:
                            if op.c >= 0:
                                gen = warp.token_gen.get(op.c, 0) + 1
                                warp.token_gen[op.c] = gen
                                warp.token_visible[op.c] = False
                                warp.token_pending[op.c] = True
                                event_seq += 1
                                heapq.heappush(
                                    token_heap,
                                    (now + unit.latency, event_seq, warp, op.c, gen),
                                )
                            warp.pc += 1
                            _advance_zero_cost(warp, tmpl)
                    else:
                        # op.kind in (OP_LOAD, OP_STORE)
                        if not all(warp.token_visible.get(dep, False) for dep in op.deps):
                            stalls["dependency"] += 1
                            continue

                        useful_bytes, sorted_sectors, sector_masks = _coalesce_mem_op(
                            warp, op, tmpl, prof, buffers
                        )
                        if sm.port_used_sectors + len(sorted_sectors) > mem_cfg.sm_queue_sectors:
                            stalls["memory_queue"] += 1
                            continue

                        free_list = _unit_free_list(sm, part_idx, op.a, units)
                        chosen_inst = -1
                        for inst_idx, free_at in enumerate(free_list):
                            if free_at <= now:
                                chosen_inst = inst_idx
                                break
                        if chosen_inst < 0:
                            stalls["unit_busy"] += 1
                            continue

                        if slots_left <= 0:
                            stalls["issue_slot"] += 1
                            continue

                        unit = units[op.a]
                        free_list[chosen_inst] = now + unit.interval
                        slots_left -= 1
                        sm.part_last_issued[part_idx] = (warp.cta.seq, warp.warp_id)
                        stalls["issued"] += 1

                        useful_bytes_total += useful_bytes
                        token_gen = 0
                        if op.c >= 0:
                            token_gen = warp.token_gen.get(op.c, 0) + 1
                            warp.token_gen[op.c] = token_gen
                            warp.token_visible[op.c] = False
                            warp.token_pending[op.c] = True

                        warp.cta.pending_mem_ops += 1
                        mem_req = _MemOpRequest(
                            cta=warp.cta,
                            warp=warp,
                            token_slot=op.c,
                            token_gen=token_gen,
                            remaining_sectors=len(sorted_sectors),
                        )
                        is_write = op.kind == OP_STORE
                        prev_line: int | None = None
                        for sec_addr in sorted_sectors:
                            line_addr = sec_addr & ~127
                            new_line = prev_line is None or line_addr != prev_line
                            prev_line = line_addr
                            sm.port_fifo.append(
                                (sec_addr, is_write, sector_masks[sec_addr], new_line, mem_req)
                            )
                        sm.port_used_sectors += len(sorted_sectors)

                        warp.pc += 1
                        _advance_zero_cost(warp, tmpl)

        # End of Phase 6: SM request ports run in SM index order.
        port_freed_slots = [0] * prof.sms
        for sm in sms:
            while (
                sm.port_fifo
                and now >= sm.port_retry_cycle
                and sm.port_next_q < (now + 1) * 65536
            ):
                sec_addr, is_write, byte_mask, new_line, mem_req = sm.port_fifo[0]
                accepted, result_cycle = l2.access(sec_addr, is_write, byte_mask, now)
                if not accepted:
                    retries_total += 1
                    sm.port_retry_cycle = result_cycle
                    break
                sm.port_fifo.popleft()
                port_freed_slots[sm.index] += 1
                sm.port_next_q = (
                    max(sm.port_next_q, now * 65536)
                    + mem_cfg.sm_sector_q16
                    + (mem_cfg.sm_line_q16 if new_line else 0)
                )
                if is_write:
                    store_sectors_total += 1
                else:
                    load_sectors_total += 1
                event_seq += 1
                heapq.heappush(
                    mem_return_heap,
                    (result_cycle + mem_cfg.return_cycles, event_seq, mem_req),
                )

        # End of cycle: free accepted port queue slots and return resources of retiring CTAs.
        for sm in sms:
            sm.port_used_sectors -= port_freed_slots[sm.index]

        for cta in retiring_ctas:
            sm = sms[cta.sm_idx]
            tmpl = templates[cta.template_idx]
            sm.blocks_used -= 1
            sm.warps_used -= tmpl.warps
            sm.smem_used -= tmpl.cta_smem
            for warp in cta.warps:
                sm.part_regs_free[warp.partition] += tmpl.reg_per_warp

        if all(grid.completed for grid in grids):
            return {
                "schema": OUTPUT_SCHEMA,
                "cycles": now,
                "grids": [{"start": g.start, "end": g.end} for g in grids],
                "templates": [
                    {
                        "occupancy": tmpl.occupancy,
                        "limit": tmpl.limit,
                        "stalls": dict(tmpl_stalls[idx]),
                    }
                    for idx, tmpl in enumerate(templates)
                ],
                "ctas_per_sm": [sm.ctas_admitted for sm in sms],
                "peak_resident_ctas": peak_resident_ctas,
                "memory": {
                    "useful_bytes": useful_bytes_total,
                    "load_sectors": load_sectors_total,
                    "store_sectors": store_sectors_total,
                    "l2_hits": l2.l2_hits,
                    "l2_merges": l2.l2_merges,
                    "l2_misses": l2.l2_misses,
                    "retries": retries_total,
                    "dram_read_sectors": l2.dram_read_sectors,
                    "dram_write_sectors": l2.dram_write_sectors,
                },
            }

        # Deadlock check: if no future events and nothing ready for cycle now + 1, fail.
        has_future = False
        if token_heap or mem_return_heap:
            has_future = True
        elif plan.interval_graph_launch and now < prof.graph_launch_cycles:
            has_future = True
        elif retiring_ctas:
            has_future = True
        elif any(sm.port_fifo for sm in sms):
            has_future = True
        elif any(
            g.launchable_cycle is not None and g.dispatch_ready is not None and g.dispatch_ready > now
            for g in grids
        ):
            has_future = True
        elif any(
            g.dispatch_ready is not None
            and g.dispatch_ready <= now
            and g.dispatched_ctas < g.spec.ctas
            and any(_try_admit(sm, templates[g.spec.template], prof) is not None for sm in sms)
            for g in grids
        ):
            has_future = True
        else:
            for sm in sms:
                if any(f > now for lst in sm.sm_unit_free_at for f in lst):
                    has_future = True
                    break
                if any(f > now for pl in sm.part_unit_free_at for lst in pl for f in lst):
                    has_future = True
                    break
                for cta in sm.resident_ctas:
                    if cta.eligible_cycle > now:
                        has_future = True
                        break
                    if (
                        all(w.finished for w in cta.warps)
                        and not any(pending for w in cta.warps for pending in w.token_pending.values())
                        and cta.pending_mem_ops == 0
                    ):
                        has_future = True
                        break
                    if any(b.closed_generations or b.pending_releases for b in cta.barriers.values()):
                        has_future = True
                        break
                    tmpl = templates[cta.template_idx]
                    for w in cta.warps:
                        if w.finished or w.waiting_barrier is not None:
                            continue
                        op = tmpl.ops[w.pc]
                        if op.kind == OP_ISSUE:
                            deps_ok = (w.issue_rem < op.b) or all(
                                w.token_visible.get(dep, False) for dep in op.deps
                            )
                            if deps_ok and any(
                                f <= now for f in _unit_free_list(sm, w.partition, op.a, units)
                            ):
                                has_future = True
                                break
                        elif op.kind in (OP_LOAD, OP_STORE):
                            deps_ok = all(w.token_visible.get(dep, False) for dep in op.deps)
                            if deps_ok and any(
                                f <= now for f in _unit_free_list(sm, w.partition, op.a, units)
                            ):
                                _, sorted_sectors, _ = _coalesce_mem_op(w, op, tmpl, prof, buffers)
                                if sm.port_used_sectors + len(sorted_sectors) <= mem_cfg.sm_queue_sectors:
                                    has_future = True
                                    break
                    if has_future:
                        break
                if has_future:
                    break

        if not has_future:
            raise EngineError(_describe_deadlock(sms, grids, templates, now))

        now += 1


def main(argv: list[str] | None = None) -> int:
    """Minimal CLI mirroring sm120-engine run/occupancy."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2 or args[0] not in ("run", "occupancy"):
        sys.stderr.write("usage: reference_engine.py <run|occupancy> <lowered.txt>\n")
        return 2
    cmd, path = args
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        obj = run(text) if cmd == "run" else occupancy(text)
    except (OSError, EngineError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

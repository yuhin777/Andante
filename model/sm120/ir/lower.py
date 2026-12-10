"""Deterministic lowering to and strict parsing of andante.sm120.lowered.v1.

Indexing rules (order-preserving and plan-label-independent):
- Units: sorted by unit name in the board profile (profile keys are hardware
  names, not plan labels; sorting by name makes unit indices independent of
  profile JSON key order and independent of all plan labels/IDs).
- Templates: indexed by order of first reference in the plan's ``grids`` list
  (unused templates are rejected during plan validation).
- Grids: indexed in ``grids`` list order.
- Token slots: per role, assigned ``0, 1, ...`` in DFS pre-order definition
  order (including nested loop bodies) and never reused within the role.
- Ops: flattened per template in role order, with ``first_op``/``op_count``
  giving each role's contiguous slice and loop ``b`` giving the flattened op
  count of that loop's body.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping

from .plan import (
    BarrierOp,
    ExecutionPlan,
    IssueOp,
    LoopOp,
    PlanOp,
    WaitOp,
    load_plan,
)
from .profile import BoardProfile, load_profile

LOWERED_SCHEMA = "andante.sm120.lowered.v1"
MAX_INT32 = (1 << 31) - 1
MAX_BARRIERS_PER_CTA = 1024

_STRICT_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)")


class LowerError(ValueError):
    """Raised when reading or lowering an andante.sm120.lowered.v1 artifact fails."""


@dataclass(frozen=True)
class LoweredProfile:
    """Lowered integer board parameters."""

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
    cta_dispatch_per_cycle: int
    issue_per_partition: int
    barrier_release_cycles: int
    arbitration: int

    @property
    def partitions(self) -> int:
        return self.partitions_per_sm

    @property
    def regs_per_partition(self) -> int:
        return self.regs_per_sm // self.partitions_per_sm


@dataclass(frozen=True)
class LoweredUnit:
    """Lowered unit service parameters."""

    scope: int  # 0=partition, 1=sm
    count: int
    interval: int
    latency: int


@dataclass(frozen=True)
class LoweredRole:
    """Lowered warp role slice inside a template's flat op array."""

    warps: int
    first_op: int
    op_count: int


@dataclass(frozen=True)
class LoweredOp:
    """Lowered operation record."""

    kind: int  # 0=issue, 1=wait, 2=barrier, 3=loop
    a: int
    b: int
    c: int
    d: int
    deps: tuple[int, ...]


@dataclass(frozen=True)
class LoweredTemplate:
    """Lowered CTA template."""

    threads: int
    regs_per_thread: int
    static_smem: int
    dynamic_smem: int
    roles: tuple[LoweredRole, ...]
    ops: tuple[LoweredOp, ...]


@dataclass(frozen=True)
class LoweredGrid:
    """Lowered grid launch record."""

    stream: int
    template: int
    ctas: int
    after: tuple[int, ...]


@dataclass(frozen=True)
class LoweredPlan:
    """In-memory representation of an andante.sm120.lowered.v1 file."""

    schema: str
    profile: LoweredProfile
    units: tuple[LoweredUnit, ...]
    templates: tuple[LoweredTemplate, ...]
    grids: tuple[LoweredGrid, ...]


def ordered_template_ids(plan: ExecutionPlan) -> tuple[str, ...]:
    """Return template IDs ordered by first reference in `plan.grids`."""
    seen: set[str] = set()
    ordered: list[str] = []
    for grid in plan.grids:
        if grid.template not in seen:
            seen.add(grid.template)
            ordered.append(grid.template)
    return tuple(ordered)


def _lower_role_ops(
    ops: tuple[PlanOp, ...],
    *,
    unit_indices: dict[str, int],
    scopes: list[dict[str, int]],
    next_slot: list[int],
    out_ops: list[LoweredOp],
) -> None:
    def lookup_slot(token: str) -> int:
        for scope in reversed(scopes):
            if token in scope:
                return scope[token]
        raise LowerError(f"Internal error: undefined token {token!r} during lowering")

    for op in ops:
        if isinstance(op, IssueOp):
            deps = tuple(lookup_slot(tok) for tok in op.after)
            if op.token is not None:
                slot = next_slot[0]
                next_slot[0] += 1
                scopes[-1][op.token] = slot
            else:
                slot = -1
            out_ops.append(
                LoweredOp(
                    kind=0,
                    a=unit_indices[op.unit],
                    b=op.n,
                    c=slot,
                    d=0,
                    deps=deps,
                )
            )
        elif isinstance(op, WaitOp):
            deps = tuple(lookup_slot(tok) for tok in op.tokens)
            out_ops.append(LoweredOp(kind=1, a=0, b=0, c=-1, d=0, deps=deps))
        elif isinstance(op, BarrierOp):
            out_ops.append(LoweredOp(kind=2, a=op.id, b=op.warps, c=-1, d=0, deps=()))
        elif isinstance(op, LoopOp):
            loop_pos = len(out_ops)
            out_ops.append(LoweredOp(kind=3, a=op.count, b=0, c=-1, d=0, deps=()))
            body_start = len(out_ops)
            scopes.append({})
            try:
                _lower_role_ops(
                    op.body,
                    unit_indices=unit_indices,
                    scopes=scopes,
                    next_slot=next_slot,
                    out_ops=out_ops,
                )
            finally:
                scopes.pop()
            body_count = len(out_ops) - body_start
            out_ops[loop_pos] = LoweredOp(
                kind=3,
                a=op.count,
                b=body_count,
                c=-1,
                d=0,
                deps=(),
            )
        else:
            raise LowerError(f"Unsupported op object {type(op).__name__}")


def lower_to_plan(
    plan: ExecutionPlan | str | Any,
    profile: BoardProfile | str | Any,
) -> LoweredPlan:
    """Validate and lower a plan and board profile into a LoweredPlan."""
    prof = load_profile(profile)
    exec_plan = load_plan(plan, profile=prof)

    lowered_profile = LoweredProfile(
        core_mhz=prof.core_mhz,
        sms=prof.sms,
        partitions_per_sm=prof.partitions_per_sm,
        warp_size=prof.warp_size,
        max_threads_per_block=prof.max_threads_per_block,
        max_blocks_per_sm=prof.max_blocks_per_sm,
        max_warps_per_sm=prof.max_warps_per_sm,
        regs_per_sm=prof.regs_per_sm,
        max_regs_per_thread=prof.max_regs_per_thread,
        reg_alloc_unit=prof.reg_alloc_unit,
        smem_per_sm=prof.smem_per_sm,
        smem_per_block_optin=prof.smem_per_block_optin,
        smem_reserved_per_block=prof.smem_reserved_per_block,
        smem_alloc_unit=prof.smem_alloc_unit,
        barriers_per_cta=prof.barriers_per_cta,
        grid_launch_cycles=prof.grid_launch_cycles,
        cta_launch_cycles=prof.cta_launch_cycles,
        cta_dispatch_per_cycle=prof.cta_dispatch_per_cycle,
        issue_per_partition=prof.issue_per_partition,
        barrier_release_cycles=prof.barrier_release_cycles,
        arbitration=0 if prof.arbitration == "oldest" else 1,
    )

    sorted_units = prof.sorted_unit_names()
    unit_indices = {name: idx for idx, name in enumerate(sorted_units)}
    lowered_units = tuple(
        LoweredUnit(
            scope=0 if prof.units[name].scope == "partition" else 1,
            count=prof.units[name].count,
            interval=prof.units[name].interval,
            latency=prof.units[name].latency,
        )
        for name in sorted_units
    )

    tmpl_ids = ordered_template_ids(exec_plan)
    tmpl_indices = {tid: idx for idx, tid in enumerate(tmpl_ids)}
    lowered_templates: list[LoweredTemplate] = []
    for tid in tmpl_ids:
        tmpl = exec_plan.templates[tid]
        flat_ops: list[LoweredOp] = []
        lowered_roles: list[LoweredRole] = []
        for role in tmpl.roles:
            first_op = len(flat_ops)
            _lower_role_ops(
                role.program,
                unit_indices=unit_indices,
                scopes=[{}],
                next_slot=[0],
                out_ops=flat_ops,
            )
            op_count = len(flat_ops) - first_op
            lowered_roles.append(
                LoweredRole(warps=role.warps, first_op=first_op, op_count=op_count)
            )
        lowered_templates.append(
            LoweredTemplate(
                threads=tmpl.threads,
                regs_per_thread=tmpl.regs_per_thread,
                static_smem=tmpl.static_smem,
                dynamic_smem=tmpl.dynamic_smem,
                roles=tuple(lowered_roles),
                ops=tuple(flat_ops),
            )
        )

    grid_indices = {grid.id: idx for idx, grid in enumerate(exec_plan.grids)}
    lowered_grids = tuple(
        LoweredGrid(
            stream=grid.stream,
            template=tmpl_indices[grid.template],
            ctas=grid.ctas,
            after=tuple(grid_indices[dep] for dep in grid.after),
        )
        for grid in exec_plan.grids
    )

    return LoweredPlan(
        schema=LOWERED_SCHEMA,
        profile=lowered_profile,
        units=lowered_units,
        templates=tuple(lowered_templates),
        grids=lowered_grids,
    )


def format_lowered(lowered: LoweredPlan) -> str:
    """Serialize a LoweredPlan to the canonical andante.sm120.lowered.v1 ASCII format."""
    p = lowered.profile
    lines: list[str] = [
        lowered.schema,
        " ".join(
            str(v)
            for v in (
                "profile",
                p.core_mhz,
                p.sms,
                p.partitions_per_sm,
                p.warp_size,
                p.max_threads_per_block,
                p.max_blocks_per_sm,
                p.max_warps_per_sm,
                p.regs_per_sm,
                p.max_regs_per_thread,
                p.reg_alloc_unit,
                p.smem_per_sm,
                p.smem_per_block_optin,
                p.smem_reserved_per_block,
                p.smem_alloc_unit,
                p.barriers_per_cta,
                p.grid_launch_cycles,
                p.cta_launch_cycles,
                p.cta_dispatch_per_cycle,
                p.issue_per_partition,
                p.barrier_release_cycles,
                p.arbitration,
            )
        ),
        f"units {len(lowered.units)}",
    ]
    for unit in lowered.units:
        lines.append(f"unit {unit.scope} {unit.count} {unit.interval} {unit.latency}")

    lines.append(f"templates {len(lowered.templates)}")
    for tmpl in lowered.templates:
        lines.append(
            f"template {tmpl.threads} {tmpl.regs_per_thread} "
            f"{tmpl.static_smem} {tmpl.dynamic_smem} {len(tmpl.roles)} {len(tmpl.ops)}"
        )
        for role in tmpl.roles:
            lines.append(f"role {role.warps} {role.first_op} {role.op_count}")
        for op in tmpl.ops:
            tail = " ".join(str(d) for d in op.deps)
            if tail:
                lines.append(
                    f"op {op.kind} {op.a} {op.b} {op.c} {op.d} {len(op.deps)} {tail}"
                )
            else:
                lines.append(f"op {op.kind} {op.a} {op.b} {op.c} {op.d} 0")

    lines.append(f"grids {len(lowered.grids)}")
    for grid in lowered.grids:
        tail = " ".join(str(g) for g in grid.after)
        if tail:
            lines.append(
                f"grid {grid.stream} {grid.template} {grid.ctas} {len(grid.after)} {tail}"
            )
        else:
            lines.append(f"grid {grid.stream} {grid.template} {grid.ctas} 0")

    lines.append("end")
    return "\n".join(lines) + "\n"


def lower(
    plan: ExecutionPlan | str | Any,
    profile: BoardProfile | str | Any,
) -> str:
    """Validate and lower a plan and profile into canonical andante.sm120.lowered.v1 text."""
    return format_lowered(lower_to_plan(plan, profile))


def _parse_int_token(token: str, label: str, line_no: int) -> int:
    if not _STRICT_INT_RE.fullmatch(token):
        raise LowerError(f"Line {line_no}: expected integer for {label}, got {token!r}")
    value = int(token)
    if value > MAX_INT32:
        raise LowerError(
            f"Line {line_no}: integer {value} for {label} exceeds max {MAX_INT32}"
        )
    return value


def _ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den


def _round_up(num: int, unit: int) -> int:
    return _ceil_div(num, unit) * unit


def _validate_lowered_role_slice(
    ops: tuple[LoweredOp, ...],
    start: int,
    end: int,
    *,
    tmpl_idx: int,
    role_idx: int,
    used_slots: set[int],
    visible_slots: frozenset[int],
    barrier_warps: dict[int, int],
) -> None:
    local_slots: set[int] = set()
    idx = start
    while idx < end:
        op = ops[idx]
        if op.kind == 0:
            for dep in op.deps:
                if dep not in visible_slots and dep not in local_slots:
                    raise LowerError(
                        f"Template {tmpl_idx} role {role_idx} op {idx}: "
                        f"token slot {dep} is not defined in current scope"
                    )
            if op.c >= 0:
                if op.c in used_slots:
                    raise LowerError(
                        f"Template {tmpl_idx} role {role_idx} op {idx}: "
                        f"token slot {op.c} is reused within the role"
                    )
                used_slots.add(op.c)
                local_slots.add(op.c)
            idx += 1
        elif op.kind == 1:
            for dep in op.deps:
                if dep not in visible_slots and dep not in local_slots:
                    raise LowerError(
                        f"Template {tmpl_idx} role {role_idx} op {idx}: "
                        f"token slot {dep} is not defined in current scope"
                    )
            idx += 1
        elif op.kind == 2:
            if op.a in barrier_warps and barrier_warps[op.a] != op.b:
                raise LowerError(
                    f"Template {tmpl_idx} role {role_idx} op {idx}: "
                    f"barrier {op.a} warps {op.b} disagrees with {barrier_warps[op.a]}"
                )
            barrier_warps[op.a] = op.b
            idx += 1
        elif op.kind == 3:
            body_start = idx + 1
            body_end = body_start + op.b
            if body_end > end:
                raise LowerError(
                    f"Template {tmpl_idx} role {role_idx} op {idx}: "
                    f"loop body count {op.b} overflows enclosing scope end {end}"
                )
            _validate_lowered_role_slice(
                ops,
                body_start,
                body_end,
                tmpl_idx=tmpl_idx,
                role_idx=role_idx,
                used_slots=used_slots,
                visible_slots=visible_slots | local_slots,
                barrier_warps=barrier_warps,
            )
            idx = body_end
        else:
            raise LowerError(f"Unknown op kind {op.kind}")


def read_lowered(text: str) -> LoweredPlan:
    """Strictly parse and validate andante.sm120.lowered.v1 ASCII text."""
    if not isinstance(text, str):
        raise LowerError(f"Expected lowered plan text as str, got {type(text).__name__}")
    if not text.isascii():
        raise LowerError("Lowered plan must contain only ASCII characters")
    if "\r" in text:
        raise LowerError("Lowered plan must use LF line endings")
    body = text[:-1] if text.endswith("\n") else text
    if not body:
        raise LowerError(f"Missing header; expected {LOWERED_SCHEMA!r}")

    raw_lines = body.split("\n")
    tokens_per_line: list[tuple[int, list[str]]] = []
    for idx, line in enumerate(raw_lines, start=1):
        if not line:
            raise LowerError(f"Line {idx}: empty lines are not allowed")
        if line != line.strip(" "):
            raise LowerError(f"Line {idx}: leading or trailing spaces are not allowed")
        parts = line.split(" ")
        if any(not part or any(ch.isspace() for ch in part) for part in parts):
            raise LowerError(f"Line {idx}: fields must be separated by single ASCII spaces")
        tokens_per_line.append((idx, parts))

    pos = 0

    def next_line(expected_tag: str) -> tuple[int, list[str]]:
        nonlocal pos
        if pos >= len(tokens_per_line):
            raise LowerError(f"Unexpected end of file; expected {expected_tag!r}")
        line_no, parts = tokens_per_line[pos]
        pos += 1
        tag = parts[0]
        if tag != expected_tag:
            raise LowerError(
                f"Line {line_no}: expected record tag {expected_tag!r}, got {tag!r}"
            )
        return line_no, parts

    # 1. Header
    hdr_line_no, hdr_parts = tokens_per_line[0]
    pos = 1
    if hdr_parts != [LOWERED_SCHEMA]:
        hdr_text = " ".join(hdr_parts)
        raise LowerError(
            f"Line {hdr_line_no}: missing or invalid header {hdr_text!r}; "
            f"expected {LOWERED_SCHEMA!r}"
        )

    # 2. Profile
    prof_line_no, prof_parts = next_line("profile")
    if len(prof_parts) != 22:
        raise LowerError(
            f"Line {prof_line_no}: 'profile' requires 21 integer fields, got {len(prof_parts) - 1}"
        )
    p_ints = [_parse_int_token(tok, f"profile[{i}]", prof_line_no) for i, tok in enumerate(prof_parts[1:])]
    (
        core_mhz,
        sms,
        partitions_per_sm,
        warp_size,
        max_threads_per_block,
        max_blocks_per_sm,
        max_warps_per_sm,
        regs_per_sm,
        max_regs_per_thread,
        reg_alloc_unit,
        smem_per_sm,
        smem_per_block_optin,
        smem_reserved_per_block,
        smem_alloc_unit,
        barriers_per_cta,
        grid_launch_cycles,
        cta_launch_cycles,
        cta_dispatch_per_cycle,
        issue_per_partition,
        barrier_release_cycles,
        arbitration,
    ) = p_ints

    if not (100 <= core_mhz <= 5000):
        raise LowerError(f"Line {prof_line_no}: core_mhz {core_mhz} must be in [100, 5000]")
    if warp_size != 32:
        raise LowerError(f"Line {prof_line_no}: warp_size {warp_size} must be 32")
    for field_name, val in (
        ("sms", sms),
        ("partitions_per_sm", partitions_per_sm),
        ("max_threads_per_block", max_threads_per_block),
        ("max_blocks_per_sm", max_blocks_per_sm),
        ("max_warps_per_sm", max_warps_per_sm),
        ("regs_per_sm", regs_per_sm),
        ("max_regs_per_thread", max_regs_per_thread),
        ("reg_alloc_unit", reg_alloc_unit),
        ("smem_alloc_unit", smem_alloc_unit),
        ("cta_dispatch_per_cycle", cta_dispatch_per_cycle),
        ("issue_per_partition", issue_per_partition),
    ):
        if val < 1:
            raise LowerError(f"Line {prof_line_no}: {field_name} ({val}) must be >= 1")
    for field_name, val in (
        ("smem_per_sm", smem_per_sm),
        ("smem_per_block_optin", smem_per_block_optin),
        ("smem_reserved_per_block", smem_reserved_per_block),
        ("barriers_per_cta", barriers_per_cta),
        ("grid_launch_cycles", grid_launch_cycles),
        ("cta_launch_cycles", cta_launch_cycles),
        ("barrier_release_cycles", barrier_release_cycles),
    ):
        if val < 0:
            raise LowerError(f"Line {prof_line_no}: {field_name} ({val}) must be >= 0")
    if barriers_per_cta > MAX_BARRIERS_PER_CTA:
        raise LowerError(
            f"Line {prof_line_no}: barriers_per_cta ({barriers_per_cta}) must be <= {MAX_BARRIERS_PER_CTA}"
        )
    if arbitration not in (0, 1):
        raise LowerError(f"Line {prof_line_no}: arbitration ({arbitration}) must be 0 or 1")
    if regs_per_sm % partitions_per_sm != 0:
        raise LowerError(
            f"Line {prof_line_no}: regs_per_sm ({regs_per_sm}) must divide evenly by "
            f"partitions ({partitions_per_sm})"
        )

    lowered_profile = LoweredProfile(
        core_mhz=core_mhz,
        sms=sms,
        partitions_per_sm=partitions_per_sm,
        warp_size=warp_size,
        max_threads_per_block=max_threads_per_block,
        max_blocks_per_sm=max_blocks_per_sm,
        max_warps_per_sm=max_warps_per_sm,
        regs_per_sm=regs_per_sm,
        max_regs_per_thread=max_regs_per_thread,
        reg_alloc_unit=reg_alloc_unit,
        smem_per_sm=smem_per_sm,
        smem_per_block_optin=smem_per_block_optin,
        smem_reserved_per_block=smem_reserved_per_block,
        smem_alloc_unit=smem_alloc_unit,
        barriers_per_cta=barriers_per_cta,
        grid_launch_cycles=grid_launch_cycles,
        cta_launch_cycles=cta_launch_cycles,
        cta_dispatch_per_cycle=cta_dispatch_per_cycle,
        issue_per_partition=issue_per_partition,
        barrier_release_cycles=barrier_release_cycles,
        arbitration=arbitration,
    )

    # 3. Units
    u_hdr_line, u_hdr_parts = next_line("units")
    if len(u_hdr_parts) != 2:
        raise LowerError(f"Line {u_hdr_line}: 'units' requires 1 field, got {len(u_hdr_parts) - 1}")
    num_units = _parse_int_token(u_hdr_parts[1], "units count", u_hdr_line)
    if num_units < 0:
        raise LowerError(f"Line {u_hdr_line}: units count ({num_units}) must be >= 0")

    units_list: list[LoweredUnit] = []
    for u_idx in range(num_units):
        u_line, u_parts = next_line("unit")
        if len(u_parts) != 5:
            raise LowerError(
                f"Line {u_line}: 'unit' requires 4 fields, got {len(u_parts) - 1}"
            )
        scope = _parse_int_token(u_parts[1], f"unit[{u_idx}].scope", u_line)
        count = _parse_int_token(u_parts[2], f"unit[{u_idx}].count", u_line)
        interval = _parse_int_token(u_parts[3], f"unit[{u_idx}].interval", u_line)
        latency = _parse_int_token(u_parts[4], f"unit[{u_idx}].latency", u_line)
        if scope not in (0, 1):
            raise LowerError(f"Line {u_line}: unit[{u_idx}] scope ({scope}) must be 0 or 1")
        if count < 1:
            raise LowerError(f"Line {u_line}: unit[{u_idx}] count ({count}) must be >= 1")
        if interval < 1:
            raise LowerError(f"Line {u_line}: unit[{u_idx}] interval ({interval}) must be >= 1")
        if latency < interval:
            raise LowerError(
                f"Line {u_line}: unit[{u_idx}] latency ({latency}) must be >= interval ({interval})"
            )
        units_list.append(LoweredUnit(scope=scope, count=count, interval=interval, latency=latency))

    # 4. Templates
    t_hdr_line, t_hdr_parts = next_line("templates")
    if len(t_hdr_parts) != 2:
        raise LowerError(
            f"Line {t_hdr_line}: 'templates' requires 1 field, got {len(t_hdr_parts) - 1}"
        )
    num_templates = _parse_int_token(t_hdr_parts[1], "templates count", t_hdr_line)
    if num_templates < 1:
        raise LowerError(f"Line {t_hdr_line}: templates count ({num_templates}) must be >= 1")

    templates_list: list[LoweredTemplate] = []
    for t_idx in range(num_templates):
        t_line, t_parts = next_line("template")
        if len(t_parts) != 7:
            raise LowerError(
                f"Line {t_line}: 'template' requires 6 fields, got {len(t_parts) - 1}"
            )
        threads = _parse_int_token(t_parts[1], f"template[{t_idx}].threads", t_line)
        regs_per_thread = _parse_int_token(t_parts[2], f"template[{t_idx}].regs_per_thread", t_line)
        static_smem = _parse_int_token(t_parts[3], f"template[{t_idx}].static_smem", t_line)
        dynamic_smem = _parse_int_token(t_parts[4], f"template[{t_idx}].dynamic_smem", t_line)
        num_roles = _parse_int_token(t_parts[5], f"template[{t_idx}].roles", t_line)
        num_ops = _parse_int_token(t_parts[6], f"template[{t_idx}].ops", t_line)

        if threads < 1 or threads > max_threads_per_block:
            raise LowerError(
                f"Line {t_line}: template[{t_idx}] threads ({threads}) out of range [1, {max_threads_per_block}]"
            )
        if regs_per_thread < 1 or regs_per_thread > max_regs_per_thread:
            raise LowerError(
                f"Line {t_line}: template[{t_idx}] regs_per_thread ({regs_per_thread}) out of range [1, {max_regs_per_thread}]"
            )
        if static_smem < 0 or dynamic_smem < 0:
            raise LowerError(f"Line {t_line}: template[{t_idx}] shared memory must be >= 0")
        req_smem = static_smem + dynamic_smem
        if req_smem > smem_per_block_optin:
            raise LowerError(
                f"Line {t_line}: template[{t_idx}] static+dynamic smem ({req_smem}) exceeds smem_per_block_optin ({smem_per_block_optin})"
            )
        cta_warps = _ceil_div(threads, warp_size)
        if cta_warps > max_warps_per_sm:
            raise LowerError(
                f"Line {t_line}: template[{t_idx}] warps ({cta_warps}) exceeds max_warps_per_sm ({max_warps_per_sm})"
            )
        regs_per_partition = regs_per_sm // partitions_per_sm
        regs_per_warp = _round_up(regs_per_thread * warp_size, reg_alloc_unit)
        max_warps_by_regs = partitions_per_sm * (regs_per_partition // regs_per_warp)
        if max_warps_by_regs < cta_warps:
            raise LowerError(
                f"Line {t_line}: template[{t_idx}] exceeds per-partition register budget "
                f"(warps={cta_warps}, regs_per_warp={regs_per_warp}, "
                f"regs_per_partition={regs_per_partition}, regs_per_sm={regs_per_sm})"
            )
        total_smem = req_smem + smem_reserved_per_block
        cta_smem = _round_up(total_smem, smem_alloc_unit) if total_smem > 0 else 0
        if cta_smem > smem_per_sm:
            raise LowerError(
                f"Line {t_line}: template[{t_idx}] CTA smem ({cta_smem}) exceeds smem_per_sm ({smem_per_sm})"
            )
        if num_roles < 1:
            raise LowerError(f"Line {t_line}: template[{t_idx}] roles ({num_roles}) must be >= 1")
        if num_ops < 0:
            raise LowerError(f"Line {t_line}: template[{t_idx}] ops ({num_ops}) must be >= 0")

        roles_list: list[LoweredRole] = []
        expected_first_op = 0
        role_warps_sum = 0
        for r_idx in range(num_roles):
            r_line, r_parts = next_line("role")
            if len(r_parts) != 4:
                raise LowerError(
                    f"Line {r_line}: 'role' requires 3 fields, got {len(r_parts) - 1}"
                )
            warps = _parse_int_token(r_parts[1], f"role[{r_idx}].warps", r_line)
            first_op = _parse_int_token(r_parts[2], f"role[{r_idx}].first_op", r_line)
            op_count = _parse_int_token(r_parts[3], f"role[{r_idx}].op_count", r_line)
            if warps < 1:
                raise LowerError(f"Line {r_line}: role[{r_idx}] warps ({warps}) must be >= 1")
            if first_op != expected_first_op:
                raise LowerError(
                    f"Line {r_line}: role[{r_idx}] first_op ({first_op}) must equal {expected_first_op}"
                )
            if op_count < 0 or first_op + op_count > num_ops:
                raise LowerError(
                    f"Line {r_line}: role[{r_idx}] op range [{first_op}, {first_op + op_count}) "
                    f"out of bounds for template[{t_idx}] ops ({num_ops})"
                )
            expected_first_op += op_count
            role_warps_sum += warps
            roles_list.append(LoweredRole(warps=warps, first_op=first_op, op_count=op_count))

        if expected_first_op != num_ops:
            raise LowerError(
                f"Template {t_idx} role op counts sum to {expected_first_op}, expected {num_ops}"
            )
        if role_warps_sum != cta_warps:
            raise LowerError(
                f"Template {t_idx} role warps sum to {role_warps_sum}, expected {cta_warps}"
            )

        ops_list: list[LoweredOp] = []
        for op_idx in range(num_ops):
            op_line, op_parts = next_line("op")
            if len(op_parts) < 7:
                raise LowerError(
                    f"Line {op_line}: 'op' requires at least 6 fields, got {len(op_parts) - 1}"
                )
            kind = _parse_int_token(op_parts[1], f"op[{op_idx}].kind", op_line)
            a = _parse_int_token(op_parts[2], f"op[{op_idx}].a", op_line)
            b = _parse_int_token(op_parts[3], f"op[{op_idx}].b", op_line)
            c = _parse_int_token(op_parts[4], f"op[{op_idx}].c", op_line)
            d = _parse_int_token(op_parts[5], f"op[{op_idx}].d", op_line)
            deps_count = _parse_int_token(op_parts[6], f"op[{op_idx}].deps_count", op_line)
            if deps_count < 0:
                raise LowerError(
                    f"Line {op_line}: op[{op_idx}] deps count ({deps_count}) must be >= 0"
                )
            if len(op_parts) != 7 + deps_count:
                raise LowerError(
                    f"Line {op_line}: op[{op_idx}] declares {deps_count} deps, "
                    f"expected {7 + deps_count} tokens, got {len(op_parts)}"
                )
            deps = tuple(
                _parse_int_token(tok, f"op[{op_idx}].deps[{j}]", op_line)
                for j, tok in enumerate(op_parts[7:])
            )
            if len(set(deps)) != len(deps):
                raise LowerError(f"Line {op_line}: op[{op_idx}] contains duplicate dep slots")

            if kind == 0:  # issue
                if not (0 <= a < num_units):
                    raise LowerError(
                        f"Line {op_line}: issue unit index {a} out of range [0, {num_units})"
                    )
                if b < 1:
                    raise LowerError(f"Line {op_line}: issue group count {b} must be >= 1")
                if c < -1 or d != 0:
                    raise LowerError(
                        f"Line {op_line}: invalid issue fields c={c}, d={d}"
                    )
                if any(dep < 0 for dep in deps):
                    raise LowerError(f"Line {op_line}: negative dep slot in issue")
            elif kind == 1:  # wait
                if a != 0 or b != 0 or c != -1 or d != 0:
                    raise LowerError(
                        f"Line {op_line}: invalid wait fields a={a}, b={b}, c={c}, d={d}"
                    )
                if deps_count < 1 or any(dep < 0 for dep in deps):
                    raise LowerError(f"Line {op_line}: wait requires >= 1 non-negative dep slots")
            elif kind == 2:  # barrier
                if not (0 <= a < barriers_per_cta):
                    raise LowerError(
                        f"Line {op_line}: barrier ID {a} out of range [0, {barriers_per_cta})"
                    )
                if not (1 <= b <= cta_warps):
                    raise LowerError(
                        f"Line {op_line}: barrier warps {b} out of range [1, {cta_warps}]"
                    )
                if c != -1 or d != 0 or deps_count != 0:
                    raise LowerError(f"Line {op_line}: invalid barrier fields c={c}, d={d}, deps={deps_count}")
            elif kind == 3:  # loop
                if a < 1 or b < 0 or c != -1 or d != 0 or deps_count != 0:
                    raise LowerError(
                        f"Line {op_line}: invalid loop fields a={a}, b={b}, c={c}, d={d}, deps={deps_count}"
                    )
            else:
                raise LowerError(f"Line {op_line}: unknown op kind {kind}")

            ops_list.append(LoweredOp(kind=kind, a=a, b=b, c=c, d=d, deps=deps))

        ops_tuple = tuple(ops_list)
        barrier_warps: dict[int, int] = {}
        for r_idx, role in enumerate(roles_list):
            _validate_lowered_role_slice(
                ops_tuple,
                role.first_op,
                role.first_op + role.op_count,
                tmpl_idx=t_idx,
                role_idx=r_idx,
                used_slots=set(),
                visible_slots=frozenset(),
                barrier_warps=barrier_warps,
            )

        templates_list.append(
            LoweredTemplate(
                threads=threads,
                regs_per_thread=regs_per_thread,
                static_smem=static_smem,
                dynamic_smem=dynamic_smem,
                roles=tuple(roles_list),
                ops=ops_tuple,
            )
        )

    # 5. Grids
    g_hdr_line, g_hdr_parts = next_line("grids")
    if len(g_hdr_parts) != 2:
        raise LowerError(
            f"Line {g_hdr_line}: 'grids' requires 1 field, got {len(g_hdr_parts) - 1}"
        )
    num_grids = _parse_int_token(g_hdr_parts[1], "grids count", g_hdr_line)
    if num_grids < 1:
        raise LowerError(f"Line {g_hdr_line}: grids count ({num_grids}) must be >= 1")

    grids_list: list[LoweredGrid] = []
    for g_idx in range(num_grids):
        g_line, g_parts = next_line("grid")
        if len(g_parts) < 5:
            raise LowerError(
                f"Line {g_line}: 'grid' requires at least 4 fields, got {len(g_parts) - 1}"
            )
        stream = _parse_int_token(g_parts[1], f"grid[{g_idx}].stream", g_line)
        tmpl_idx = _parse_int_token(g_parts[2], f"grid[{g_idx}].template", g_line)
        ctas = _parse_int_token(g_parts[3], f"grid[{g_idx}].ctas", g_line)
        after_count = _parse_int_token(g_parts[4], f"grid[{g_idx}].after_count", g_line)
        if stream < 0:
            raise LowerError(f"Line {g_line}: grid[{g_idx}] stream ({stream}) must be >= 0")
        if not (0 <= tmpl_idx < num_templates):
            raise LowerError(
                f"Line {g_line}: grid[{g_idx}] template index {tmpl_idx} out of range [0, {num_templates})"
            )
        if ctas < 1:
            raise LowerError(f"Line {g_line}: grid[{g_idx}] ctas ({ctas}) must be >= 1")
        if after_count < 0:
            raise LowerError(
                f"Line {g_line}: grid[{g_idx}] after count ({after_count}) must be >= 0"
            )
        if len(g_parts) != 5 + after_count:
            raise LowerError(
                f"Line {g_line}: grid[{g_idx}] declares {after_count} after deps, "
                f"expected {5 + after_count} tokens, got {len(g_parts)}"
            )
        after = tuple(
            _parse_int_token(tok, f"grid[{g_idx}].after[{j}]", g_line)
            for j, tok in enumerate(g_parts[5:])
        )
        if len(set(after)) != len(after):
            raise LowerError(f"Line {g_line}: grid[{g_idx}] contains duplicate after indices")
        for dep in after:
            if not (0 <= dep < g_idx):
                raise LowerError(
                    f"Line {g_line}: grid[{g_idx}] after index {dep} out of range [0, {g_idx})"
                )
        grids_list.append(
            LoweredGrid(stream=stream, template=tmpl_idx, ctas=ctas, after=after)
        )

    # 6. End
    end_line, end_parts = next_line("end")
    if len(end_parts) != 1:
        raise LowerError(f"Line {end_line}: 'end' takes no arguments")
    if pos != len(tokens_per_line):
        extra_line, extra_parts = tokens_per_line[pos]
        raise LowerError(f"Line {extra_line}: unexpected trailing record {extra_parts[0]!r} after 'end'")

    return LoweredPlan(
        schema=LOWERED_SCHEMA,
        profile=lowered_profile,
        units=tuple(units_list),
        templates=tuple(templates_list),
        grids=tuple(grids_list),
    )

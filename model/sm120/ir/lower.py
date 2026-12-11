"""Deterministic lowering to and strict parsing of andante.sm120.lowered.v3, v4 and v5.

Indexing rules (order-preserving and plan-label-independent):
- Units: sorted by unit name in the board profile (profile keys are hardware
  names, not plan labels; sorting by name makes unit indices independent of
  profile JSON key order and independent of all plan labels/IDs).
- Resources (`v5`): sorted by effective resource name in the board profile.
- Arrays (`v4`/`v5`): sorted lexicographically by array ID in the plan's ``arrays`` map.
- Buffers: sorted lexicographically by buffer ID in the plan's ``buffers`` map.
- Templates: indexed by order of first reference in the plan's ``grids`` list
  (unused templates are rejected during plan validation).
- Grids: indexed in ``grids`` list order.
- Token slots: per role, assigned ``0, 1, ...`` in DFS pre-order definition
  order (including nested loop bodies) and never reused within the role.
- Ops: flattened per template in role order, with ``first_op``/``op_count``
  giving each role's contiguous slice and loop ``b`` giving the flattened op
  count of that loop's body. Auxiliary records (``mem``, ``smem``, ``idx``,
  ``gather``, ``slot``) immediately follow their parent ``op`` and do not count
  toward ``ops`` or loop body counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from .plan import (
    BUFFER_ALIGN,
    MAX_ADDR,
    MAX_PANEL_SLOTS,
    MAX_SLOT_MOD,
    PLAN_SCHEMA_V4,
    PLAN_SCHEMA_V5,
    VALID_ACCESS_BYTES,
    VALID_ATOMIC_BYTES,
    VALID_CP_ASYNC_BULK_BYTES,
    AddressSpec,
    AtomicOp,
    BarrierOp,
    CpAsyncOp,
    ExecutionPlan,
    IndexSpec,
    IssueOp,
    LoadOp,
    LoopOp,
    PanelAcquireOp,
    PanelCommitOp,
    PanelReleaseOp,
    PanelWaitOp,
    PlanOp,
    SharedLoadOp,
    SharedStoreOp,
    ShuffleOp,
    SlotSpec,
    StoreOp,
    WaitOp,
    _affine_extrema,
    _check_index_bounds,
    _check_slot_bounds,
    _gather_max_offset,
    _is_lower_sha256,
    _normalize_arrays_dir,
    _read_and_verify_array_file,
    _shared_min_addr,
    _validate_array_relpath,
    load_plan,
)
from .profile import (
    MAX_L1_SETS,
    MAX_L1_WAYS,
    PROFILE_SCHEMA_V4,
    BoardProfile,
    load_profile,
)

LOWERED_SCHEMA_V3 = "andante.sm120.lowered.v3"
LOWERED_SCHEMA_V4 = "andante.sm120.lowered.v4"
LOWERED_SCHEMA_V5 = "andante.sm120.lowered.v5"
LOWERED_SCHEMA = LOWERED_SCHEMA_V3
LOWERED_SCHEMAS = frozenset(
    {LOWERED_SCHEMA_V3, LOWERED_SCHEMA_V4, LOWERED_SCHEMA_V5}
)

MAX_INT32 = (1 << 31) - 1
MAX_BARRIERS_PER_CTA = 1024
DTYPE_INT32 = 0
DTYPE_INT64 = 1

_STRICT_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)")


class LowerError(ValueError):
    """Raised when reading or lowering an andante.sm120.lowered.v3, v4 or v5 artifact fails."""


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
    cta_dispatch_q16: int
    issue_per_partition: int
    barrier_release_cycles: int
    arbitration: int
    barrier_cycles_per_warp: int
    graph_launch_cycles: int

    @property
    def partitions(self) -> int:
        return self.partitions_per_sm

    @property
    def regs_per_partition(self) -> int:
        return self.regs_per_sm // self.partitions_per_sm


@dataclass(frozen=True)
class LoweredMemory:
    """Lowered global memory, L2 and DRAM parameters."""

    l2_mhz: int
    l2_partitions: int
    l2_sets: int
    l2_ways: int
    l2_mshrs: int
    l2_merge_limit: int
    l2_lookup_queue: int
    l2_hash: int  # 0=linear, 1=xor7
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
class LoweredL1:
    """Lowered per-SM L1D and shared-memory SRAM parameters (v5)."""

    l1_smem_total_bytes: int = 0
    l1_sets: int = 1
    l1_ways: int = 1
    l1_hit_cycles: int = 1


@dataclass(frozen=True)
class LoweredUnit:
    """Lowered unit service parameters."""

    scope: int  # 0=partition, 1=sm
    count: int
    interval: int
    latency: int
    resource_id: int = 0


@dataclass(frozen=True)
class LoweredArray:
    """Lowered external binary array descriptor and validated value extrema."""

    dtype: int  # 0=int32, 1=int64
    numel: int
    sha256: str
    relpath: str
    min_val: int | None = None
    max_val: int | None = None


@dataclass(frozen=True)
class LoweredBuffer:
    """Lowered global buffer placement."""

    base: int
    bytes: int


@dataclass(frozen=True)
class LoweredIndex:
    """Lowered IndexSpec record attached to dynamic loops, dynamic lanes, or gather."""

    array: int
    offset: int
    cta: int
    cta_div: int
    warp: int
    lane: int
    loop: tuple[int, ...]

    @property
    def depth(self) -> int:
        return len(self.loop)


@dataclass(frozen=True)
class LoweredGather:
    """Lowered piecewise-quotient/remainder gather descriptor."""

    div_val: int
    mul_q: int
    mul_r: int
    index: LoweredIndex


@dataclass(frozen=True)
class LoweredSlot:
    """Lowered panel slot selector."""

    base: int
    warp: int
    loop: int
    offset: int
    mod: int


@dataclass(frozen=True)
class LoweredMem:
    """Lowered affine memory descriptor attached to load, store or cp_async ops."""

    bytes: int
    lanes_is_idx: int
    lanes_val: int
    offset: int
    cta: int
    warp: int
    lane: int
    has_gather: int
    loop: tuple[int, ...]

    @property
    def lanes(self) -> int:
        return self.lanes_val

    @property
    def depth(self) -> int:
        return len(self.loop)


@dataclass(frozen=True)
class LoweredSmem:
    """Lowered affine shared-memory descriptor attached to shared_load, shared_store or atomic."""

    bytes: int
    lanes_is_idx: int
    lanes_val: int
    offset: int
    warp: int
    lane: int
    loop: tuple[int, ...]

    @property
    def lanes(self) -> int:
        return self.lanes_val

    @property
    def depth(self) -> int:
        return len(self.loop)


@dataclass(frozen=True)
class LoweredRole:
    """Lowered warp role slice inside a template's flat op array."""

    warps: int
    first_op: int
    op_count: int


@dataclass(frozen=True)
class LoweredOp:
    """Lowered operation record."""

    kind: int  # 0..14
    a: int
    b: int
    c: int
    d: int
    deps: tuple[int, ...]
    mem: LoweredMem | None = None
    idx: LoweredIndex | None = None
    gather: LoweredGather | None = None
    slot: LoweredSlot | None = None
    smem: LoweredSmem | None = None


@dataclass(frozen=True)
class LoweredTemplate:
    """Lowered CTA template."""

    threads: int
    regs_per_thread: int
    static_smem: int
    dynamic_smem: int
    roles: tuple[LoweredRole, ...]
    ops: tuple[LoweredOp, ...]
    panel_slots: int = 0


@dataclass(frozen=True)
class LoweredGrid:
    """Lowered grid launch record."""

    stream: int
    template: int
    ctas: int
    after: tuple[int, ...]


@dataclass(frozen=True)
class LoweredInterval:
    """Lowered measurement interval flags."""

    graph_launch: int  # 0 or 1


@dataclass(frozen=True)
class LoweredPlan:
    """In-memory representation of an andante.sm120.lowered.v3, v4 or v5 file."""

    schema: str
    profile: LoweredProfile
    memory: LoweredMemory
    interval: LoweredInterval
    units: tuple[LoweredUnit, ...]
    buffers: tuple[LoweredBuffer, ...]
    templates: tuple[LoweredTemplate, ...]
    grids: tuple[LoweredGrid, ...]
    arrays: tuple[LoweredArray, ...] = ()
    l1: LoweredL1 = LoweredL1()


def ordered_template_ids(plan: ExecutionPlan) -> tuple[str, ...]:
    """Return template IDs ordered by first reference in `plan.grids`."""
    seen: set[str] = set()
    ordered: list[str] = []
    for grid in plan.grids:
        if grid.template not in seen:
            seen.add(grid.template)
            ordered.append(grid.template)
    return tuple(ordered)


def ordered_buffer_ids(plan: ExecutionPlan) -> tuple[str, ...]:
    """Return buffer IDs in deterministic sorted order."""
    return tuple(sorted(plan.buffers))


def ordered_array_ids(plan: ExecutionPlan) -> tuple[str, ...]:
    """Return array IDs in deterministic sorted order."""
    return tuple(sorted(plan.arrays))


def _lower_index_spec(spec: IndexSpec, array_indices: dict[str, int]) -> LoweredIndex:
    return LoweredIndex(
        array=array_indices[spec.array],
        offset=spec.offset,
        cta=spec.cta,
        cta_div=spec.cta_div,
        warp=spec.warp,
        lane=spec.lane,
        loop=spec.loop,
    )


def _lower_slot_spec(spec: SlotSpec) -> LoweredSlot:
    return LoweredSlot(
        base=spec.base,
        warp=spec.warp,
        loop=spec.loop,
        offset=spec.offset,
        mod=spec.mod,
    )


def _lower_role_ops(
    ops: tuple[PlanOp, ...],
    *,
    unit_indices: dict[str, int],
    array_indices: dict[str, int],
    buffer_indices: dict[str, int],
    scopes: list[dict[str, int]],
    next_slot: list[int],
    out_ops: list[LoweredOp],
) -> None:
    def lookup_slot(token: str) -> int:
        for scope in reversed(scopes):
            if token in scope:
                return scope[token]
        raise LowerError(f"Internal error: undefined token {token!r} during lowering")

    def resolve_deps_and_slot(
        after: tuple[str, ...], token: str | None
    ) -> tuple[tuple[int, ...], int]:
        deps = tuple(lookup_slot(tok) for tok in after)
        if token is not None:
            slot = next_slot[0]
            next_slot[0] += 1
            scopes[-1][token] = slot
        else:
            slot = -1
        return deps, slot

    for op in ops:
        if isinstance(op, (IssueOp, ShuffleOp)):
            deps, slot = resolve_deps_and_slot(op.after, op.token)
            out_ops.append(
                LoweredOp(
                    kind=11 if isinstance(op, ShuffleOp) else 0,
                    a=unit_indices[op.unit],
                    b=op.n,
                    c=slot,
                    d=0,
                    deps=deps,
                )
            )
        elif isinstance(op, (LoadOp, StoreOp, CpAsyncOp)):
            deps, slot = resolve_deps_and_slot(op.after, op.token)
            if isinstance(op, LoadOp):
                kind = 4
                op_d = 1 if op.cache == "ca" else 0
            elif isinstance(op, StoreOp):
                kind = 5
                op_d = 0
            else:
                kind = 6
                op_d = 0
            if isinstance(op.lanes, IndexSpec):
                lanes_is_idx = 1
                lanes_val = 0
                lanes_idx = _lower_index_spec(op.lanes, array_indices)
            else:
                lanes_is_idx = 0
                lanes_val = op.lanes
                lanes_idx = None
            if op.address.gather is not None:
                has_gather = 1
                gather_rec = LoweredGather(
                    div_val=op.address.gather.div,
                    mul_q=op.address.gather.mul_q,
                    mul_r=op.address.gather.mul_r,
                    index=_lower_index_spec(op.address.gather.index, array_indices),
                )
            else:
                has_gather = 0
                gather_rec = None
            slot_rec = _lower_slot_spec(op.slot) if isinstance(op, CpAsyncOp) else None
            out_ops.append(
                LoweredOp(
                    kind=kind,
                    a=unit_indices[op.unit],
                    b=buffer_indices[op.buffer],
                    c=slot,
                    d=op_d,
                    deps=deps,
                    mem=LoweredMem(
                        bytes=op.bytes,
                        lanes_is_idx=lanes_is_idx,
                        lanes_val=lanes_val,
                        offset=op.address.offset,
                        cta=op.address.cta,
                        warp=op.address.warp,
                        lane=op.address.lane,
                        has_gather=has_gather,
                        loop=op.address.loop,
                    ),
                    idx=lanes_idx,
                    gather=gather_rec,
                    slot=slot_rec,
                )
            )
        elif isinstance(op, (SharedLoadOp, SharedStoreOp, AtomicOp)):
            deps, slot = resolve_deps_and_slot(op.after, op.token)
            if isinstance(op, SharedLoadOp):
                kind = 12
            elif isinstance(op, SharedStoreOp):
                kind = 13
            else:
                kind = 14
            if isinstance(op.lanes, IndexSpec):
                lanes_is_idx = 1
                lanes_val = 0
                lanes_idx = _lower_index_spec(op.lanes, array_indices)
            else:
                lanes_is_idx = 0
                lanes_val = op.lanes
                lanes_idx = None
            out_ops.append(
                LoweredOp(
                    kind=kind,
                    a=unit_indices[op.unit],
                    b=op.n,
                    c=slot,
                    d=0,
                    deps=deps,
                    idx=lanes_idx,
                    smem=LoweredSmem(
                        bytes=op.bytes,
                        lanes_is_idx=lanes_is_idx,
                        lanes_val=lanes_val,
                        offset=op.address.offset,
                        warp=op.address.warp,
                        lane=op.address.lane,
                        loop=op.address.loop,
                    ),
                )
            )
        elif isinstance(op, WaitOp):
            deps = tuple(lookup_slot(tok) for tok in op.tokens)
            out_ops.append(LoweredOp(kind=1, a=0, b=0, c=-1, d=0, deps=deps))
        elif isinstance(op, BarrierOp):
            out_ops.append(LoweredOp(kind=2, a=op.id, b=op.warps, c=-1, d=0, deps=()))
        elif isinstance(op, LoopOp):
            loop_pos = len(out_ops)
            if isinstance(op.count, IndexSpec):
                loop_a = 0
                loop_d = 1
                loop_idx = _lower_index_spec(op.count, array_indices)
            else:
                loop_a = op.count
                loop_d = 0
                loop_idx = None
            out_ops.append(
                LoweredOp(kind=3, a=loop_a, b=0, c=-1, d=loop_d, deps=(), idx=loop_idx)
            )
            body_start = len(out_ops)
            scopes.append({})
            try:
                _lower_role_ops(
                    op.body,
                    unit_indices=unit_indices,
                    array_indices=array_indices,
                    buffer_indices=buffer_indices,
                    scopes=scopes,
                    next_slot=next_slot,
                    out_ops=out_ops,
                )
            finally:
                scopes.pop()
            body_count = len(out_ops) - body_start
            out_ops[loop_pos] = LoweredOp(
                kind=3,
                a=loop_a,
                b=body_count,
                c=-1,
                d=loop_d,
                deps=(),
                idx=loop_idx,
            )
        elif isinstance(op, PanelAcquireOp):
            out_ops.append(
                LoweredOp(kind=7, a=0, b=0, c=-1, d=0, deps=(), slot=_lower_slot_spec(op.slot))
            )
        elif isinstance(op, PanelCommitOp):
            out_ops.append(
                LoweredOp(
                    kind=8,
                    a=op.producers,
                    b=op.readers,
                    c=-1,
                    d=0,
                    deps=(),
                    slot=_lower_slot_spec(op.slot),
                )
            )
        elif isinstance(op, PanelWaitOp):
            out_ops.append(
                LoweredOp(kind=9, a=0, b=0, c=-1, d=0, deps=(), slot=_lower_slot_spec(op.slot))
            )
        elif isinstance(op, PanelReleaseOp):
            out_ops.append(
                LoweredOp(kind=10, a=0, b=0, c=-1, d=0, deps=(), slot=_lower_slot_spec(op.slot))
            )
        else:
            raise LowerError(f"Unsupported op object {type(op).__name__}")


def lower_to_plan(
    plan: ExecutionPlan | str | Path | Any,
    profile: BoardProfile | str | Path | Any,
    arrays_dir: str | Path | None = None,
) -> LoweredPlan:
    """Validate and lower a plan and board profile into a LoweredPlan."""
    prof = load_profile(profile)
    exec_plan = load_plan(plan, profile=prof, arrays_dir=arrays_dir)
    if exec_plan.schema == PLAN_SCHEMA_V5 or prof.schema == PROFILE_SCHEMA_V4:
        schema = LOWERED_SCHEMA_V5
    elif exec_plan.schema == PLAN_SCHEMA_V4:
        schema = LOWERED_SCHEMA_V4
    else:
        schema = LOWERED_SCHEMA_V3

    lowered_l1 = (
        LoweredL1(
            l1_smem_total_bytes=prof.l1_smem_total_bytes,
            l1_sets=prof.l1_sets,
            l1_ways=prof.l1_ways,
            l1_hit_cycles=prof.l1_hit_cycles,
        )
        if prof.schema == PROFILE_SCHEMA_V4
        else LoweredL1()
    )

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
        cta_dispatch_q16=prof.cta_dispatch_q16,
        issue_per_partition=prof.issue_per_partition,
        barrier_release_cycles=prof.barrier_release_cycles,
        arbitration=0 if prof.arbitration == "oldest" else 1,
        barrier_cycles_per_warp=prof.barrier_cycles_per_warp,
        graph_launch_cycles=prof.graph_launch_cycles,
    )

    lowered_memory = LoweredMemory(
        l2_mhz=prof.l2_mhz,
        l2_partitions=prof.l2_partitions,
        l2_sets=prof.l2_sets,
        l2_ways=prof.l2_ways,
        l2_mshrs=prof.l2_mshrs,
        l2_merge_limit=prof.l2_merge_limit,
        l2_lookup_queue=prof.l2_lookup_queue,
        l2_hash=0 if prof.l2_hash == "linear" else 1,
        dram_channels=prof.dram_channels,
        rop_cycles=prof.rop_cycles,
        return_cycles=prof.return_cycles,
        dram_latency_q16=prof.dram_latency_q16,
        dram_service_q16=prof.dram_service_q16,
        sm_sector_q16=prof.sm_sector_q16,
        sm_line_q16=prof.sm_line_q16,
        sm_queue_sectors=prof.sm_queue_sectors,
        l2_writeback_entries=prof.l2_writeback_entries,
        dram_banks=prof.dram_banks,
        dram_row_bytes=prof.dram_row_bytes,
        dram_row_miss_q16=prof.dram_row_miss_q16,
        dram_row_window=prof.dram_row_window,
    )

    sorted_units = prof.sorted_unit_names()
    unit_indices = {name: idx for idx, name in enumerate(sorted_units)}
    resource_indices = prof.resource_indices()
    lowered_units = tuple(
        LoweredUnit(
            scope=0 if prof.units[name].scope == "partition" else 1,
            count=prof.units[name].count,
            interval=prof.units[name].interval,
            latency=prof.units[name].latency,
            resource_id=resource_indices[prof.effective_resource(name)],
        )
        for name in sorted_units
    )

    sorted_arrays = ordered_array_ids(exec_plan)
    array_indices = {aid: idx for idx, aid in enumerate(sorted_arrays)}
    lowered_arrays = tuple(
        LoweredArray(
            dtype=DTYPE_INT32 if exec_plan.arrays[aid].dtype == "int32" else DTYPE_INT64,
            numel=exec_plan.arrays[aid].numel,
            sha256=exec_plan.arrays[aid].sha256,
            relpath=exec_plan.arrays[aid].file,
            min_val=exec_plan.arrays[aid].min_val,
            max_val=exec_plan.arrays[aid].max_val,
        )
        for aid in sorted_arrays
    )

    sorted_buffers = ordered_buffer_ids(exec_plan)
    buffer_indices = {bid: idx for idx, bid in enumerate(sorted_buffers)}
    lowered_buffers = tuple(
        LoweredBuffer(
            base=exec_plan.buffers[bid].base,
            bytes=exec_plan.buffers[bid].bytes,
        )
        for bid in sorted_buffers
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
                array_indices=array_indices,
                buffer_indices=buffer_indices,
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
                panel_slots=tmpl.panel_slots,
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
        schema=schema,
        profile=lowered_profile,
        memory=lowered_memory,
        interval=LoweredInterval(graph_launch=1 if exec_plan.interval.graph_launch else 0),
        units=lowered_units,
        buffers=lowered_buffers,
        templates=tuple(lowered_templates),
        grids=lowered_grids,
        arrays=lowered_arrays,
        l1=lowered_l1,
    )


def _format_idx_line(idx_spec: LoweredIndex) -> str:
    head = (
        f"idx {idx_spec.array} {idx_spec.offset} {idx_spec.cta} {idx_spec.cta_div} "
        f"{idx_spec.warp} {idx_spec.lane} {len(idx_spec.loop)}"
    )
    if not idx_spec.loop:
        return head
    tail = " ".join(str(coef) for coef in idx_spec.loop)
    return f"{head} {tail}"


def _format_gather_line(gather: LoweredGather) -> str:
    idx_spec = gather.index
    head = (
        f"gather {gather.div_val} {gather.mul_q} {gather.mul_r} "
        f"{idx_spec.array} {idx_spec.offset} {idx_spec.cta} {idx_spec.cta_div} "
        f"{idx_spec.warp} {idx_spec.lane} {len(idx_spec.loop)}"
    )
    if not idx_spec.loop:
        return head
    tail = " ".join(str(coef) for coef in idx_spec.loop)
    return f"{head} {tail}"


def _format_slot_line(slot: LoweredSlot) -> str:
    return f"slot {slot.base} {slot.warp} {slot.loop} {slot.offset} {slot.mod}"


def _format_smem_line(smem: LoweredSmem) -> str:
    head = (
        f"smem {smem.bytes} {smem.lanes_is_idx} {smem.lanes_val} "
        f"{smem.offset} {smem.warp} {smem.lane} {len(smem.loop)}"
    )
    if not smem.loop:
        return head
    tail = " ".join(str(coef) for coef in smem.loop)
    return f"{head} {tail}"


def _lowered_schema_version(schema: str) -> int:
    if schema == LOWERED_SCHEMA_V3:
        return 3
    if schema == LOWERED_SCHEMA_V4:
        return 4
    if schema == LOWERED_SCHEMA_V5:
        return 5
    raise LowerError(
        f"Unsupported lowered schema {schema!r}, expected one of {sorted(LOWERED_SCHEMAS)}"
    )


def format_lowered(lowered: LoweredPlan) -> str:
    """Serialize a LoweredPlan to the canonical andante.sm120.lowered.v3, v4 or v5 ASCII format."""
    version = _lowered_schema_version(lowered.schema)
    has_arrays = version >= 4
    is_v5 = version == 5
    if version == 3 and lowered.arrays:
        raise LowerError(f"Arrays are not permitted under {LOWERED_SCHEMA_V3}")
    if not is_v5 and lowered.l1 != LoweredL1():
        raise LowerError(f"Non-default l1 configuration is not permitted under {lowered.schema}")

    p = lowered.profile
    m = lowered.memory
    l1 = lowered.l1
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
                p.cta_dispatch_q16,
                p.issue_per_partition,
                p.barrier_release_cycles,
                p.arbitration,
                p.barrier_cycles_per_warp,
                p.graph_launch_cycles,
            )
        ),
        " ".join(
            str(v)
            for v in (
                "memory",
                m.l2_mhz,
                m.l2_partitions,
                m.l2_sets,
                m.l2_ways,
                m.l2_mshrs,
                m.l2_merge_limit,
                m.l2_lookup_queue,
                m.l2_hash,
                m.dram_channels,
                m.rop_cycles,
                m.return_cycles,
                m.dram_latency_q16,
                m.dram_service_q16,
                m.sm_sector_q16,
                m.sm_line_q16,
                m.sm_queue_sectors,
                m.l2_writeback_entries,
                m.dram_banks,
                m.dram_row_bytes,
                m.dram_row_miss_q16,
                m.dram_row_window,
            )
        ),
    ]
    if is_v5:
        lines.append(f"l1 {l1.l1_smem_total_bytes} {l1.l1_sets} {l1.l1_ways} {l1.l1_hit_cycles}")
    lines.extend(
        [
            f"interval {lowered.interval.graph_launch}",
            f"units {len(lowered.units)}",
        ]
    )
    for unit in lowered.units:
        if is_v5:
            lines.append(
                f"unit {unit.scope} {unit.count} {unit.interval} {unit.latency} {unit.resource_id}"
            )
        else:
            lines.append(f"unit {unit.scope} {unit.count} {unit.interval} {unit.latency}")

    if has_arrays:
        lines.append(f"arrays {len(lowered.arrays)}")
        for arr in lowered.arrays:
            lines.append(f"array {arr.dtype} {arr.numel} {arr.sha256} {arr.relpath}")

    lines.append(f"buffers {len(lowered.buffers)}")
    for buf in lowered.buffers:
        lines.append(f"buffer {buf.base} {buf.bytes}")

    lines.append(f"templates {len(lowered.templates)}")
    for tmpl in lowered.templates:
        if has_arrays:
            lines.append(
                f"template {tmpl.threads} {tmpl.regs_per_thread} "
                f"{tmpl.static_smem} {tmpl.dynamic_smem} {tmpl.panel_slots} "
                f"{len(tmpl.roles)} {len(tmpl.ops)}"
            )
        else:
            if tmpl.panel_slots != 0:
                raise LowerError(
                    f"panel_slots={tmpl.panel_slots} is not permitted under {LOWERED_SCHEMA_V3}"
                )
            lines.append(
                f"template {tmpl.threads} {tmpl.regs_per_thread} "
                f"{tmpl.static_smem} {tmpl.dynamic_smem} {len(tmpl.roles)} {len(tmpl.ops)}"
            )
        for role in tmpl.roles:
            lines.append(f"role {role.warps} {role.first_op} {role.op_count}")
        for op in tmpl.ops:
            if version == 3 and (
                op.kind > 5
                or op.d != 0
                or op.idx is not None
                or op.gather is not None
                or op.slot is not None
                or op.smem is not None
            ):
                raise LowerError(f"v4/v5 op kind {op.kind} or field not permitted under {LOWERED_SCHEMA_V3}")
            if version == 4 and (
                op.kind > 10
                or (op.kind != 3 and op.d != 0)
                or op.smem is not None
            ):
                raise LowerError(f"v5 op kind {op.kind} or field not permitted under {LOWERED_SCHEMA_V4}")
            tail = " ".join(str(d) for d in op.deps)
            if tail:
                lines.append(
                    f"op {op.kind} {op.a} {op.b} {op.c} {op.d} {len(op.deps)} {tail}"
                )
            else:
                lines.append(f"op {op.kind} {op.a} {op.b} {op.c} {op.d} 0")

            if op.kind == 3 and op.d == 1:
                if op.idx is None:
                    raise LowerError("Dynamic loop op is missing LoweredIndex record")
                lines.append(_format_idx_line(op.idx))
            elif op.kind in (4, 5, 6):
                if op.mem is None:
                    raise LowerError("Memory op is missing LoweredMem record")
                mm = op.mem
                loop_tail = " ".join(str(coef) for coef in mm.loop)
                if has_arrays:
                    head = (
                        f"mem {mm.bytes} {mm.lanes_is_idx} {mm.lanes_val} "
                        f"{mm.offset} {mm.cta} {mm.warp} {mm.lane} "
                        f"{mm.has_gather} {len(mm.loop)}"
                    )
                    lines.append(f"{head} {loop_tail}" if loop_tail else head)
                    if mm.lanes_is_idx == 1:
                        if op.idx is None:
                            raise LowerError("Memory op with lanes_is_idx=1 is missing LoweredIndex")
                        lines.append(_format_idx_line(op.idx))
                    elif mm.lanes_is_idx != 0:
                        raise LowerError(f"Invalid lanes_is_idx={mm.lanes_is_idx}")
                    if mm.has_gather == 1:
                        if op.gather is None:
                            raise LowerError("Memory op with has_gather=1 is missing LoweredGather")
                        lines.append(_format_gather_line(op.gather))
                    elif mm.has_gather != 0:
                        raise LowerError(f"Invalid has_gather={mm.has_gather}")
                    if op.kind == 6:
                        if op.slot is None:
                            raise LowerError("cp_async op is missing LoweredSlot record")
                        lines.append(_format_slot_line(op.slot))
                else:
                    if mm.lanes_is_idx != 0 or mm.has_gather != 0:
                        raise LowerError(
                            f"Dynamic lanes or gather not permitted under {LOWERED_SCHEMA_V3}"
                        )
                    head = (
                        f"mem {mm.bytes} {mm.lanes_val} {mm.offset} {mm.cta} "
                        f"{mm.warp} {mm.lane} {len(mm.loop)}"
                    )
                    lines.append(f"{head} {loop_tail}" if loop_tail else head)
            elif op.kind in (7, 8, 9, 10):
                if op.slot is None:
                    raise LowerError("Panel op is missing LoweredSlot record")
                lines.append(_format_slot_line(op.slot))
            elif op.kind in (12, 13, 14):
                if op.smem is None:
                    raise LowerError("Shared memory op is missing LoweredSmem record")
                sm = op.smem
                lines.append(_format_smem_line(sm))
                if sm.lanes_is_idx == 1:
                    if op.idx is None:
                        raise LowerError("Shared memory op with lanes_is_idx=1 is missing LoweredIndex")
                    lines.append(_format_idx_line(op.idx))
                elif sm.lanes_is_idx != 0:
                    raise LowerError(f"Invalid lanes_is_idx={sm.lanes_is_idx}")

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
    plan: ExecutionPlan | str | Path | Any,
    profile: BoardProfile | str | Path | Any,
    arrays_dir: str | Path | None = None,
) -> str:
    """Validate and lower a plan and profile into canonical lowered v3, v4 or v5 text."""
    return format_lowered(lower_to_plan(plan, profile, arrays_dir=arrays_dir))


def _parse_int_token(
    token: str,
    label: str,
    line_no: int,
    *,
    min_val: int = -MAX_INT32,
    max_val: int = MAX_INT32,
) -> int:
    if not _STRICT_INT_RE.fullmatch(token):
        raise LowerError(f"Line {line_no}: expected integer for {label}, got {token!r}")
    value = int(token)
    if value < min_val or value > max_val:
        raise LowerError(
            f"Line {line_no}: integer {value} for {label} outside [{min_val}, {max_val}]"
        )
    return value


def _parse_addr_token(
    token: str,
    label: str,
    line_no: int,
    *,
    min_val: int,
    max_val: int = MAX_ADDR,
) -> int:
    if not _STRICT_INT_RE.fullmatch(token):
        raise LowerError(f"Line {line_no}: expected integer for {label}, got {token!r}")
    value = int(token)
    if value < min_val or value > max_val:
        raise LowerError(
            f"Line {line_no}: integer {value} for {label} outside [{min_val}, {max_val}]"
        )
    return value


def _ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den


def _round_up(num: int, unit: int) -> int:
    return _ceil_div(num, unit) * unit


def _is_power_of_two(value: int) -> bool:
    return value >= 1 and (value & (value - 1)) == 0


def _parse_idx_fields(
    parts: list[str],
    start: int,
    num_arrays: int,
    label: str,
    line_no: int,
) -> LoweredIndex:
    if len(parts) < start + 7:
        raise LowerError(
            f"Line {line_no}: {label} IndexSpec requires at least 7 fields, got {len(parts) - start}"
        )
    arr_idx = _parse_int_token(parts[start], f"{label}.array", line_no, min_val=0)
    if arr_idx >= num_arrays:
        raise LowerError(
            f"Line {line_no}: {label} array index {arr_idx} out of range [0, {num_arrays})"
        )
    offset = _parse_addr_token(parts[start + 1], f"{label}.offset", line_no, min_val=-MAX_ADDR)
    cta = _parse_addr_token(parts[start + 2], f"{label}.cta", line_no, min_val=-MAX_ADDR)
    cta_div = _parse_int_token(parts[start + 3], f"{label}.cta_div", line_no, min_val=1)
    warp = _parse_addr_token(parts[start + 4], f"{label}.warp", line_no, min_val=-MAX_ADDR)
    lane = _parse_addr_token(parts[start + 5], f"{label}.lane", line_no, min_val=-MAX_ADDR)
    depth = _parse_int_token(parts[start + 6], f"{label}.depth", line_no, min_val=0)
    if len(parts) != start + 7 + depth:
        raise LowerError(
            f"Line {line_no}: {label} declares depth {depth}, "
            f"expected {start + 7 + depth} tokens, got {len(parts)}"
        )
    loop_coefs = tuple(
        _parse_addr_token(tok, f"{label}.loop[{k}]", line_no, min_val=-MAX_ADDR)
        for k, tok in enumerate(parts[start + 7 :])
    )
    return LoweredIndex(
        array=arr_idx,
        offset=offset,
        cta=cta,
        cta_div=cta_div,
        warp=warp,
        lane=lane,
        loop=loop_coefs,
    )


def _validate_lowered_role_slice(
    ops: tuple[LoweredOp, ...],
    start: int,
    end: int,
    *,
    tmpl_idx: int,
    role_idx: int,
    role_first_warp: int,
    role_warps: int,
    panel_slots: int,
    loop_depth: int,
    used_slots: set[int],
    visible_slots: frozenset[int],
    barrier_warps: dict[int, int],
) -> None:
    local_slots: set[int] = set()
    idx = start
    while idx < end:
        op = ops[idx]
        if op.kind in (0, 4, 5, 6, 11, 12, 13, 14):
            for dep in op.deps:
                if dep not in visible_slots and dep not in local_slots:
                    raise LowerError(
                        f"Template {tmpl_idx} role {role_idx} op {idx}: "
                        f"token slot {dep} is not defined in current scope"
                    )
            if op.kind in (4, 5, 6):
                if op.mem is None:
                    raise LowerError(
                        f"Template {tmpl_idx} role {role_idx} op {idx}: missing mem record"
                    )
                if len(op.mem.loop) != loop_depth:
                    raise LowerError(
                        f"Template {tmpl_idx} role {role_idx} op {idx}: "
                        f"mem loop depth {len(op.mem.loop)} != enclosing loop depth {loop_depth}"
                    )
                if op.mem.lanes_is_idx == 1:
                    if op.idx is None:
                        raise LowerError(
                            f"Template {tmpl_idx} role {role_idx} op {idx}: missing lanes idx record"
                        )
                    if len(op.idx.loop) != loop_depth:
                        raise LowerError(
                            f"Template {tmpl_idx} role {role_idx} op {idx}: "
                            f"lanes idx depth {len(op.idx.loop)} != enclosing loop depth {loop_depth}"
                        )
                if op.mem.has_gather == 1:
                    if op.gather is None:
                        raise LowerError(
                            f"Template {tmpl_idx} role {role_idx} op {idx}: missing gather record"
                        )
                    if len(op.gather.index.loop) != loop_depth:
                        raise LowerError(
                            f"Template {tmpl_idx} role {role_idx} op {idx}: "
                            f"gather idx depth {len(op.gather.index.loop)} != enclosing loop depth {loop_depth}"
                        )
                if op.kind == 6:
                    if op.slot is None:
                        raise LowerError(
                            f"Template {tmpl_idx} role {role_idx} op {idx}: missing slot record"
                        )
                    _check_slot_bounds(
                        base=op.slot.base,
                        warp=op.slot.warp,
                        loop=op.slot.loop,
                        offset=op.slot.offset,
                        mod=op.slot.mod,
                        enclosing_depth=loop_depth,
                        panel_slots=panel_slots,
                        role_first_warp=role_first_warp,
                        role_warps=role_warps,
                        location=f"template {tmpl_idx} role {role_idx} op {idx}",
                        err_cls=LowerError,
                    )
            elif op.kind in (12, 13, 14):
                if op.smem is None:
                    raise LowerError(
                        f"Template {tmpl_idx} role {role_idx} op {idx}: missing smem record"
                    )
                if len(op.smem.loop) != loop_depth:
                    raise LowerError(
                        f"Template {tmpl_idx} role {role_idx} op {idx}: "
                        f"smem loop depth {len(op.smem.loop)} != enclosing loop depth {loop_depth}"
                    )
                if op.smem.lanes_is_idx == 1:
                    if op.idx is None:
                        raise LowerError(
                            f"Template {tmpl_idx} role {role_idx} op {idx}: missing smem lanes idx record"
                        )
                    if len(op.idx.loop) != loop_depth:
                        raise LowerError(
                            f"Template {tmpl_idx} role {role_idx} op {idx}: "
                            f"smem lanes idx depth {len(op.idx.loop)} != enclosing loop depth {loop_depth}"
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
            if op.d == 1:
                if op.idx is None:
                    raise LowerError(
                        f"Template {tmpl_idx} role {role_idx} op {idx}: missing loop idx record"
                    )
                if len(op.idx.loop) != loop_depth:
                    raise LowerError(
                        f"Template {tmpl_idx} role {role_idx} op {idx}: "
                        f"loop idx depth {len(op.idx.loop)} != enclosing loop depth {loop_depth}"
                    )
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
                role_first_warp=role_first_warp,
                role_warps=role_warps,
                panel_slots=panel_slots,
                loop_depth=loop_depth + 1,
                used_slots=used_slots,
                visible_slots=visible_slots | local_slots,
                barrier_warps=barrier_warps,
            )
            idx = body_end
        elif op.kind in (7, 8, 9, 10):
            if op.slot is None:
                raise LowerError(
                    f"Template {tmpl_idx} role {role_idx} op {idx}: missing slot record"
                )
            _check_slot_bounds(
                base=op.slot.base,
                warp=op.slot.warp,
                loop=op.slot.loop,
                offset=op.slot.offset,
                mod=op.slot.mod,
                enclosing_depth=loop_depth,
                panel_slots=panel_slots,
                role_first_warp=role_first_warp,
                role_warps=role_warps,
                location=f"template {tmpl_idx} role {role_idx} op {idx}",
                err_cls=LowerError,
            )
            idx += 1
        else:
            raise LowerError(f"Unknown op kind {op.kind}")


def _check_lowered_mem_bounds(
    ops: tuple[LoweredOp, ...],
    start: int,
    end: int,
    *,
    tmpl_idx: int,
    role_idx: int,
    role_first_warp: int,
    role_warps: int,
    max_ctas: int,
    arrays: tuple[LoweredArray, ...],
    buffers: tuple[LoweredBuffer, ...],
    loop_counts: tuple[int, ...],
    static_reachable: bool = True,
) -> None:
    idx = start
    while idx < end:
        op = ops[idx]
        if op.kind in (4, 5, 6):
            assert op.mem is not None
            mm = op.mem
            if static_reachable:
                if mm.lanes_is_idx == 1:
                    assert op.idx is not None
                    l_idx = op.idx
                    l_arr = arrays[l_idx.array]
                    _check_index_bounds(
                        offset=l_idx.offset,
                        cta=l_idx.cta,
                        cta_div=l_idx.cta_div,
                        warp=l_idx.warp,
                        lane=l_idx.lane,
                        loop=l_idx.loop,
                        numel=l_arr.numel,
                        max_ctas=max_ctas,
                        role_first_warp=role_first_warp,
                        role_warps=role_warps,
                        max_lanes=0,
                        loop_counts=loop_counts,
                        array_label=str(l_idx.array),
                        location=f"template {tmpl_idx} role {role_idx} op {idx} lanes",
                        err_cls=LowerError,
                    )
                    max_allowed = 1 if (op.kind == 6 and mm.bytes >= 32) else 32
                    max_lanes = (
                        0 if l_arr.max_val is None else min(max_allowed, max(0, l_arr.max_val))
                    )
                else:
                    max_lanes = mm.lanes_val

                if max_lanes > 0:
                    g_max = 0
                    if mm.has_gather == 1:
                        assert op.gather is not None
                        g = op.gather
                        g_arr = arrays[g.index.array]
                        _check_index_bounds(
                            offset=g.index.offset,
                            cta=g.index.cta,
                            cta_div=g.index.cta_div,
                            warp=g.index.warp,
                            lane=g.index.lane,
                            loop=g.index.loop,
                            numel=g_arr.numel,
                            max_ctas=max_ctas,
                            role_first_warp=role_first_warp,
                            role_warps=role_warps,
                            max_lanes=max_lanes,
                            loop_counts=loop_counts,
                            array_label=str(g.index.array),
                            location=f"template {tmpl_idx} role {role_idx} op {idx} gather",
                            err_cls=LowerError,
                        )
                        g_max = _gather_max_offset(g.div_val, g.mul_q, g.mul_r, g_arr.max_val)

                    buf = buffers[op.b]
                    addr = AddressSpec(
                        offset=mm.offset,
                        cta=mm.cta,
                        warp=mm.warp,
                        lane=mm.lane,
                        loop=mm.loop,
                    )
                    lo, hi = _affine_extrema(
                        addr,
                        base=buf.base,
                        max_ctas=max_ctas,
                        role_first_warp=role_first_warp,
                        role_warps=role_warps,
                        lanes=max_lanes,
                        loop_counts=loop_counts,
                        g_max=g_max,
                    )
                    if lo < buf.base:
                        raise LowerError(
                            f"Template {tmpl_idx} role {role_idx} op {idx}: "
                            f"address lower bound {lo} is below buffer {op.b} base {buf.base}"
                        )
                    if hi + mm.bytes > buf.base + buf.bytes:
                        raise LowerError(
                            f"Template {tmpl_idx} role {role_idx} op {idx}: "
                            f"address upper bound {hi + mm.bytes} exceeds buffer {op.b} end {buf.base + buf.bytes}"
                        )
            idx += 1
        elif op.kind in (12, 13, 14):
            assert op.smem is not None
            sm = op.smem
            if static_reachable:
                if sm.lanes_is_idx == 1:
                    assert op.idx is not None
                    l_idx = op.idx
                    l_arr = arrays[l_idx.array]
                    _check_index_bounds(
                        offset=l_idx.offset,
                        cta=l_idx.cta,
                        cta_div=l_idx.cta_div,
                        warp=l_idx.warp,
                        lane=l_idx.lane,
                        loop=l_idx.loop,
                        numel=l_arr.numel,
                        max_ctas=max_ctas,
                        role_first_warp=role_first_warp,
                        role_warps=role_warps,
                        max_lanes=0,
                        loop_counts=loop_counts,
                        array_label=str(l_idx.array),
                        location=f"template {tmpl_idx} role {role_idx} op {idx} lanes",
                        err_cls=LowerError,
                    )
                    max_lanes = (
                        0 if l_arr.max_val is None else min(32, max(0, l_arr.max_val))
                    )
                else:
                    max_lanes = sm.lanes_val

                if max_lanes > 0:
                    lo = _shared_min_addr(
                        offset=sm.offset,
                        warp=sm.warp,
                        lane=sm.lane,
                        loop=sm.loop,
                        role_first_warp=role_first_warp,
                        role_warps=role_warps,
                        lanes=max_lanes,
                        loop_counts=loop_counts,
                    )
                    if lo < 0:
                        raise LowerError(
                            f"Template {tmpl_idx} role {role_idx} op {idx}: "
                            f"shared memory address lower bound {lo} is negative"
                        )
            idx += 1
        elif op.kind == 3:
            if op.d == 1:
                assert op.idx is not None
                cnt_idx = op.idx
                cnt_arr = arrays[cnt_idx.array]
                if static_reachable:
                    _check_index_bounds(
                        offset=cnt_idx.offset,
                        cta=cnt_idx.cta,
                        cta_div=cnt_idx.cta_div,
                        warp=cnt_idx.warp,
                        lane=cnt_idx.lane,
                        loop=cnt_idx.loop,
                        numel=cnt_arr.numel,
                        max_ctas=max_ctas,
                        role_first_warp=role_first_warp,
                        role_warps=role_warps,
                        max_lanes=0,
                        loop_counts=loop_counts,
                        array_label=str(cnt_idx.array),
                        location=f"template {tmpl_idx} role {role_idx} op {idx} loop count",
                        err_cls=LowerError,
                    )
                max_count = 0 if cnt_arr.max_val is None else max(0, cnt_arr.max_val)
            else:
                max_count = op.a
            child_reachable = static_reachable and (max_count > 0)
            body_start = idx + 1
            body_end = body_start + op.b
            _check_lowered_mem_bounds(
                ops,
                body_start,
                body_end,
                tmpl_idx=tmpl_idx,
                role_idx=role_idx,
                role_first_warp=role_first_warp,
                role_warps=role_warps,
                max_ctas=max_ctas,
                arrays=arrays,
                buffers=buffers,
                loop_counts=loop_counts + (max_count,),
                static_reachable=child_reachable,
            )
            idx = body_end
        else:
            idx += 1


def parse_lowered(text: str, arrays_dir: str | Path | None = None) -> LoweredPlan:
    """Strictly parse and validate andante.sm120.lowered.v3, v4 or v5 ASCII text."""
    norm_arrays_dir = _normalize_arrays_dir(arrays_dir, err_cls=LowerError)
    if not isinstance(text, str):
        raise LowerError(f"Expected lowered plan text as str, got {type(text).__name__}")
    if not text.isascii():
        raise LowerError("Lowered plan must contain only ASCII characters")
    if "\r" in text:
        raise LowerError("Lowered plan must use LF line endings")
    body = text[:-1] if text.endswith("\n") else text
    if not body:
        raise LowerError(f"Missing header; expected one of {sorted(LOWERED_SCHEMAS)}")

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
    if len(hdr_parts) != 1 or hdr_parts[0] not in LOWERED_SCHEMAS:
        hdr_text = " ".join(hdr_parts)
        raise LowerError(
            f"Line {hdr_line_no}: missing or invalid header {hdr_text!r}; "
            f"expected one of {sorted(LOWERED_SCHEMAS)}"
        )
    schema = hdr_parts[0]
    version = _lowered_schema_version(schema)
    has_arrays = version >= 4
    is_v5 = version == 5

    # 2. Profile
    prof_line_no, prof_parts = next_line("profile")
    if len(prof_parts) != 24:
        raise LowerError(
            f"Line {prof_line_no}: 'profile' requires 23 integer fields, got {len(prof_parts) - 1}"
        )
    p_ints = [
        _parse_int_token(tok, f"profile[{i}]", prof_line_no)
        for i, tok in enumerate(prof_parts[1:])
    ]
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
        cta_dispatch_q16,
        issue_per_partition,
        barrier_release_cycles,
        arbitration,
        barrier_cycles_per_warp,
        graph_launch_cycles,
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
        ("cta_dispatch_q16", cta_dispatch_q16),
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
        ("barrier_cycles_per_warp", barrier_cycles_per_warp),
        ("graph_launch_cycles", graph_launch_cycles),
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
        cta_dispatch_q16=cta_dispatch_q16,
        issue_per_partition=issue_per_partition,
        barrier_release_cycles=barrier_release_cycles,
        arbitration=arbitration,
        barrier_cycles_per_warp=barrier_cycles_per_warp,
        graph_launch_cycles=graph_launch_cycles,
    )

    # 3. Memory
    mem_line_no, mem_parts = next_line("memory")
    if len(mem_parts) != 22:
        raise LowerError(
            f"Line {mem_line_no}: 'memory' requires 21 integer fields, got {len(mem_parts) - 1}"
        )
    m_ints = [
        _parse_int_token(tok, f"memory[{i}]", mem_line_no)
        for i, tok in enumerate(mem_parts[1:])
    ]
    (
        l2_mhz,
        l2_partitions,
        l2_sets,
        l2_ways,
        l2_mshrs,
        l2_merge_limit,
        l2_lookup_queue,
        l2_hash,
        dram_channels,
        rop_cycles,
        return_cycles,
        dram_latency_q16,
        dram_service_q16,
        sm_sector_q16,
        sm_line_q16,
        sm_queue_sectors,
        l2_writeback_entries,
        dram_banks,
        dram_row_bytes,
        dram_row_miss_q16,
        dram_row_window,
    ) = m_ints

    if not (100 <= l2_mhz <= 5000):
        raise LowerError(f"Line {mem_line_no}: l2_mhz ({l2_mhz}) must be in [100, 5000]")
    if not _is_power_of_two(l2_partitions):
        raise LowerError(f"Line {mem_line_no}: l2_partitions ({l2_partitions}) must be a power of two")
    if not _is_power_of_two(l2_sets):
        raise LowerError(f"Line {mem_line_no}: l2_sets ({l2_sets}) must be a power of two")
    if not (1 <= l2_ways <= 31):
        raise LowerError(f"Line {mem_line_no}: l2_ways ({l2_ways}) must be in [1, 31]")
    if not (1 <= l2_mshrs <= 1024):
        raise LowerError(f"Line {mem_line_no}: l2_mshrs ({l2_mshrs}) must be in [1, 1024]")
    for field_name, val in (
        ("l2_merge_limit", l2_merge_limit),
        ("l2_lookup_queue", l2_lookup_queue),
        ("dram_channels", dram_channels),
        ("sm_sector_q16", sm_sector_q16),
        ("dram_banks", dram_banks),
    ):
        if val < 1:
            raise LowerError(f"Line {mem_line_no}: {field_name} ({val}) must be >= 1")
    if l2_writeback_entries < 4:
        raise LowerError(
            f"Line {mem_line_no}: l2_writeback_entries ({l2_writeback_entries}) must be >= 4"
        )
    if sm_queue_sectors < 32:
        raise LowerError(f"Line {mem_line_no}: sm_queue_sectors ({sm_queue_sectors}) must be >= 32")
    if dram_row_bytes < 128 or not _is_power_of_two(dram_row_bytes):
        raise LowerError(
            f"Line {mem_line_no}: dram_row_bytes ({dram_row_bytes}) must be a power of two >= 128"
        )
    if not (0 <= dram_row_window <= 1024):
        raise LowerError(
            f"Line {mem_line_no}: dram_row_window ({dram_row_window}) must be in [0, 1024]"
        )
    if l2_hash not in (0, 1):
        raise LowerError(f"Line {mem_line_no}: l2_hash ({l2_hash}) must be 0 or 1")
    if l2_hash == 1 and (l2_partitions != 128 or l2_sets != 256):
        raise LowerError(
            f"Line {mem_line_no}: xor7 l2_hash requires l2_partitions=128 and l2_sets=256"
        )
    for field_name, val in (
        ("rop_cycles", rop_cycles),
        ("return_cycles", return_cycles),
        ("dram_latency_q16", dram_latency_q16),
        ("dram_service_q16", dram_service_q16),
        ("sm_line_q16", sm_line_q16),
        ("dram_row_miss_q16", dram_row_miss_q16),
    ):
        if val < 0:
            raise LowerError(f"Line {mem_line_no}: {field_name} ({val}) must be >= 0")

    lowered_memory = LoweredMemory(
        l2_mhz=l2_mhz,
        l2_partitions=l2_partitions,
        l2_sets=l2_sets,
        l2_ways=l2_ways,
        l2_mshrs=l2_mshrs,
        l2_merge_limit=l2_merge_limit,
        l2_lookup_queue=l2_lookup_queue,
        l2_hash=l2_hash,
        dram_channels=dram_channels,
        rop_cycles=rop_cycles,
        return_cycles=return_cycles,
        dram_latency_q16=dram_latency_q16,
        dram_service_q16=dram_service_q16,
        sm_sector_q16=sm_sector_q16,
        sm_line_q16=sm_line_q16,
        sm_queue_sectors=sm_queue_sectors,
        l2_writeback_entries=l2_writeback_entries,
        dram_banks=dram_banks,
        dram_row_bytes=dram_row_bytes,
        dram_row_miss_q16=dram_row_miss_q16,
        dram_row_window=dram_row_window,
    )

    # 3a. L1D (v5 only)
    if is_v5:
        l1_line_no, l1_parts = next_line("l1")
        if len(l1_parts) != 5:
            raise LowerError(
                f"Line {l1_line_no}: 'l1' requires 4 integer fields, got {len(l1_parts) - 1}"
            )
        l1_smem_total_bytes = _parse_int_token(
            l1_parts[1], "l1.l1_smem_total_bytes", l1_line_no, min_val=0
        )
        l1_sets = _parse_int_token(
            l1_parts[2], "l1.l1_sets", l1_line_no, min_val=1, max_val=MAX_L1_SETS
        )
        if not _is_power_of_two(l1_sets):
            raise LowerError(f"Line {l1_line_no}: l1_sets ({l1_sets}) must be a power of two")
        l1_ways = _parse_int_token(
            l1_parts[3], "l1.l1_ways", l1_line_no, min_val=1, max_val=MAX_L1_WAYS
        )
        l1_hit_cycles = _parse_int_token(
            l1_parts[4], "l1.l1_hit_cycles", l1_line_no, min_val=1
        )
        lowered_l1 = LoweredL1(
            l1_smem_total_bytes=l1_smem_total_bytes,
            l1_sets=l1_sets,
            l1_ways=l1_ways,
            l1_hit_cycles=l1_hit_cycles,
        )
    else:
        lowered_l1 = LoweredL1()

    # 3b. Interval
    iv_line_no, iv_parts = next_line("interval")
    if len(iv_parts) != 2:
        raise LowerError(
            f"Line {iv_line_no}: 'interval' requires 1 integer field, got {len(iv_parts) - 1}"
        )
    graph_launch = _parse_int_token(iv_parts[1], "interval.graph_launch", iv_line_no)
    if graph_launch not in (0, 1):
        raise LowerError(
            f"Line {iv_line_no}: interval graph_launch ({graph_launch}) must be 0 or 1"
        )
    lowered_interval = LoweredInterval(graph_launch=graph_launch)

    # 4. Units
    u_hdr_line, u_hdr_parts = next_line("units")
    if len(u_hdr_parts) != 2:
        raise LowerError(f"Line {u_hdr_line}: 'units' requires 1 field, got {len(u_hdr_parts) - 1}")
    num_units = _parse_int_token(u_hdr_parts[1], "units count", u_hdr_line, min_val=0)

    units_list: list[LoweredUnit] = []
    expected_u_tokens = 6 if is_v5 else 5
    resource_specs: dict[int, tuple[int, int]] = {}
    for u_idx in range(num_units):
        u_line, u_parts = next_line("unit")
        if len(u_parts) != expected_u_tokens:
            raise LowerError(
                f"Line {u_line}: 'unit' requires {expected_u_tokens - 1} fields, "
                f"got {len(u_parts) - 1}"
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
        if is_v5:
            resource_id = _parse_int_token(
                u_parts[5], f"unit[{u_idx}].resource_id", u_line, min_val=0
            )
            if resource_id >= num_units:
                raise LowerError(
                    f"Line {u_line}: unit[{u_idx}] resource_id ({resource_id}) out of range "
                    f"[0, {num_units})"
                )
            if resource_id in resource_specs:
                prev_scope, prev_count = resource_specs[resource_id]
                if (scope, count) != (prev_scope, prev_count):
                    raise LowerError(
                        f"Line {u_line}: unit[{u_idx}] resource_id {resource_id} has "
                        f"(scope={scope}, count={count}) != previous ({prev_scope}, {prev_count})"
                    )
            else:
                resource_specs[resource_id] = (scope, count)
        else:
            resource_id = u_idx
        units_list.append(
            LoweredUnit(
                scope=scope,
                count=count,
                interval=interval,
                latency=latency,
                resource_id=resource_id,
            )
        )
    if is_v5 and num_units > 0:
        max_rid = max(resource_specs)
        if len(resource_specs) != max_rid + 1:
            raise LowerError(
                f"Unit resource_ids must form a contiguous range 0..{len(resource_specs) - 1}"
            )

    # 4b. Arrays (v4/v5 only)
    arrays_list: list[LoweredArray] = []
    if has_arrays:
        a_hdr_line, a_hdr_parts = next_line("arrays")
        if len(a_hdr_parts) != 2:
            raise LowerError(
                f"Line {a_hdr_line}: 'arrays' requires 1 field, got {len(a_hdr_parts) - 1}"
            )
        num_arrays = _parse_int_token(a_hdr_parts[1], "arrays count", a_hdr_line, min_val=0)
        for a_idx in range(num_arrays):
            a_line, a_parts = next_line("array")
            if len(a_parts) != 5:
                raise LowerError(
                    f"Line {a_line}: 'array' requires 4 fields, got {len(a_parts) - 1}"
                )
            a_dtype = _parse_int_token(a_parts[1], f"array[{a_idx}].dtype", a_line)
            if a_dtype not in (DTYPE_INT32, DTYPE_INT64):
                raise LowerError(
                    f"Line {a_line}: array[{a_idx}] dtype ({a_dtype}) must be 0 or 1"
                )
            a_numel = _parse_int_token(
                a_parts[2], f"array[{a_idx}].numel", a_line, min_val=0, max_val=MAX_INT32
            )
            a_sha = a_parts[3]
            if not _is_lower_sha256(a_sha):
                raise LowerError(
                    f"Line {a_line}: array[{a_idx}] sha256 {a_sha!r} must be 64 lowercase hex chars"
                )
            a_relpath, _ = _validate_array_relpath(
                a_parts[4], f"array[{a_idx}].relpath", err_cls=LowerError
            )
            dtype_str = "int32" if a_dtype == DTYPE_INT32 else "int64"
            min_val, max_val = _read_and_verify_array_file(
                relpath=a_relpath,
                dtype=dtype_str,
                numel=a_numel,
                sha256=a_sha,
                arrays_dir=norm_arrays_dir,
                label=f"array[{a_idx}]",
                err_cls=LowerError,
            )
            arrays_list.append(
                LoweredArray(
                    dtype=a_dtype,
                    numel=a_numel,
                    sha256=a_sha,
                    relpath=a_relpath,
                    min_val=min_val,
                    max_val=max_val,
                )
            )
    arrays_tuple = tuple(arrays_list)
    num_arrays = len(arrays_tuple)

    # 5. Buffers
    b_hdr_line, b_hdr_parts = next_line("buffers")
    if len(b_hdr_parts) != 2:
        raise LowerError(f"Line {b_hdr_line}: 'buffers' requires 1 field, got {len(b_hdr_parts) - 1}")
    num_buffers = _parse_int_token(b_hdr_parts[1], "buffers count", b_hdr_line, min_val=0)

    buffers_list: list[LoweredBuffer] = []
    for b_idx in range(num_buffers):
        b_line, b_parts = next_line("buffer")
        if len(b_parts) != 3:
            raise LowerError(
                f"Line {b_line}: 'buffer' requires 2 fields, got {len(b_parts) - 1}"
            )
        b_base = _parse_addr_token(b_parts[1], f"buffer[{b_idx}].base", b_line, min_val=0)
        b_bytes = _parse_addr_token(b_parts[2], f"buffer[{b_idx}].bytes", b_line, min_val=1)
        if b_base % BUFFER_ALIGN != 0:
            raise LowerError(
                f"Line {b_line}: buffer[{b_idx}] base ({b_base}) must be aligned to {BUFFER_ALIGN}"
            )
        if b_base + b_bytes > MAX_ADDR:
            raise LowerError(
                f"Line {b_line}: buffer[{b_idx}] end ({b_base + b_bytes}) exceeds 2^47 ({MAX_ADDR})"
            )
        buffers_list.append(LoweredBuffer(base=b_base, bytes=b_bytes))

    sorted_buffers = sorted(enumerate(buffers_list), key=lambda item: (item[1].base, item[0]))
    for idx in range(len(sorted_buffers) - 1):
        i0, b0 = sorted_buffers[idx]
        i1, b1 = sorted_buffers[idx + 1]
        if b0.base + b0.bytes > b1.base:
            raise LowerError(
                f"Buffers {i0} [{b0.base}, {b0.base + b0.bytes}) and "
                f"{i1} [{b1.base}, {b1.base + b1.bytes}) overlap"
            )
    buffers_tuple = tuple(buffers_list)

    # 6. Templates
    t_hdr_line, t_hdr_parts = next_line("templates")
    if len(t_hdr_parts) != 2:
        raise LowerError(
            f"Line {t_hdr_line}: 'templates' requires 1 field, got {len(t_hdr_parts) - 1}"
        )
    num_templates = _parse_int_token(t_hdr_parts[1], "templates count", t_hdr_line, min_val=1)

    templates_list: list[LoweredTemplate] = []
    for t_idx in range(num_templates):
        t_line, t_parts = next_line("template")
        expected_t_tokens = 8 if has_arrays else 7
        if len(t_parts) != expected_t_tokens:
            raise LowerError(
                f"Line {t_line}: 'template' requires {expected_t_tokens - 1} fields, "
                f"got {len(t_parts) - 1}"
            )
        threads = _parse_int_token(t_parts[1], f"template[{t_idx}].threads", t_line)
        regs_per_thread = _parse_int_token(t_parts[2], f"template[{t_idx}].regs_per_thread", t_line)
        static_smem = _parse_int_token(t_parts[3], f"template[{t_idx}].static_smem", t_line)
        dynamic_smem = _parse_int_token(t_parts[4], f"template[{t_idx}].dynamic_smem", t_line)
        if has_arrays:
            panel_slots = _parse_int_token(
                t_parts[5],
                f"template[{t_idx}].panel_slots",
                t_line,
                min_val=0,
                max_val=MAX_PANEL_SLOTS,
            )
            num_roles = _parse_int_token(t_parts[6], f"template[{t_idx}].roles", t_line)
            num_ops = _parse_int_token(t_parts[7], f"template[{t_idx}].ops", t_line)
        else:
            panel_slots = 0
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
            deps_count = _parse_int_token(op_parts[6], f"op[{op_idx}].deps_count", op_line, min_val=0)
            if len(op_parts) != 7 + deps_count:
                raise LowerError(
                    f"Line {op_line}: op[{op_idx}] declares {deps_count} deps, "
                    f"expected {7 + deps_count} tokens, got {len(op_parts)}"
                )
            deps = tuple(
                _parse_int_token(tok, f"op[{op_idx}].deps[{j}]", op_line, min_val=0)
                for j, tok in enumerate(op_parts[7:])
            )
            if len(set(deps)) != len(deps):
                raise LowerError(f"Line {op_line}: op[{op_idx}] contains duplicate dep slots")

            max_kind = 5 if version == 3 else (10 if version == 4 else 14)
            if kind < 0 or kind > max_kind:
                raise LowerError(
                    f"Line {op_line}: op kind {kind} is not supported under {schema}"
                )

            mem_rec: LoweredMem | None = None
            idx_rec: LoweredIndex | None = None
            gather_rec: LoweredGather | None = None
            slot_rec: LoweredSlot | None = None
            smem_rec: LoweredSmem | None = None

            if kind in (0, 11):  # issue / shuffle
                if not (0 <= a < num_units):
                    raise LowerError(
                        f"Line {op_line}: unit index {a} out of range [0, {num_units})"
                    )
                if b < 1:
                    raise LowerError(f"Line {op_line}: instruction group count {b} must be >= 1")
                if c < -1 or d != 0:
                    raise LowerError(
                        f"Line {op_line}: invalid issue/shuffle fields c={c}, d={d}"
                    )
            elif kind == 1:  # wait
                if a != 0 or b != 0 or c != -1 or d != 0:
                    raise LowerError(
                        f"Line {op_line}: invalid wait fields a={a}, b={b}, c={c}, d={d}"
                    )
                if deps_count < 1:
                    raise LowerError(f"Line {op_line}: wait requires >= 1 dep slots")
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
                    raise LowerError(
                        f"Line {op_line}: invalid barrier fields c={c}, d={d}, deps={deps_count}"
                    )
            elif kind == 3:  # loop
                if b < 0 or c != -1 or deps_count != 0:
                    raise LowerError(
                        f"Line {op_line}: invalid loop fields a={a}, b={b}, c={c}, d={d}, deps={deps_count}"
                    )
                if not has_arrays:
                    if d != 0 or a < 1:
                        raise LowerError(
                            f"Line {op_line}: invalid v3 loop fields a={a}, d={d}"
                        )
                else:
                    if d == 0:
                        if a < 0:
                            raise LowerError(
                                f"Line {op_line}: static loop count ({a}) must be >= 0"
                            )
                    elif d == 1:
                        if a != 0:
                            raise LowerError(
                                f"Line {op_line}: dynamic loop must have a == 0, got {a}"
                            )
                        iln, iparts = next_line("idx")
                        idx_rec = _parse_idx_fields(iparts, 1, num_arrays, f"loop[{op_idx}]", iln)
                        if idx_rec.lane != 0:
                            raise LowerError(
                                f"Line {iln}: dynamic loop IndexSpec must have lane == 0"
                            )
                        if arrays_tuple[idx_rec.array].dtype != DTYPE_INT32:
                            raise LowerError(
                                f"Line {iln}: dynamic loop IndexSpec array must have dtype int32 (0)"
                            )
                    else:
                        raise LowerError(f"Line {op_line}: invalid loop flag d={d}")
            elif kind in (4, 5, 6):  # load / store / cp_async
                if not (0 <= a < num_units):
                    raise LowerError(
                        f"Line {op_line}: mem unit index {a} out of range [0, {num_units})"
                    )
                if not (0 <= b < num_buffers):
                    raise LowerError(
                        f"Line {op_line}: mem buffer index {b} out of range [0, {num_buffers})"
                    )
                if c < -1:
                    raise LowerError(f"Line {op_line}: invalid mem op c={c}")
                if kind == 4 and is_v5:
                    if d not in (0, 1):
                        raise LowerError(
                            f"Line {op_line}: invalid v5 load cache flag d={d}"
                        )
                    if d == 1 and lowered_l1.l1_smem_total_bytes <= 0:
                        raise LowerError(
                            f"Line {op_line}: load with d=1 (cache='ca') requires "
                            f"l1_smem_total_bytes > 0 (got {lowered_l1.l1_smem_total_bytes})"
                        )
                elif d != 0:
                    raise LowerError(
                        f"Line {op_line}: invalid mem op field d={d}"
                    )
                if kind == 6 and panel_slots < 1:
                    raise LowerError(
                        f"Line {op_line}: cp_async op[{op_idx}] requires panel_slots >= 1"
                    )

                mem_line, mem_parts = next_line("mem")
                if not has_arrays:
                    if len(mem_parts) < 8:
                        raise LowerError(
                            f"Line {mem_line}: 'mem' requires at least 7 fields, got {len(mem_parts) - 1}"
                        )
                    acc_bytes = _parse_int_token(mem_parts[1], f"mem[{op_idx}].bytes", mem_line)
                    if acc_bytes not in VALID_ACCESS_BYTES:
                        raise LowerError(
                            f"Line {mem_line}: invalid mem bytes {acc_bytes}; "
                            f"expected one of {sorted(VALID_ACCESS_BYTES)}"
                        )
                    lanes_is_idx = 0
                    lanes_val = _parse_int_token(mem_parts[2], f"mem[{op_idx}].lanes", mem_line)
                    if not (1 <= lanes_val <= 32):
                        raise LowerError(
                            f"Line {mem_line}: mem lanes ({lanes_val}) must be in [1, 32]"
                        )
                    offset = _parse_addr_token(
                        mem_parts[3], f"mem[{op_idx}].offset", mem_line, min_val=-MAX_ADDR
                    )
                    cta_c = _parse_addr_token(
                        mem_parts[4], f"mem[{op_idx}].cta", mem_line, min_val=-MAX_ADDR
                    )
                    warp_c = _parse_addr_token(
                        mem_parts[5], f"mem[{op_idx}].warp", mem_line, min_val=-MAX_ADDR
                    )
                    lane_c = _parse_addr_token(
                        mem_parts[6], f"mem[{op_idx}].lane", mem_line, min_val=-MAX_ADDR
                    )
                    has_gather = 0
                    depth = _parse_int_token(mem_parts[7], f"mem[{op_idx}].depth", mem_line, min_val=0)
                    if len(mem_parts) != 8 + depth:
                        raise LowerError(
                            f"Line {mem_line}: mem declares depth {depth}, "
                            f"expected {8 + depth} tokens, got {len(mem_parts)}"
                        )
                    coef_tokens = mem_parts[8:]
                    align_bytes = acc_bytes
                else:
                    if len(mem_parts) < 10:
                        raise LowerError(
                            f"Line {mem_line}: v4/v5 'mem' requires at least 9 fields, got {len(mem_parts) - 1}"
                        )
                    acc_bytes = _parse_int_token(mem_parts[1], f"mem[{op_idx}].bytes", mem_line)
                    lanes_is_idx = _parse_int_token(
                        mem_parts[2], f"mem[{op_idx}].lanes_is_idx", mem_line, min_val=0, max_val=1
                    )
                    lanes_val = _parse_int_token(mem_parts[3], f"mem[{op_idx}].lanes_val", mem_line)
                    offset = _parse_addr_token(
                        mem_parts[4], f"mem[{op_idx}].offset", mem_line, min_val=-MAX_ADDR
                    )
                    cta_c = _parse_addr_token(
                        mem_parts[5], f"mem[{op_idx}].cta", mem_line, min_val=-MAX_ADDR
                    )
                    warp_c = _parse_addr_token(
                        mem_parts[6], f"mem[{op_idx}].warp", mem_line, min_val=-MAX_ADDR
                    )
                    lane_c = _parse_addr_token(
                        mem_parts[7], f"mem[{op_idx}].lane", mem_line, min_val=-MAX_ADDR
                    )
                    has_gather = _parse_int_token(
                        mem_parts[8], f"mem[{op_idx}].has_gather", mem_line, min_val=0, max_val=1
                    )
                    depth = _parse_int_token(
                        mem_parts[9], f"mem[{op_idx}].depth", mem_line, min_val=0
                    )
                    if acc_bytes in VALID_ACCESS_BYTES:
                        align_bytes = acc_bytes
                        max_lanes_cap = 32
                    elif kind == 6 and acc_bytes in VALID_CP_ASYNC_BULK_BYTES:
                        align_bytes = 32
                        max_lanes_cap = 1
                    else:
                        raise LowerError(
                            f"Line {mem_line}: invalid mem bytes {acc_bytes} for op kind {kind}"
                        )

                    if lanes_is_idx == 1:
                        if lanes_val != 0:
                            raise LowerError(
                                f"Line {mem_line}: mem lanes_val ({lanes_val}) must be 0 when lanes_is_idx == 1"
                            )
                    else:
                        if not (1 <= lanes_val <= max_lanes_cap):
                            raise LowerError(
                                f"Line {mem_line}: mem lanes_val ({lanes_val}) must be in [1, {max_lanes_cap}]"
                            )
                    if len(mem_parts) != 10 + depth:
                        raise LowerError(
                            f"Line {mem_line}: mem declares depth {depth}, "
                            f"expected {10 + depth} tokens, got {len(mem_parts)}"
                        )
                    coef_tokens = mem_parts[10:]

                loop_coefs = tuple(
                    _parse_addr_token(
                        tok, f"mem[{op_idx}].loop[{k}]", mem_line, min_val=-MAX_ADDR
                    )
                    for k, tok in enumerate(coef_tokens)
                )
                for cname, cval in (
                    ("offset", offset),
                    ("cta", cta_c),
                    ("warp", warp_c),
                    ("lane", lane_c),
                ):
                    if cval % align_bytes != 0:
                        raise LowerError(
                            f"Line {mem_line}: mem {cname} ({cval}) is not a multiple of alignment={align_bytes}"
                        )
                for k, cval in enumerate(loop_coefs):
                    if cval % align_bytes != 0:
                        raise LowerError(
                            f"Line {mem_line}: mem loop[{k}] ({cval}) is not a multiple of alignment={align_bytes}"
                        )
                mem_rec = LoweredMem(
                    bytes=acc_bytes,
                    lanes_is_idx=lanes_is_idx,
                    lanes_val=lanes_val,
                    offset=offset,
                    cta=cta_c,
                    warp=warp_c,
                    lane=lane_c,
                    has_gather=has_gather,
                    loop=loop_coefs,
                )

                if has_arrays and lanes_is_idx == 1:
                    iln, iparts = next_line("idx")
                    idx_rec = _parse_idx_fields(iparts, 1, num_arrays, f"mem[{op_idx}].lanes", iln)
                    if idx_rec.lane != 0:
                        raise LowerError(
                            f"Line {iln}: dynamic lanes IndexSpec must have lane == 0"
                        )
                    if arrays_tuple[idx_rec.array].dtype != DTYPE_INT32:
                        raise LowerError(
                            f"Line {iln}: dynamic lanes IndexSpec array must have dtype int32 (0)"
                        )

                if has_arrays and has_gather == 1:
                    gln, gparts = next_line("gather")
                    if len(gparts) < 11:
                        raise LowerError(
                            f"Line {gln}: 'gather' requires at least 10 fields, got {len(gparts) - 1}"
                        )
                    g_div = _parse_addr_token(
                        gparts[1], f"gather[{op_idx}].div", gln, min_val=1
                    )
                    g_mq = _parse_addr_token(
                        gparts[2], f"gather[{op_idx}].mul_q", gln, min_val=0
                    )
                    g_mr = _parse_addr_token(
                        gparts[3], f"gather[{op_idx}].mul_r", gln, min_val=0
                    )
                    if g_mq % align_bytes != 0 or g_mr % align_bytes != 0:
                        raise LowerError(
                            f"Line {gln}: gather mul_q={g_mq}, mul_r={g_mr} must be multiples of alignment={align_bytes}"
                        )
                    g_idx = _parse_idx_fields(
                        gparts, 4, num_arrays, f"gather[{op_idx}].index", gln
                    )
                    gather_rec = LoweredGather(
                        div_val=g_div, mul_q=g_mq, mul_r=g_mr, index=g_idx
                    )

                if has_arrays and kind == 6:
                    sln, sparts = next_line("slot")
                    if len(sparts) != 6:
                        raise LowerError(
                            f"Line {sln}: 'slot' requires 5 fields, got {len(sparts) - 1}"
                        )
                    slot_rec = LoweredSlot(
                        base=_parse_int_token(sparts[1], f"slot[{op_idx}].base", sln),
                        warp=_parse_int_token(sparts[2], f"slot[{op_idx}].warp", sln),
                        loop=_parse_int_token(sparts[3], f"slot[{op_idx}].loop", sln, min_val=-1),
                        offset=_parse_int_token(sparts[4], f"slot[{op_idx}].offset", sln, min_val=0),
                        mod=_parse_int_token(
                            sparts[5], f"slot[{op_idx}].mod", sln, min_val=1, max_val=MAX_SLOT_MOD
                        ),
                    )
            elif kind in (7, 8, 9, 10):  # panel_*
                if panel_slots < 1:
                    raise LowerError(
                        f"Line {op_line}: panel op[{op_idx}] (kind {kind}) requires panel_slots >= 1"
                    )
                if c != -1 or d != 0 or deps_count != 0:
                    raise LowerError(
                        f"Line {op_line}: invalid panel op fields c={c}, d={d}, deps={deps_count}"
                    )
                if kind == 8:
                    if not (1 <= a <= cta_warps) or not (1 <= b <= cta_warps):
                        raise LowerError(
                            f"Line {op_line}: panel_commit producers={a}, readers={b} "
                            f"out of range [1, {cta_warps}]"
                        )
                else:
                    if a != 0 or b != 0:
                        raise LowerError(
                            f"Line {op_line}: panel op kind {kind} expects a=0, b=0, got a={a}, b={b}"
                        )
                sln, sparts = next_line("slot")
                if len(sparts) != 6:
                    raise LowerError(
                        f"Line {sln}: 'slot' requires 5 fields, got {len(sparts) - 1}"
                    )
                slot_rec = LoweredSlot(
                    base=_parse_int_token(sparts[1], f"slot[{op_idx}].base", sln),
                    warp=_parse_int_token(sparts[2], f"slot[{op_idx}].warp", sln),
                    loop=_parse_int_token(sparts[3], f"slot[{op_idx}].loop", sln, min_val=-1),
                    offset=_parse_int_token(sparts[4], f"slot[{op_idx}].offset", sln, min_val=0),
                    mod=_parse_int_token(
                        sparts[5], f"slot[{op_idx}].mod", sln, min_val=1, max_val=MAX_SLOT_MOD
                    ),
                )
            elif kind in (12, 13, 14):  # shared_load / shared_store / atomic
                if not (0 <= a < num_units):
                    raise LowerError(
                        f"Line {op_line}: smem unit index {a} out of range [0, {num_units})"
                    )
                if b < 1:
                    raise LowerError(
                        f"Line {op_line}: smem op group count {b} must be >= 1"
                    )
                if c < -1 or d != 0:
                    raise LowerError(
                        f"Line {op_line}: invalid smem op fields c={c}, d={d}"
                    )
                sm_line, sm_parts = next_line("smem")
                if len(sm_parts) < 8:
                    raise LowerError(
                        f"Line {sm_line}: 'smem' requires at least 7 fields, got {len(sm_parts) - 1}"
                    )
                acc_bytes = _parse_int_token(sm_parts[1], f"smem[{op_idx}].bytes", sm_line)
                allowed_sm_bytes = VALID_ATOMIC_BYTES if kind == 14 else VALID_ACCESS_BYTES
                if acc_bytes not in allowed_sm_bytes:
                    raise LowerError(
                        f"Line {sm_line}: invalid smem bytes {acc_bytes} for op kind {kind}"
                    )
                lanes_is_idx = _parse_int_token(
                    sm_parts[2], f"smem[{op_idx}].lanes_is_idx", sm_line, min_val=0, max_val=1
                )
                lanes_val = _parse_int_token(sm_parts[3], f"smem[{op_idx}].lanes_val", sm_line)
                if lanes_is_idx == 1:
                    if lanes_val != 0:
                        raise LowerError(
                            f"Line {sm_line}: smem lanes_val ({lanes_val}) must be 0 when lanes_is_idx == 1"
                        )
                else:
                    if not (1 <= lanes_val <= 32):
                        raise LowerError(
                            f"Line {sm_line}: smem lanes_val ({lanes_val}) must be in [1, 32]"
                        )
                offset = _parse_addr_token(
                    sm_parts[4], f"smem[{op_idx}].offset", sm_line, min_val=-MAX_ADDR
                )
                warp_c = _parse_addr_token(
                    sm_parts[5], f"smem[{op_idx}].warp", sm_line, min_val=-MAX_ADDR
                )
                lane_c = _parse_addr_token(
                    sm_parts[6], f"smem[{op_idx}].lane", sm_line, min_val=-MAX_ADDR
                )
                depth = _parse_int_token(
                    sm_parts[7], f"smem[{op_idx}].depth", sm_line, min_val=0
                )
                if len(sm_parts) != 8 + depth:
                    raise LowerError(
                        f"Line {sm_line}: smem declares depth {depth}, "
                        f"expected {8 + depth} tokens, got {len(sm_parts)}"
                    )
                loop_coefs = tuple(
                    _parse_addr_token(
                        tok, f"smem[{op_idx}].loop[{k}]", sm_line, min_val=-MAX_ADDR
                    )
                    for k, tok in enumerate(sm_parts[8:])
                )
                for cname, cval in (("offset", offset), ("warp", warp_c), ("lane", lane_c)):
                    if cval % acc_bytes != 0:
                        raise LowerError(
                            f"Line {sm_line}: smem {cname} ({cval}) is not a multiple of bytes={acc_bytes}"
                        )
                for k, cval in enumerate(loop_coefs):
                    if cval % acc_bytes != 0:
                        raise LowerError(
                            f"Line {sm_line}: smem loop[{k}] ({cval}) is not a multiple of bytes={acc_bytes}"
                        )
                smem_rec = LoweredSmem(
                    bytes=acc_bytes,
                    lanes_is_idx=lanes_is_idx,
                    lanes_val=lanes_val,
                    offset=offset,
                    warp=warp_c,
                    lane=lane_c,
                    loop=loop_coefs,
                )
                if lanes_is_idx == 1:
                    iln, iparts = next_line("idx")
                    idx_rec = _parse_idx_fields(iparts, 1, num_arrays, f"smem[{op_idx}].lanes", iln)
                    if idx_rec.lane != 0:
                        raise LowerError(
                            f"Line {iln}: dynamic smem lanes IndexSpec must have lane == 0"
                        )
                    if arrays_tuple[idx_rec.array].dtype != DTYPE_INT32:
                        raise LowerError(
                            f"Line {iln}: dynamic smem lanes IndexSpec array must have dtype int32 (0)"
                        )
            else:
                raise LowerError(f"Line {op_line}: unknown op kind {kind}")

            ops_list.append(
                LoweredOp(
                    kind=kind,
                    a=a,
                    b=b,
                    c=c,
                    d=d,
                    deps=deps,
                    mem=mem_rec,
                    idx=idx_rec,
                    gather=gather_rec,
                    slot=slot_rec,
                    smem=smem_rec,
                )
            )

        ops_tuple = tuple(ops_list)
        barrier_warps: dict[int, int] = {}
        first_warp = 0
        for r_idx, role in enumerate(roles_list):
            _validate_lowered_role_slice(
                ops_tuple,
                role.first_op,
                role.first_op + role.op_count,
                tmpl_idx=t_idx,
                role_idx=r_idx,
                role_first_warp=first_warp,
                role_warps=role.warps,
                panel_slots=panel_slots,
                loop_depth=0,
                used_slots=set(),
                visible_slots=frozenset(),
                barrier_warps=barrier_warps,
            )
            first_warp += role.warps

        templates_list.append(
            LoweredTemplate(
                threads=threads,
                regs_per_thread=regs_per_thread,
                static_smem=static_smem,
                dynamic_smem=dynamic_smem,
                roles=tuple(roles_list),
                ops=ops_tuple,
                panel_slots=panel_slots,
            )
        )

    # 7. Grids
    g_hdr_line, g_hdr_parts = next_line("grids")
    if len(g_hdr_parts) != 2:
        raise LowerError(
            f"Line {g_hdr_line}: 'grids' requires 1 field, got {len(g_hdr_parts) - 1}"
        )
    num_grids = _parse_int_token(g_hdr_parts[1], "grids count", g_hdr_line, min_val=1)

    grids_list: list[LoweredGrid] = []
    max_ctas_by_template: dict[int, int] = {}
    for g_idx in range(num_grids):
        g_line, g_parts = next_line("grid")
        if len(g_parts) < 5:
            raise LowerError(
                f"Line {g_line}: 'grid' requires at least 4 fields, got {len(g_parts) - 1}"
            )
        stream = _parse_int_token(g_parts[1], f"grid[{g_idx}].stream", g_line, min_val=0)
        tmpl_idx = _parse_int_token(g_parts[2], f"grid[{g_idx}].template", g_line, min_val=0)
        ctas = _parse_int_token(g_parts[3], f"grid[{g_idx}].ctas", g_line, min_val=1)
        after_count = _parse_int_token(
            g_parts[4], f"grid[{g_idx}].after_count", g_line, min_val=0
        )
        if tmpl_idx >= num_templates:
            raise LowerError(
                f"Line {g_line}: grid[{g_idx}] template index {tmpl_idx} out of range [0, {num_templates})"
            )
        if len(g_parts) != 5 + after_count:
            raise LowerError(
                f"Line {g_line}: grid[{g_idx}] declares {after_count} after deps, "
                f"expected {5 + after_count} tokens, got {len(g_parts)}"
            )
        after = tuple(
            _parse_int_token(tok, f"grid[{g_idx}].after[{j}]", g_line, min_val=0)
            for j, tok in enumerate(g_parts[5:])
        )
        if len(set(after)) != len(after):
            raise LowerError(f"Line {g_line}: grid[{g_idx}] contains duplicate after indices")
        for dep in after:
            if not (0 <= dep < g_idx):
                raise LowerError(
                    f"Line {g_line}: grid[{g_idx}] after index {dep} out of range [0, {g_idx})"
                )
        if tmpl_idx not in max_ctas_by_template or ctas > max_ctas_by_template[tmpl_idx]:
            max_ctas_by_template[tmpl_idx] = ctas
        grids_list.append(
            LoweredGrid(stream=stream, template=tmpl_idx, ctas=ctas, after=after)
        )

    # 8. End
    end_line, end_parts = next_line("end")
    if len(end_parts) != 1:
        raise LowerError(f"Line {end_line}: 'end' takes no arguments")
    if pos != len(tokens_per_line):
        extra_line, extra_parts = tokens_per_line[pos]
        raise LowerError(f"Line {extra_line}: unexpected trailing record {extra_parts[0]!r} after 'end'")

    # 9. Reachable IndexSpec and affine memory bounds
    for t_idx, tmpl in enumerate(templates_list):
        if t_idx not in max_ctas_by_template:
            raise LowerError(f"Template {t_idx} is not used by any grid")
        max_ctas = max_ctas_by_template[t_idx]
        first_warp = 0
        for r_idx, role in enumerate(tmpl.roles):
            _check_lowered_mem_bounds(
                tmpl.ops,
                role.first_op,
                role.first_op + role.op_count,
                tmpl_idx=t_idx,
                role_idx=r_idx,
                role_first_warp=first_warp,
                role_warps=role.warps,
                max_ctas=max_ctas,
                arrays=arrays_tuple,
                buffers=buffers_tuple,
                loop_counts=(),
                static_reachable=True,
            )
            first_warp += role.warps

    return LoweredPlan(
        schema=schema,
        profile=lowered_profile,
        memory=lowered_memory,
        interval=lowered_interval,
        units=tuple(units_list),
        buffers=buffers_tuple,
        templates=tuple(templates_list),
        grids=tuple(grids_list),
        arrays=arrays_tuple,
        l1=lowered_l1,
    )


def read_lowered(text: str, arrays_dir: str | Path | None = None) -> LoweredPlan:
    """Strictly parse and validate andante.sm120.lowered.v3, v4 or v5 ASCII text."""
    return parse_lowered(text, arrays_dir=arrays_dir)

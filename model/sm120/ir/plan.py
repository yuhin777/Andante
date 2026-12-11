"""Strict execution plan validator and admission/occupancy arithmetic for andante.sm120.plan.v3."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Union

from .profile import BoardProfile, canonical_digest, load_profile

PLAN_SCHEMA = "andante.sm120.plan.v3"
MAX_INT32 = (1 << 31) - 1
MAX_ADDR = 1 << 47
BUFFER_ALIGN = 256
VALID_ACCESS_BYTES = frozenset({1, 2, 4, 8, 16})

_PLAN_KEYS = frozenset({"schema", "labels", "interval", "buffers", "templates", "grids"})
_INTERVAL_KEYS = frozenset({"graph_launch"})
_BUFFER_KEYS = frozenset({"base", "bytes"})
_TEMPLATE_KEYS = frozenset({"threads", "regs_per_thread", "static_smem", "dynamic_smem", "roles"})
_ROLE_KEYS = frozenset({"warps", "program"})
_GRID_KEYS = frozenset({"id", "stream", "after", "template", "ctas"})

_ISSUE_KEYS = frozenset({"op", "unit", "n", "after", "token"})
_WAIT_KEYS = frozenset({"op", "tokens"})
_BARRIER_KEYS = frozenset({"op", "id", "warps"})
_LOOP_KEYS = frozenset({"op", "count", "body"})
_MEM_OP_KEYS = frozenset({"op", "unit", "buffer", "bytes", "lanes", "address", "after", "token"})
_ADDRESS_KEYS = frozenset({"offset", "cta", "warp", "lane", "loop"})

UNSUPPORTED_OPS = frozenset({"cp_async", "atomic", "shuffle", "shared_load", "shared_store"})


class PlanError(ValueError):
    """Raised when an execution plan violates the andante.sm120.plan.v3 contract."""


def _reject_json_constant(token: str) -> Any:
    raise PlanError(f"Unsupported non-finite JSON constant {token!r}")


def _require_dict(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PlanError(f"Expected JSON object for {label}, got {type(value).__name__}")
    return value


def _require_list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise PlanError(f"Expected JSON array for {label}, got {type(value).__name__}")
    return value


def _require_nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise PlanError(f"Expected non-empty string for {label}, got {value!r}")
    return value


def _require_int(
    value: Any, label: str, *, minimum: int, maximum: int = MAX_INT32
) -> int:
    if type(value) is not int or value < minimum or value > maximum:
        raise PlanError(
            f"Expected integer in [{minimum}, {maximum}] for {label}, got {value!r}"
        )
    return value


def _check_exact_keys(mapping: Mapping[str, Any], expected: frozenset[str], label: str) -> None:
    keys = set(mapping)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        parts: list[str] = []
        if missing:
            parts.append(f"missing keys {missing}")
        if extra:
            parts.append(f"unknown keys {extra}")
        raise PlanError(f"Invalid keys in {label}: {', '.join(parts)}")


@dataclass(frozen=True)
class BufferSpec:
    """Global memory buffer placement and size."""

    id: str
    base: int
    bytes: int


@dataclass(frozen=True)
class AddressSpec:
    """Affine per-thread global memory address specification."""

    offset: int
    cta: int
    warp: int
    lane: int
    loop: tuple[int, ...]


@dataclass(frozen=True)
class IssueOp:
    """Issue instruction groups to a hardware unit."""

    unit: str
    n: int
    after: tuple[str, ...]
    token: str | None


@dataclass(frozen=True)
class WaitOp:
    """Block until all listed tokens are visible."""

    tokens: tuple[str, ...]


@dataclass(frozen=True)
class BarrierOp:
    """Arrive at a CTA named barrier and wait for `warps` arrivals."""

    id: int
    warps: int


@dataclass(frozen=True)
class LoopOp:
    """Repeat a body of operations `count` times with iteration-local tokens."""

    count: int
    body: tuple[PlanOp, ...]


@dataclass(frozen=True)
class LoadOp:
    """Warp-wide global load instruction."""

    unit: str
    buffer: str
    bytes: int
    lanes: int
    address: AddressSpec
    after: tuple[str, ...]
    token: str | None


@dataclass(frozen=True)
class StoreOp:
    """Warp-wide global store instruction."""

    unit: str
    buffer: str
    bytes: int
    lanes: int
    address: AddressSpec
    after: tuple[str, ...]
    token: str | None


PlanOp = Union[IssueOp, WaitOp, BarrierOp, LoopOp, LoadOp, StoreOp]


@dataclass(frozen=True)
class RoleSpec:
    """Warp role within a CTA template."""

    warps: int
    program: tuple[PlanOp, ...]


@dataclass(frozen=True)
class TemplateSpec:
    """CTA template specification."""

    id: str
    threads: int
    regs_per_thread: int
    static_smem: int
    dynamic_smem: int
    roles: tuple[RoleSpec, ...]


@dataclass(frozen=True)
class GridSpec:
    """Grid launch entry in host submission order."""

    id: str
    stream: int
    after: tuple[str, ...]
    template: str
    ctas: int


@dataclass(frozen=True)
class IntervalSpec:
    """Measurement interval boundary configuration."""

    graph_launch: bool


@dataclass(frozen=True)
class ExecutionPlan:
    """Validated execution plan matching andante.sm120.plan.v3."""

    labels: dict[str, Any]
    interval: IntervalSpec
    buffers: dict[str, BufferSpec]
    templates: dict[str, TemplateSpec]
    grids: tuple[GridSpec, ...]
    raw: dict[str, Any]
    digest: str


def _parse_token_ref_list(
    raw_list: Any,
    *,
    scopes: list[set[str]],
    allow_empty: bool,
    location: str,
    field_name: str,
) -> tuple[str, ...]:
    items = _require_list(raw_list, f"{location}.{field_name}")
    if not allow_empty and not items:
        raise PlanError(f"{field_name} must be non-empty at {location}")
    seen: set[str] = set()
    parsed: list[str] = []
    for idx, item in enumerate(items):
        tok = _require_nonempty_str(item, f"{location}.{field_name}[{idx}]")
        if tok in seen:
            raise PlanError(f"Duplicate token {tok!r} in {field_name} at {location}")
        if not any(tok in scope for scope in scopes):
            raise PlanError(f"Undefined token {tok!r} in {field_name} at {location}")
        seen.add(tok)
        parsed.append(tok)
    return tuple(parsed)


def _parse_token_def(
    raw_tok: Any,
    *,
    scopes: list[set[str]],
    location: str,
) -> str | None:
    if raw_tok is None:
        return None
    token = _require_nonempty_str(raw_tok, f"{location}.token")
    if token in scopes[-1]:
        raise PlanError(f"Duplicate token {token!r} at {location}")
    if any(token in outer for outer in scopes[:-1]):
        raise PlanError(f"Duplicate token {token!r} shadows outer scope at {location}")
    scopes[-1].add(token)
    return token


def _parse_address(
    raw_addr: Any,
    *,
    access_bytes: int,
    enclosing_depth: int,
    location: str,
) -> AddressSpec:
    addr_obj = _require_dict(raw_addr, f"{location}.address")
    _check_exact_keys(addr_obj, _ADDRESS_KEYS, f"{location}.address")

    parsed_scalars: dict[str, int] = {}
    for field_name in ("offset", "cta", "warp", "lane"):
        val = _require_int(
            addr_obj[field_name],
            f"{location}.address.{field_name}",
            minimum=-MAX_ADDR,
            maximum=MAX_ADDR,
        )
        if val % access_bytes != 0:
            raise PlanError(
                f"Unaligned address.{field_name} ({val}) for bytes={access_bytes} at {location}"
            )
        parsed_scalars[field_name] = val

    raw_loop = _require_list(addr_obj["loop"], f"{location}.address.loop")
    if len(raw_loop) != enclosing_depth:
        raise PlanError(
            f"address.loop length {len(raw_loop)} does not match enclosing loop depth "
            f"{enclosing_depth} at {location}"
        )
    loop_coefs: list[int] = []
    for k, raw_coef in enumerate(raw_loop):
        coef = _require_int(
            raw_coef,
            f"{location}.address.loop[{k}]",
            minimum=-MAX_ADDR,
            maximum=MAX_ADDR,
        )
        if coef % access_bytes != 0:
            raise PlanError(
                f"Unaligned address.loop[{k}] ({coef}) for bytes={access_bytes} at {location}"
            )
        loop_coefs.append(coef)

    return AddressSpec(
        offset=parsed_scalars["offset"],
        cta=parsed_scalars["cta"],
        warp=parsed_scalars["warp"],
        lane=parsed_scalars["lane"],
        loop=tuple(loop_coefs),
    )


def _parse_program(
    raw_ops: Any,
    *,
    tid: str,
    role_idx: int,
    buffers: Mapping[str, BufferSpec],
    scopes: list[set[str]],
    loop_depth: int,
    barrier_warps: dict[int, int],
    prefix: str = "",
) -> tuple[PlanOp, ...]:
    ops_list = _require_list(raw_ops, f"template {tid} role {role_idx} program")
    parsed: list[PlanOp] = []
    for idx, raw_op in enumerate(ops_list):
        op_path = f"{prefix}.body[{idx}]" if prefix else str(idx)
        location = f"template {tid} role {role_idx} op {op_path}"
        op_obj = _require_dict(raw_op, location)
        if "op" not in op_obj:
            raise PlanError(f"Missing 'op' key at {location}")
        op_name = _require_nonempty_str(op_obj["op"], f"{location}.op")

        if op_name in UNSUPPORTED_OPS:
            raise PlanError(f"unsupported operation {op_name} at {location}")

        if op_name == "issue":
            _check_exact_keys(op_obj, _ISSUE_KEYS, location)
            unit = _require_nonempty_str(op_obj["unit"], f"{location}.unit")
            n = _require_int(op_obj["n"], f"{location}.n", minimum=1)
            after = _parse_token_ref_list(
                op_obj["after"],
                scopes=scopes,
                allow_empty=True,
                location=location,
                field_name="after",
            )
            token = _parse_token_def(op_obj["token"], scopes=scopes, location=location)
            parsed.append(IssueOp(unit=unit, n=n, after=after, token=token))
        elif op_name in ("load", "store"):
            _check_exact_keys(op_obj, _MEM_OP_KEYS, location)
            unit = _require_nonempty_str(op_obj["unit"], f"{location}.unit")
            buf_id = _require_nonempty_str(op_obj["buffer"], f"{location}.buffer")
            if buf_id not in buffers:
                raise PlanError(f"Unknown buffer {buf_id!r} at {location}")
            acc_bytes = op_obj["bytes"]
            if type(acc_bytes) is not int or acc_bytes not in VALID_ACCESS_BYTES:
                raise PlanError(
                    f"Invalid access width bytes={acc_bytes!r} at {location}; "
                    f"expected one of {sorted(VALID_ACCESS_BYTES)}"
                )
            lanes = _require_int(op_obj["lanes"], f"{location}.lanes", minimum=1, maximum=32)
            address = _parse_address(
                op_obj["address"],
                access_bytes=acc_bytes,
                enclosing_depth=loop_depth,
                location=location,
            )
            after = _parse_token_ref_list(
                op_obj["after"],
                scopes=scopes,
                allow_empty=True,
                location=location,
                field_name="after",
            )
            token = _parse_token_def(op_obj["token"], scopes=scopes, location=location)
            op_cls = LoadOp if op_name == "load" else StoreOp
            parsed.append(
                op_cls(
                    unit=unit,
                    buffer=buf_id,
                    bytes=acc_bytes,
                    lanes=lanes,
                    address=address,
                    after=after,
                    token=token,
                )
            )
        elif op_name == "wait":
            _check_exact_keys(op_obj, _WAIT_KEYS, location)
            tokens = _parse_token_ref_list(
                op_obj["tokens"],
                scopes=scopes,
                allow_empty=False,
                location=location,
                field_name="tokens",
            )
            parsed.append(WaitOp(tokens=tokens))
        elif op_name == "barrier":
            _check_exact_keys(op_obj, _BARRIER_KEYS, location)
            bid = _require_int(op_obj["id"], f"{location}.id", minimum=0)
            warps = _require_int(op_obj["warps"], f"{location}.warps", minimum=1)
            if bid in barrier_warps and barrier_warps[bid] != warps:
                raise PlanError(
                    f"Inconsistent barrier {bid} warps at {location}: "
                    f"got {warps}, previously declared {barrier_warps[bid]}"
                )
            barrier_warps[bid] = warps
            parsed.append(BarrierOp(id=bid, warps=warps))
        elif op_name == "loop":
            _check_exact_keys(op_obj, _LOOP_KEYS, location)
            count = _require_int(op_obj["count"], f"{location}.count", minimum=1)
            scopes.append(set())
            try:
                body = _parse_program(
                    op_obj["body"],
                    tid=tid,
                    role_idx=role_idx,
                    buffers=buffers,
                    scopes=scopes,
                    loop_depth=loop_depth + 1,
                    barrier_warps=barrier_warps,
                    prefix=op_path,
                )
            finally:
                scopes.pop()
            parsed.append(LoopOp(count=count, body=body))
        else:
            raise PlanError(f"unsupported operation {op_name} at {location}")

    return tuple(parsed)


def _affine_extrema(
    addr: AddressSpec,
    *,
    base: int,
    max_ctas: int,
    role_first_warp: int,
    role_warps: int,
    lanes: int,
    loop_counts: tuple[int, ...],
) -> tuple[int, int]:
    lo = base + addr.offset
    hi = base + addr.offset
    terms = [
        (addr.cta, 0, max_ctas - 1),
        (addr.warp, role_first_warp, role_first_warp + role_warps - 1),
        (addr.lane, 0, lanes - 1),
    ]
    for coef, count in zip(addr.loop, loop_counts):
        terms.append((coef, 0, count - 1))
    for coef, v_min, v_max in terms:
        if coef >= 0:
            lo += coef * v_min
            hi += coef * v_max
        else:
            lo += coef * v_max
            hi += coef * v_min
    return lo, hi


def _check_mem_bounds_in_ops(
    ops: tuple[PlanOp, ...],
    *,
    tid: str,
    role_idx: int,
    role_first_warp: int,
    role_warps: int,
    max_ctas: int,
    buffers: Mapping[str, BufferSpec],
    loop_counts: tuple[int, ...],
    prefix: str = "",
) -> None:
    for idx, op in enumerate(ops):
        op_path = f"{prefix}.body[{idx}]" if prefix else str(idx)
        location = f"template {tid} role {role_idx} op {op_path}"
        if isinstance(op, (LoadOp, StoreOp)):
            buf = buffers[op.buffer]
            lo, hi = _affine_extrema(
                op.address,
                base=buf.base,
                max_ctas=max_ctas,
                role_first_warp=role_first_warp,
                role_warps=role_warps,
                lanes=op.lanes,
                loop_counts=loop_counts,
            )
            if lo < buf.base:
                raise PlanError(
                    f"Address lower bound {lo} is below buffer {op.buffer!r} base {buf.base} "
                    f"at {location}"
                )
            if hi + op.bytes > buf.base + buf.bytes:
                raise PlanError(
                    f"Address upper bound {hi + op.bytes} (max start {hi} + bytes {op.bytes}) "
                    f"exceeds buffer {op.buffer!r} end {buf.base + buf.bytes} at {location}"
                )
        elif isinstance(op, LoopOp):
            _check_mem_bounds_in_ops(
                op.body,
                tid=tid,
                role_idx=role_idx,
                role_first_warp=role_first_warp,
                role_warps=role_warps,
                max_ctas=max_ctas,
                buffers=buffers,
                loop_counts=loop_counts + (op.count,),
                prefix=op_path,
            )


def _ceil_div(num: int, den: int) -> int:
    return (num + den - 1) // den


def _round_up(num: int, unit: int) -> int:
    return _ceil_div(num, unit) * unit


def _template_fields(template: TemplateSpec | Mapping[str, Any]) -> tuple[str, int, int, int, int]:
    if isinstance(template, TemplateSpec):
        return (
            template.id,
            template.threads,
            template.regs_per_thread,
            template.static_smem,
            template.dynamic_smem,
        )
    if isinstance(template, Mapping):
        for key in ("threads", "regs_per_thread", "static_smem", "dynamic_smem"):
            if key not in template:
                raise PlanError(f"Template missing key {key!r}")
        tid = template.get("id", "<template>")
        tid_s = tid if isinstance(tid, str) and tid else "<template>"
        threads = _require_int(template["threads"], f"template {tid_s}.threads", minimum=1)
        regs = _require_int(
            template["regs_per_thread"], f"template {tid_s}.regs_per_thread", minimum=1
        )
        static_smem = _require_int(
            template["static_smem"], f"template {tid_s}.static_smem", minimum=0
        )
        dynamic_smem = _require_int(
            template["dynamic_smem"], f"template {tid_s}.dynamic_smem", minimum=0
        )
        return (tid_s, threads, regs, static_smem, dynamic_smem)
    raise PlanError(f"Expected TemplateSpec or mapping, got {type(template).__name__}")


def check_template_admission(
    template: TemplateSpec | Mapping[str, Any],
    profile: BoardProfile | Mapping[str, Any],
    *,
    template_id: str | None = None,
) -> tuple[int, int, int]:
    """Validate CTA admission feasibility and return (cta_warps, cta_regs, cta_smem)."""
    prof = load_profile(profile)
    tid_default, threads, regs_per_thread, static_smem, dynamic_smem = _template_fields(template)
    tid = template_id if template_id is not None else tid_default

    if threads > prof.max_threads_per_block:
        raise PlanError(
            f"Template {tid!r} is unlaunchable: threads ({threads}) exceeds "
            f"max_threads_per_block ({prof.max_threads_per_block})"
        )
    if regs_per_thread > prof.max_regs_per_thread:
        raise PlanError(
            f"Template {tid!r} is unlaunchable: regs_per_thread ({regs_per_thread}) exceeds "
            f"max_regs_per_thread ({prof.max_regs_per_thread})"
        )
    req_smem = static_smem + dynamic_smem
    if req_smem > prof.smem_per_block_optin:
        raise PlanError(
            f"Template {tid!r} is unlaunchable: static_smem + dynamic_smem ({req_smem}) exceeds "
            f"smem_per_block_optin ({prof.smem_per_block_optin})"
        )

    cta_warps = _ceil_div(threads, prof.warp_size)
    if cta_warps > prof.max_warps_per_sm:
        raise PlanError(
            f"Template {tid!r} is unlaunchable: warps ({cta_warps}) exceeds "
            f"max_warps_per_sm ({prof.max_warps_per_sm})"
        )

    regs_per_warp = _round_up(regs_per_thread * prof.warp_size, prof.reg_alloc_unit)
    regs_per_partition = prof.regs_per_partition
    warps_per_partition_reg = regs_per_partition // regs_per_warp
    max_warps_by_regs = prof.partitions_per_sm * warps_per_partition_reg
    if regs_per_warp > regs_per_partition:
        raise PlanError(
            f"Template {tid!r} is unlaunchable: per-warp registers ({regs_per_warp}) exceeds "
            f"regs_per_partition ({regs_per_partition}, from regs_per_sm {prof.regs_per_sm} / "
            f"partitions_per_sm {prof.partitions_per_sm})"
        )
    if max_warps_by_regs < cta_warps:
        raise PlanError(
            f"Template {tid!r} is unlaunchable: {cta_warps} warps at {regs_per_warp} "
            f"registers/warp exceed partition register budget ({prof.partitions_per_sm} partitions * "
            f"{warps_per_partition_reg} warps/partition = {max_warps_by_regs} warps; "
            f"regs_per_partition={regs_per_partition}, regs_per_sm={prof.regs_per_sm})"
        )
    cta_regs = cta_warps * regs_per_warp

    total_smem = req_smem + prof.smem_reserved_per_block
    cta_smem = _round_up(total_smem, prof.smem_alloc_unit) if total_smem > 0 else 0
    if cta_smem > prof.smem_per_sm:
        raise PlanError(
            f"Template {tid!r} is unlaunchable: CTA shared memory ({cta_smem}, including "
            f"smem_reserved_per_block {prof.smem_reserved_per_block}) exceeds "
            f"smem_per_sm ({prof.smem_per_sm})"
        )

    return cta_warps, cta_regs, cta_smem


def occupancy(
    template: TemplateSpec | Mapping[str, Any],
    profile: BoardProfile | Mapping[str, Any],
) -> tuple[int, str]:
    """Compute (ctas_per_sm, limiting_resource) for one template against a board profile."""
    prof = load_profile(profile)
    cta_warps, cta_regs, cta_smem = check_template_admission(template, prof)
    regs_per_warp = cta_regs // cta_warps
    by_regs = (prof.partitions_per_sm * (prof.regs_per_partition // regs_per_warp)) // cta_warps

    candidates: list[tuple[str, int]] = [
        ("blocks", prof.max_blocks_per_sm),
        ("warps", prof.max_warps_per_sm // cta_warps),
        ("regs", by_regs),
    ]
    if cta_smem > 0:
        candidates.append(("smem", prof.smem_per_sm // cta_smem))

    ctas = min(count for _, count in candidates)
    limit = next(name for name, count in candidates if count == ctas)
    return ctas, limit


def _validate_ops_against_profile(
    ops: tuple[PlanOp, ...],
    *,
    tid: str,
    role_idx: int,
    cta_warps: int,
    prof: BoardProfile,
    prefix: str = "",
) -> None:
    for idx, op in enumerate(ops):
        op_path = f"{prefix}.body[{idx}]" if prefix else str(idx)
        location = f"template {tid} role {role_idx} op {op_path}"
        if isinstance(op, (IssueOp, LoadOp, StoreOp)):
            if op.unit not in prof.units:
                raise PlanError(f"Unknown unit {op.unit!r} at {location}")
        elif isinstance(op, BarrierOp):
            if op.id >= prof.barriers_per_cta:
                raise PlanError(
                    f"Barrier id {op.id} out of range [0, {prof.barriers_per_cta}) at {location}"
                )
            if op.warps > cta_warps:
                raise PlanError(
                    f"Barrier {op.id} warps ({op.warps}) exceeds CTA warps ({cta_warps}) at {location}"
                )
        elif isinstance(op, LoopOp):
            _validate_ops_against_profile(
                op.body,
                tid=tid,
                role_idx=role_idx,
                cta_warps=cta_warps,
                prof=prof,
                prefix=op_path,
            )


def validate_plan_for_profile(
    plan: ExecutionPlan,
    profile: BoardProfile | Mapping[str, Any],
) -> None:
    """Validate profile-dependent constraints of an already parsed ExecutionPlan."""
    prof = load_profile(profile)
    for tid, tmpl in plan.templates.items():
        check_template_admission(tmpl, prof, template_id=tid)
        cta_warps = _ceil_div(tmpl.threads, prof.warp_size)
        role_warp_sum = sum(role.warps for role in tmpl.roles)
        if role_warp_sum != cta_warps:
            raise PlanError(
                f"Template {tid!r} role warps sum to {role_warp_sum}, expected {cta_warps} "
                f"(ceil({tmpl.threads} / {prof.warp_size}))"
            )
        for role_idx, role in enumerate(tmpl.roles):
            _validate_ops_against_profile(
                role.program,
                tid=tid,
                role_idx=role_idx,
                cta_warps=cta_warps,
                prof=prof,
            )


def _validate_interval(raw_interval: Any) -> IntervalSpec:
    iv_obj = _require_dict(raw_interval, "plan.interval")
    _check_exact_keys(iv_obj, _INTERVAL_KEYS, "plan.interval")
    graph_launch = iv_obj["graph_launch"]
    if type(graph_launch) is not bool:
        raise PlanError(
            f"Expected boolean for plan.interval.graph_launch, got {graph_launch!r}"
        )
    return IntervalSpec(graph_launch=graph_launch)


def _validate_buffers(raw_buffers: Any) -> dict[str, BufferSpec]:
    buf_map = _require_dict(raw_buffers, "plan.buffers")
    buffers: dict[str, BufferSpec] = {}
    for bid, raw_buf in buf_map.items():
        bid_s = _require_nonempty_str(bid, "buffer ID")
        buf_obj = _require_dict(raw_buf, f"buffers[{bid_s!r}]")
        _check_exact_keys(buf_obj, _BUFFER_KEYS, f"buffers[{bid_s!r}]")
        base = _require_int(
            buf_obj["base"], f"buffers[{bid_s!r}].base", minimum=0, maximum=MAX_ADDR
        )
        if base % BUFFER_ALIGN != 0:
            raise PlanError(
                f"Buffer {bid_s!r} base ({base}) must be aligned to {BUFFER_ALIGN} bytes"
            )
        nbytes = _require_int(
            buf_obj["bytes"], f"buffers[{bid_s!r}].bytes", minimum=1, maximum=MAX_ADDR
        )
        if base + nbytes > MAX_ADDR:
            raise PlanError(
                f"Buffer {bid_s!r} range end ({base + nbytes}) exceeds 2^47 ({MAX_ADDR})"
            )
        buffers[bid_s] = BufferSpec(id=bid_s, base=base, bytes=nbytes)

    sorted_bufs = sorted(buffers.values(), key=lambda b: (b.base, b.id))
    for idx in range(len(sorted_bufs) - 1):
        prev = sorted_bufs[idx]
        curr = sorted_bufs[idx + 1]
        if prev.base + prev.bytes > curr.base:
            raise PlanError(
                f"Buffers {prev.id!r} [{prev.base}, {prev.base + prev.bytes}) and "
                f"{curr.id!r} [{curr.base}, {curr.base + curr.bytes}) overlap"
            )
    return buffers


def validate_plan(
    data: Mapping[str, Any],
    profile: BoardProfile | Mapping[str, Any] | None = None,
) -> ExecutionPlan:
    """Validate a decoded plan mapping against andante.sm120.plan.v3 (and optionally a profile)."""
    if not isinstance(data, Mapping):
        raise PlanError(f"Expected JSON object for plan, got {type(data).__name__}")
    plan_obj = dict(data)
    if "schema" not in plan_obj:
        raise PlanError(f"Missing 'schema' in plan; expected {PLAN_SCHEMA!r}")
    if plan_obj["schema"] != PLAN_SCHEMA:
        raise PlanError(f"Unsupported plan schema {plan_obj['schema']!r}, expected {PLAN_SCHEMA!r}")
    _check_exact_keys(plan_obj, _PLAN_KEYS, "plan")

    labels = _require_dict(plan_obj["labels"], "plan.labels")
    try:
        plan_digest_hex = canonical_digest(plan_obj)
    except ValueError as exc:
        raise PlanError(f"Plan contains non-finite JSON values: {exc}") from exc

    interval = _validate_interval(plan_obj["interval"])
    buffers = _validate_buffers(plan_obj["buffers"])

    raw_templates = _require_dict(plan_obj["templates"], "plan.templates")
    if not raw_templates:
        raise PlanError("Plan must define at least one template")

    templates: dict[str, TemplateSpec] = {}
    for tid, raw_tmpl in raw_templates.items():
        tid_s = _require_nonempty_str(tid, "template ID")
        tmpl_obj = _require_dict(raw_tmpl, f"templates[{tid_s!r}]")
        _check_exact_keys(tmpl_obj, _TEMPLATE_KEYS, f"templates[{tid_s!r}]")

        threads = _require_int(tmpl_obj["threads"], f"templates[{tid_s!r}].threads", minimum=1)
        regs = _require_int(
            tmpl_obj["regs_per_thread"], f"templates[{tid_s!r}].regs_per_thread", minimum=1
        )
        static_smem = _require_int(
            tmpl_obj["static_smem"], f"templates[{tid_s!r}].static_smem", minimum=0
        )
        dynamic_smem = _require_int(
            tmpl_obj["dynamic_smem"], f"templates[{tid_s!r}].dynamic_smem", minimum=0
        )

        raw_roles = _require_list(tmpl_obj["roles"], f"templates[{tid_s!r}].roles")
        if not raw_roles:
            raise PlanError(f"Template {tid_s!r} must define at least one role")

        barrier_warps: dict[int, int] = {}
        roles: list[RoleSpec] = []
        for role_idx, raw_role in enumerate(raw_roles):
            role_label = f"templates[{tid_s!r}].roles[{role_idx}]"
            role_obj = _require_dict(raw_role, role_label)
            _check_exact_keys(role_obj, _ROLE_KEYS, role_label)
            warps = _require_int(role_obj["warps"], f"{role_label}.warps", minimum=1)
            program = _parse_program(
                role_obj["program"],
                tid=tid_s,
                role_idx=role_idx,
                buffers=buffers,
                scopes=[set()],
                loop_depth=0,
                barrier_warps=barrier_warps,
            )
            roles.append(RoleSpec(warps=warps, program=program))

        templates[tid_s] = TemplateSpec(
            id=tid_s,
            threads=threads,
            regs_per_thread=regs,
            static_smem=static_smem,
            dynamic_smem=dynamic_smem,
            roles=tuple(roles),
        )

    raw_grids = _require_list(plan_obj["grids"], "plan.grids")
    if not raw_grids:
        raise PlanError("Plan must define at least one grid")

    grid_index_by_id: dict[str, int] = {}
    parsed_grid_dicts: list[dict[str, Any]] = []
    for g_idx, raw_grid in enumerate(raw_grids):
        grid_label = f"grids[{g_idx}]"
        grid_obj = _require_dict(raw_grid, grid_label)
        _check_exact_keys(grid_obj, _GRID_KEYS, grid_label)
        gid = _require_nonempty_str(grid_obj["id"], f"{grid_label}.id")
        if gid in grid_index_by_id:
            raise PlanError(f"Duplicate grid ID {gid!r} at {grid_label}")
        grid_index_by_id[gid] = g_idx
        parsed_grid_dicts.append(grid_obj)

    grids: list[GridSpec] = []
    used_templates: set[str] = set()
    max_ctas_by_template: dict[str, int] = {}
    for g_idx, grid_obj in enumerate(parsed_grid_dicts):
        gid = grid_obj["id"]
        grid_label = f"grids[{g_idx}] ({gid!r})"
        stream = _require_int(grid_obj["stream"], f"{grid_label}.stream", minimum=0)
        ctas = _require_int(grid_obj["ctas"], f"{grid_label}.ctas", minimum=1)
        tmpl_id = _require_nonempty_str(grid_obj["template"], f"{grid_label}.template")
        if tmpl_id not in templates:
            raise PlanError(f"Grid {gid!r} references unknown template {tmpl_id!r}")
        used_templates.add(tmpl_id)
        if tmpl_id not in max_ctas_by_template or ctas > max_ctas_by_template[tmpl_id]:
            max_ctas_by_template[tmpl_id] = ctas

        raw_after = _require_list(grid_obj["after"], f"{grid_label}.after")
        seen_after: set[str] = set()
        after_ids: list[str] = []
        for a_idx, raw_dep in enumerate(raw_after):
            dep_id = _require_nonempty_str(raw_dep, f"{grid_label}.after[{a_idx}]")
            if dep_id in seen_after:
                raise PlanError(f"Duplicate grid ID {dep_id!r} in {grid_label}.after")
            if dep_id not in grid_index_by_id:
                raise PlanError(f"Grid {gid!r} 'after' references unknown grid {dep_id!r}")
            dep_idx = grid_index_by_id[dep_id]
            if dep_idx >= g_idx:
                raise PlanError(
                    f"Grid {gid!r} (index {g_idx}) 'after' must reference an earlier grid, "
                    f"got {dep_id!r} (index {dep_idx})"
                )
            seen_after.add(dep_id)
            after_ids.append(dep_id)

        grids.append(
            GridSpec(
                id=gid,
                stream=stream,
                after=tuple(after_ids),
                template=tmpl_id,
                ctas=ctas,
            )
        )

    unused_templates = sorted(set(templates) - used_templates)
    if unused_templates:
        raise PlanError(f"Unused template(s) not referenced by any grid: {unused_templates}")

    for tid, tmpl in templates.items():
        max_ctas = max_ctas_by_template[tid]
        first_warp = 0
        for role_idx, role in enumerate(tmpl.roles):
            _check_mem_bounds_in_ops(
                role.program,
                tid=tid,
                role_idx=role_idx,
                role_first_warp=first_warp,
                role_warps=role.warps,
                max_ctas=max_ctas,
                buffers=buffers,
                loop_counts=(),
            )
            first_warp += role.warps

    plan = ExecutionPlan(
        labels=dict(labels),
        interval=interval,
        buffers=buffers,
        templates=templates,
        grids=tuple(grids),
        raw=plan_obj,
        digest=plan_digest_hex,
    )
    if profile is not None:
        validate_plan_for_profile(plan, profile)
    return plan


def read_plan(
    path: str | Path,
    profile: BoardProfile | Mapping[str, Any] | None = None,
) -> ExecutionPlan:
    """Read and validate an execution plan JSON file from disk."""
    p = Path(path)
    if not p.is_file():
        raise PlanError(f"Plan file does not exist: {p}")
    try:
        text = p.read_text(encoding="utf-8")
        data = json.loads(text, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, OSError) as exc:
        raise PlanError(f"Invalid plan JSON in {p}: {exc}") from exc
    return validate_plan(data, profile=profile)


def load_plan(
    plan_or_path: ExecutionPlan | str | Path | Mapping[str, Any],
    profile: BoardProfile | Mapping[str, Any] | None = None,
) -> ExecutionPlan:
    """Return a validated ExecutionPlan from a path, mapping or ExecutionPlan."""
    if isinstance(plan_or_path, ExecutionPlan):
        if profile is not None:
            validate_plan_for_profile(plan_or_path, profile)
        return plan_or_path
    if isinstance(plan_or_path, (str, Path)):
        return read_plan(plan_or_path, profile=profile)
    if isinstance(plan_or_path, Mapping):
        return validate_plan(plan_or_path, profile=profile)
    raise PlanError(
        f"Expected ExecutionPlan, path or mapping, got {type(plan_or_path).__name__}"
    )


def plan_digest(plan_or_path: ExecutionPlan | str | Path | Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 hex digest for a validated execution plan."""
    return load_plan(plan_or_path).digest

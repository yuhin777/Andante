"""Strict execution plan validator and admission/occupancy arithmetic for andante.sm120.plan.v3, v4 and v5."""

from __future__ import annotations

import array
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
from typing import Any, Mapping, Union

from .profile import PROFILE_SCHEMA_V4, BoardProfile, canonical_digest, load_profile

PLAN_SCHEMA_V3 = "andante.sm120.plan.v3"
PLAN_SCHEMA_V4 = "andante.sm120.plan.v4"
PLAN_SCHEMA_V5 = "andante.sm120.plan.v5"
PLAN_SCHEMA = PLAN_SCHEMA_V3
PLAN_SCHEMAS = frozenset({PLAN_SCHEMA_V3, PLAN_SCHEMA_V4, PLAN_SCHEMA_V5})

MAX_INT32 = (1 << 31) - 1
MAX_ADDR = 1 << 47
BUFFER_ALIGN = 256
MAX_PANEL_SLOTS = 1024
MAX_SLOT_MOD = 1024
VALID_ACCESS_BYTES = frozenset({1, 2, 4, 8, 16})
VALID_ATOMIC_BYTES = frozenset({4, 8})
VALID_CP_ASYNC_BULK_BYTES = frozenset(range(32, 1025, 32))
VALID_ARRAY_DTYPES = frozenset({"int32", "int64"})
VALID_LOAD_CACHES = frozenset({"cg", "ca"})

_PLAN_KEYS_V3 = frozenset({"schema", "labels", "interval", "buffers", "templates", "grids"})
_PLAN_KEYS_V4 = frozenset(
    {"schema", "labels", "interval", "arrays", "buffers", "templates", "grids"}
)
_INTERVAL_KEYS = frozenset({"graph_launch"})
_ARRAY_KEYS = frozenset({"file", "dtype", "shape", "sha256"})
_BUFFER_KEYS = frozenset({"base", "bytes"})
_TEMPLATE_KEYS_V3 = frozenset(
    {"threads", "regs_per_thread", "static_smem", "dynamic_smem", "roles"}
)
_TEMPLATE_KEYS_V4 = frozenset(
    {"threads", "regs_per_thread", "static_smem", "dynamic_smem", "panel_slots", "roles"}
)
_ROLE_KEYS = frozenset({"warps", "program"})
_GRID_KEYS = frozenset({"id", "stream", "after", "template", "ctas"})

_ISSUE_KEYS = frozenset({"op", "unit", "n", "after", "token"})
_SHUFFLE_KEYS = frozenset({"op", "unit", "n", "after", "token"})
_WAIT_KEYS = frozenset({"op", "tokens"})
_BARRIER_KEYS = frozenset({"op", "id", "warps"})
_LOOP_KEYS = frozenset({"op", "count", "body"})
_MEM_OP_KEYS = frozenset(
    {"op", "unit", "buffer", "bytes", "lanes", "address", "after", "token"}
)
_LOAD_KEYS_V5 = _MEM_OP_KEYS | frozenset({"cache"})
_CP_ASYNC_KEYS = frozenset(
    {"op", "unit", "buffer", "bytes", "lanes", "address", "slot", "after", "token"}
)
_SMEM_OP_KEYS = frozenset(
    {"op", "unit", "bytes", "lanes", "n", "address", "after", "token"}
)
_PANEL_SLOT_OP_KEYS = frozenset({"op", "slot"})
_PANEL_COMMIT_KEYS = frozenset({"op", "slot", "producers", "readers"})
_ADDRESS_KEYS_V3 = frozenset({"offset", "cta", "warp", "lane", "loop"})
_ADDRESS_KEYS_V4 = frozenset({"offset", "cta", "warp", "lane", "loop", "gather"})
_SMEM_ADDRESS_KEYS = frozenset({"offset", "warp", "lane", "loop"})
_GATHER_KEYS = frozenset({"div", "mul_q", "mul_r", "index"})
_INDEX_KEYS = frozenset({"array", "offset", "cta", "cta_div", "warp", "lane", "loop"})
_SLOT_KEYS = frozenset({"base", "warp", "loop", "offset", "mod"})

UNSUPPORTED_OPS_V5: frozenset[str] = frozenset()
UNSUPPORTED_OPS_V4 = frozenset({"atomic", "shuffle", "shared_load", "shared_store"})
UNSUPPORTED_OPS_ALWAYS = UNSUPPORTED_OPS_V4
UNSUPPORTED_OPS_V3 = UNSUPPORTED_OPS_V4 | frozenset(
    {"cp_async", "panel_acquire", "panel_commit", "panel_wait", "panel_release"}
)
UNSUPPORTED_OPS = UNSUPPORTED_OPS_V3


@dataclass(frozen=True)
class _ArrayDTypeInfo:
    name: str
    typecode: str
    itemsize: int


def _pick_signed_typecode(candidates: tuple[str, ...], itemsize: int, name: str) -> _ArrayDTypeInfo:
    for code in candidates:
        if array.array(code).itemsize == itemsize:
            return _ArrayDTypeInfo(name=name, typecode=code, itemsize=itemsize)
    raise RuntimeError(
        f"Host Python array module lacks a signed {itemsize}-byte typecode for {name}"
    )


_ARRAY_DTYPES: dict[str, _ArrayDTypeInfo] = {
    "int32": _pick_signed_typecode(("i", "l"), 4, "int32"),
    "int64": _pick_signed_typecode(("q", "l"), 8, "int64"),
}


class PlanError(ValueError):
    """Raised when an execution plan violates the andante.sm120.plan.v3, v4 or v5 contract."""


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


def _is_lower_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _validate_array_relpath(
    relpath: Any,
    label: str,
    *,
    err_cls: type[ValueError] = PlanError,
) -> tuple[str, list[str]]:
    if not isinstance(relpath, str) or not relpath:
        raise err_cls(f"Expected non-empty relative path for {label}, got {relpath!r}")
    if not relpath.isascii():
        raise err_cls(f"Array path {relpath!r} for {label} must be ASCII")
    if relpath.startswith("/"):
        raise err_cls(f"Array path {relpath!r} for {label} must not start with '/'")
    if "\\" in relpath:
        raise err_cls(f"Array path {relpath!r} for {label} must not contain backslash")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in relpath):
        raise err_cls(
            f"Array path {relpath!r} for {label} must not contain whitespace or control characters"
        )
    segments = relpath.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        raise err_cls(
            f"Array path {relpath!r} for {label} contains empty, '.' or '..' segment"
        )
    return relpath, segments


def _normalize_arrays_dir(
    arrays_dir: str | Path | None,
    *,
    err_cls: type[ValueError] = PlanError,
) -> Path | None:
    if arrays_dir is None:
        return None
    if isinstance(arrays_dir, str):
        if arrays_dir == "":
            raise err_cls("arrays_dir must not be empty")
        return Path(arrays_dir)
    if isinstance(arrays_dir, Path):
        return arrays_dir
    raise err_cls(f"Expected path or string for arrays_dir, got {type(arrays_dir).__name__}")


def _read_and_verify_array_file(
    *,
    relpath: str,
    dtype: str,
    numel: int,
    sha256: str,
    arrays_dir: str | Path | None,
    label: str,
    err_cls: type[ValueError] = PlanError,
) -> tuple[int | None, int | None]:
    _, segments = _validate_array_relpath(relpath, label, err_cls=err_cls)
    if dtype not in _ARRAY_DTYPES:
        raise err_cls(f"Invalid dtype {dtype!r} for array {label}")
    if not _is_lower_sha256(sha256):
        raise err_cls(f"Invalid lowercase hex sha256 {sha256!r} for array {label}")
    base_dir = _normalize_arrays_dir(arrays_dir, err_cls=err_cls)
    if base_dir is None:
        raise err_cls(f"arrays_dir is required to resolve array {label} ({relpath!r})")
    if not base_dir.exists() or not base_dir.is_dir():
        raise err_cls(f"arrays_dir is not an existing directory: {base_dir}")

    cur = base_dir
    for idx, seg in enumerate(segments):
        cur = cur / seg
        try:
            st = os.lstat(cur)
        except OSError as exc:
            raise err_cls(f"Cannot access array {label} path segment {cur}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise err_cls(f"Array {label} path must not traverse symlink {cur}")
        if idx < len(segments) - 1:
            if not stat.S_ISDIR(st.st_mode):
                raise err_cls(f"Array {label} intermediate path is not a directory: {cur}")
        else:
            if not stat.S_ISREG(st.st_mode):
                raise err_cls(f"Array {label} target is not a regular file: {cur}")

    dtype_info = _ARRAY_DTYPES[dtype]
    expected_bytes = numel * dtype_info.itemsize
    if st.st_size != expected_bytes:
        raise err_cls(
            f"Array {label} ({relpath!r}) file size {st.st_size} bytes does not match "
            f"expected {expected_bytes} bytes ({numel} * {dtype_info.itemsize})"
        )

    try:
        raw = cur.read_bytes()
    except OSError as exc:
        raise err_cls(f"Failed to read array {label} file {cur}: {exc}") from exc
    if len(raw) != expected_bytes:
        raise err_cls(
            f"Array {label} ({relpath!r}) read {len(raw)} bytes, expected {expected_bytes}"
        )

    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != sha256:
        raise err_cls(
            f"SHA-256 mismatch for array {label} ({relpath!r}): expected {sha256}, got {actual_sha}"
        )

    if numel == 0:
        return None, None

    decoded = array.array(dtype_info.typecode)
    decoded.frombytes(raw)
    if sys.byteorder != "little" and decoded.itemsize > 1:
        decoded.byteswap()
    return min(decoded), max(decoded)


@dataclass(frozen=True)
class ArraySpec:
    """External binary array descriptor and validated value extrema."""

    id: str
    file: str
    dtype: str
    shape: tuple[int, ...]
    numel: int
    sha256: str
    min_val: int | None
    max_val: int | None


@dataclass(frozen=True)
class BufferSpec:
    """Global memory buffer placement and size."""

    id: str
    base: int
    bytes: int


@dataclass(frozen=True)
class IndexSpec:
    """Affine-plus-cta_div index expression into a declared binary array."""

    array: str
    offset: int
    cta: int
    cta_div: int
    warp: int
    lane: int
    loop: tuple[int, ...]


@dataclass(frozen=True)
class GatherSpec:
    """Piecewise-quotient/remainder byte-offset gather transform."""

    div: int
    mul_q: int
    mul_r: int
    index: IndexSpec


@dataclass(frozen=True)
class SlotSpec:
    """CTA-scoped panel buffer slot selector."""

    base: int
    warp: int
    loop: int
    offset: int
    mod: int


@dataclass(frozen=True)
class AddressSpec:
    """Affine per-thread global memory address specification with optional gather."""

    offset: int
    cta: int
    warp: int
    lane: int
    loop: tuple[int, ...]
    gather: GatherSpec | None = None


@dataclass(frozen=True)
class SharedAddressSpec:
    """Affine per-thread shared memory address specification."""

    offset: int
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
    """Repeat a body of operations `count` (static or IndexSpec) times."""

    count: Union[int, IndexSpec]
    body: tuple[PlanOp, ...]


@dataclass(frozen=True)
class LoadOp:
    """Warp-wide global load instruction."""

    unit: str
    buffer: str
    bytes: int
    lanes: Union[int, IndexSpec]
    address: AddressSpec
    after: tuple[str, ...]
    token: str | None
    cache: str = "cg"


@dataclass(frozen=True)
class StoreOp:
    """Warp-wide global store instruction."""

    unit: str
    buffer: str
    bytes: int
    lanes: Union[int, IndexSpec]
    address: AddressSpec
    after: tuple[str, ...]
    token: str | None


@dataclass(frozen=True)
class CpAsyncOp:
    """Asynchronous global-to-panel read instruction bound to a CTA panel slot."""

    unit: str
    buffer: str
    bytes: int
    lanes: Union[int, IndexSpec]
    address: AddressSpec
    slot: SlotSpec
    after: tuple[str, ...]
    token: str | None


@dataclass(frozen=True)
class PanelAcquireOp:
    """Acquire ownership of a CTA panel slot for producer writing."""

    slot: SlotSpec


@dataclass(frozen=True)
class PanelCommitOp:
    """Commit producer writes to a CTA panel slot generation."""

    slot: SlotSpec
    producers: int
    readers: int


@dataclass(frozen=True)
class PanelWaitOp:
    """Wait until a CTA panel slot generation is committed and all copies returned."""

    slot: SlotSpec


@dataclass(frozen=True)
class PanelReleaseOp:
    """Release a consumer warp's claim on a CTA panel slot generation."""

    slot: SlotSpec


@dataclass(frozen=True)
class ShuffleOp:
    """Warp shuffle instruction groups dispatched to a hardware unit (v5)."""

    unit: str
    n: int
    after: tuple[str, ...]
    token: str | None


@dataclass(frozen=True)
class SharedLoadOp:
    """Shared-memory load instruction with 32-bank conflict serialization (v5)."""

    unit: str
    bytes: int
    lanes: Union[int, IndexSpec]
    n: int
    address: SharedAddressSpec
    after: tuple[str, ...]
    token: str | None


@dataclass(frozen=True)
class SharedStoreOp:
    """Shared-memory store instruction with 32-bank conflict serialization (v5)."""

    unit: str
    bytes: int
    lanes: Union[int, IndexSpec]
    n: int
    address: SharedAddressSpec
    after: tuple[str, ...]
    token: str | None


@dataclass(frozen=True)
class AtomicOp:
    """Shared-memory atomic instruction with 32-bank conflict serialization (v5)."""

    unit: str
    bytes: int
    lanes: Union[int, IndexSpec]
    n: int
    address: SharedAddressSpec
    after: tuple[str, ...]
    token: str | None


PlanOp = Union[
    IssueOp,
    WaitOp,
    BarrierOp,
    LoopOp,
    LoadOp,
    StoreOp,
    CpAsyncOp,
    PanelAcquireOp,
    PanelCommitOp,
    PanelWaitOp,
    PanelReleaseOp,
    ShuffleOp,
    SharedLoadOp,
    SharedStoreOp,
    AtomicOp,
]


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
    panel_slots: int = 0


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
    """Validated execution plan matching andante.sm120.plan.v3, v4 or v5."""

    labels: dict[str, Any]
    interval: IntervalSpec
    buffers: dict[str, BufferSpec]
    templates: dict[str, TemplateSpec]
    grids: tuple[GridSpec, ...]
    raw: dict[str, Any]
    digest: str
    schema: str = PLAN_SCHEMA_V3
    arrays: dict[str, ArraySpec] = field(default_factory=dict)
    arrays_dir: Path | None = None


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


def _parse_index_spec(
    raw_idx: Any,
    *,
    arrays: Mapping[str, ArraySpec],
    enclosing_depth: int,
    require_int32_zero_lane: bool,
    location: str,
) -> IndexSpec:
    idx_obj = _require_dict(raw_idx, location)
    _check_exact_keys(idx_obj, _INDEX_KEYS, location)

    arr_id = _require_nonempty_str(idx_obj["array"], f"{location}.array")
    if arr_id not in arrays:
        raise PlanError(f"Unknown array {arr_id!r} at {location}")
    arr_spec = arrays[arr_id]

    offset = _require_int(
        idx_obj["offset"], f"{location}.offset", minimum=-MAX_ADDR, maximum=MAX_ADDR
    )
    cta = _require_int(idx_obj["cta"], f"{location}.cta", minimum=-MAX_ADDR, maximum=MAX_ADDR)
    cta_div = _require_int(
        idx_obj["cta_div"], f"{location}.cta_div", minimum=1, maximum=MAX_INT32
    )
    warp = _require_int(idx_obj["warp"], f"{location}.warp", minimum=-MAX_ADDR, maximum=MAX_ADDR)
    lane = _require_int(idx_obj["lane"], f"{location}.lane", minimum=-MAX_ADDR, maximum=MAX_ADDR)

    raw_loop = _require_list(idx_obj["loop"], f"{location}.loop")
    if len(raw_loop) != enclosing_depth:
        raise PlanError(
            f"IndexSpec.loop length {len(raw_loop)} does not match enclosing loop depth "
            f"{enclosing_depth} at {location}"
        )
    loop_coefs = tuple(
        _require_int(
            raw_coef,
            f"{location}.loop[{k}]",
            minimum=-MAX_ADDR,
            maximum=MAX_ADDR,
        )
        for k, raw_coef in enumerate(raw_loop)
    )

    if require_int32_zero_lane:
        if lane != 0:
            raise PlanError(
                f"IndexSpec must have lane == 0 at {location}, got {lane}"
            )
        if arr_spec.dtype != "int32":
            raise PlanError(
                f"IndexSpec must reference an int32 array at {location}, "
                f"got {arr_id!r} with dtype {arr_spec.dtype!r}"
            )

    return IndexSpec(
        array=arr_id,
        offset=offset,
        cta=cta,
        cta_div=cta_div,
        warp=warp,
        lane=lane,
        loop=loop_coefs,
    )


def _check_slot_bounds(
    *,
    base: int,
    warp: int,
    loop: int,
    offset: int,
    mod: int,
    enclosing_depth: int,
    panel_slots: int,
    role_first_warp: int,
    role_warps: int,
    location: str,
    err_cls: type[ValueError] = PlanError,
) -> None:
    if panel_slots < 1:
        raise err_cls(f"Panel slot operation requires template panel_slots >= 1 at {location}")
    if loop == -1:
        if offset != 0 or mod != 1:
            raise err_cls(
                f"SlotSpec with loop == -1 must have offset == 0 and mod == 1, "
                f"got offset={offset}, mod={mod} at {location}"
            )
    else:
        if not (0 <= loop < enclosing_depth):
            raise err_cls(
                f"SlotSpec loop index {loop} out of range [0, {enclosing_depth}) at {location}"
            )
        if not (0 <= offset <= MAX_INT32):
            raise err_cls(
                f"SlotSpec offset {offset} out of range [0, {MAX_INT32}] at {location}"
            )
        if not (1 <= mod <= MAX_SLOT_MOD):
            raise err_cls(
                f"SlotSpec mod {mod} out of range [1, {MAX_SLOT_MOD}] at {location}"
            )

    w_min = role_first_warp
    w_max = role_first_warp + role_warps - 1
    p0 = warp * w_min
    p1 = warp * w_max
    s_min = base + (p0 if p0 <= p1 else p1)
    s_max = base + (p1 if p1 >= p0 else p0) + (0 if loop == -1 else mod - 1)
    if s_min < 0 or s_max >= panel_slots or s_min > s_max:
        raise err_cls(
            f"SlotSpec slot range [{s_min}, {s_max}] out of panel_slots [0, {panel_slots}) "
            f"at {location}"
        )


def _parse_slot_spec(
    raw_slot: Any,
    *,
    enclosing_depth: int,
    panel_slots: int,
    role_first_warp: int,
    role_warps: int,
    location: str,
) -> SlotSpec:
    slot_loc = f"{location}.slot"
    slot_obj = _require_dict(raw_slot, slot_loc)
    _check_exact_keys(slot_obj, _SLOT_KEYS, slot_loc)

    base = _require_int(
        slot_obj["base"], f"{slot_loc}.base", minimum=-MAX_INT32, maximum=MAX_INT32
    )
    warp = _require_int(
        slot_obj["warp"], f"{slot_loc}.warp", minimum=-MAX_INT32, maximum=MAX_INT32
    )
    loop = _require_int(slot_obj["loop"], f"{slot_loc}.loop", minimum=-1, maximum=MAX_INT32)
    offset = _require_int(
        slot_obj["offset"], f"{slot_loc}.offset", minimum=0, maximum=MAX_INT32
    )
    mod = _require_int(slot_obj["mod"], f"{slot_loc}.mod", minimum=1, maximum=MAX_SLOT_MOD)

    _check_slot_bounds(
        base=base,
        warp=warp,
        loop=loop,
        offset=offset,
        mod=mod,
        enclosing_depth=enclosing_depth,
        panel_slots=panel_slots,
        role_first_warp=role_first_warp,
        role_warps=role_warps,
        location=slot_loc,
        err_cls=PlanError,
    )
    return SlotSpec(base=base, warp=warp, loop=loop, offset=offset, mod=mod)


def _parse_gather(
    raw_gather: Any,
    *,
    align_bytes: int,
    enclosing_depth: int,
    arrays: Mapping[str, ArraySpec],
    location: str,
) -> GatherSpec | None:
    if raw_gather is None:
        return None
    g_loc = f"{location}.address.gather"
    g_obj = _require_dict(raw_gather, g_loc)
    _check_exact_keys(g_obj, _GATHER_KEYS, g_loc)

    div_val = _require_int(g_obj["div"], f"{g_loc}.div", minimum=1, maximum=MAX_ADDR)
    mul_q = _require_int(g_obj["mul_q"], f"{g_loc}.mul_q", minimum=0, maximum=MAX_ADDR)
    mul_r = _require_int(g_obj["mul_r"], f"{g_loc}.mul_r", minimum=0, maximum=MAX_ADDR)
    if mul_q % align_bytes != 0:
        raise PlanError(
            f"Unaligned address.gather.mul_q ({mul_q}) for alignment={align_bytes} at {location}"
        )
    if mul_r % align_bytes != 0:
        raise PlanError(
            f"Unaligned address.gather.mul_r ({mul_r}) for alignment={align_bytes} at {location}"
        )
    index = _parse_index_spec(
        g_obj["index"],
        arrays=arrays,
        enclosing_depth=enclosing_depth,
        require_int32_zero_lane=False,
        location=f"{g_loc}.index",
    )
    return GatherSpec(div=div_val, mul_q=mul_q, mul_r=mul_r, index=index)


def _parse_affine_address_fields(
    raw_addr: Any,
    *,
    scalar_fields: tuple[str, ...],
    expected_keys: frozenset[str],
    align_bytes: int,
    enclosing_depth: int,
    location: str,
) -> tuple[dict[str, Any], dict[str, int], tuple[int, ...]]:
    addr_obj = _require_dict(raw_addr, f"{location}.address")
    _check_exact_keys(addr_obj, expected_keys, f"{location}.address")

    parsed_scalars: dict[str, int] = {}
    for field_name in scalar_fields:
        val = _require_int(
            addr_obj[field_name],
            f"{location}.address.{field_name}",
            minimum=-MAX_ADDR,
            maximum=MAX_ADDR,
        )
        if val % align_bytes != 0:
            raise PlanError(
                f"Unaligned address.{field_name} ({val}) for alignment={align_bytes} at {location}"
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
        if coef % align_bytes != 0:
            raise PlanError(
                f"Unaligned address.loop[{k}] ({coef}) for alignment={align_bytes} at {location}"
            )
        loop_coefs.append(coef)

    return addr_obj, parsed_scalars, tuple(loop_coefs)


def _parse_address(
    raw_addr: Any,
    *,
    align_bytes: int,
    enclosing_depth: int,
    is_v4: bool,
    arrays: Mapping[str, ArraySpec],
    location: str,
) -> AddressSpec:
    expected_keys = _ADDRESS_KEYS_V4 if is_v4 else _ADDRESS_KEYS_V3
    addr_obj, parsed_scalars, loop_coefs = _parse_affine_address_fields(
        raw_addr,
        scalar_fields=("offset", "cta", "warp", "lane"),
        expected_keys=expected_keys,
        align_bytes=align_bytes,
        enclosing_depth=enclosing_depth,
        location=location,
    )

    gather: GatherSpec | None = None
    if is_v4:
        gather = _parse_gather(
            addr_obj["gather"],
            align_bytes=align_bytes,
            enclosing_depth=enclosing_depth,
            arrays=arrays,
            location=location,
        )

    return AddressSpec(
        offset=parsed_scalars["offset"],
        cta=parsed_scalars["cta"],
        warp=parsed_scalars["warp"],
        lane=parsed_scalars["lane"],
        loop=loop_coefs,
        gather=gather,
    )


def _parse_shared_address(
    raw_addr: Any,
    *,
    align_bytes: int,
    enclosing_depth: int,
    location: str,
) -> SharedAddressSpec:
    _, parsed_scalars, loop_coefs = _parse_affine_address_fields(
        raw_addr,
        scalar_fields=("offset", "warp", "lane"),
        expected_keys=_SMEM_ADDRESS_KEYS,
        align_bytes=align_bytes,
        enclosing_depth=enclosing_depth,
        location=location,
    )
    return SharedAddressSpec(
        offset=parsed_scalars["offset"],
        warp=parsed_scalars["warp"],
        lane=parsed_scalars["lane"],
        loop=loop_coefs,
    )


def _parse_lanes(
    raw_lanes: Any,
    *,
    is_v4: bool,
    max_static_lanes: int,
    arrays: Mapping[str, ArraySpec],
    enclosing_depth: int,
    location: str,
) -> Union[int, IndexSpec]:
    if type(raw_lanes) is int:
        return _require_int(
            raw_lanes, f"{location}.lanes", minimum=1, maximum=max_static_lanes
        )
    if is_v4 and isinstance(raw_lanes, dict):
        return _parse_index_spec(
            raw_lanes,
            arrays=arrays,
            enclosing_depth=enclosing_depth,
            require_int32_zero_lane=True,
            location=f"{location}.lanes",
        )
    if is_v4:
        raise PlanError(
            f"Expected integer in [1, {max_static_lanes}] or IndexSpec object for "
            f"{location}.lanes, got {raw_lanes!r}"
        )
    raise PlanError(
        f"Expected integer in [1, {max_static_lanes}] for {location}.lanes, got {raw_lanes!r}"
    )


def _parse_program(
    raw_ops: Any,
    *,
    tid: str,
    role_idx: int,
    role_first_warp: int,
    role_warps: int,
    panel_slots: int,
    plan_version: int,
    arrays: Mapping[str, ArraySpec],
    buffers: Mapping[str, BufferSpec],
    scopes: list[set[str]],
    loop_depth: int,
    barrier_warps: dict[int, int],
    prefix: str = "",
) -> tuple[PlanOp, ...]:
    ops_list = _require_list(raw_ops, f"template {tid} role {role_idx} program")
    is_v4_or_v5 = plan_version >= 4
    is_v5 = plan_version == 5
    if plan_version == 3:
        unsupported = UNSUPPORTED_OPS_V3
    elif plan_version == 4:
        unsupported = UNSUPPORTED_OPS_V4
    else:
        unsupported = UNSUPPORTED_OPS_V5
    parsed: list[PlanOp] = []
    for idx, raw_op in enumerate(ops_list):
        op_path = f"{prefix}.body[{idx}]" if prefix else str(idx)
        location = f"template {tid} role {role_idx} op {op_path}"
        op_obj = _require_dict(raw_op, location)
        if "op" not in op_obj:
            raise PlanError(f"Missing 'op' key at {location}")
        op_name = _require_nonempty_str(op_obj["op"], f"{location}.op")

        if op_name in unsupported:
            raise PlanError(f"unsupported operation {op_name} at {location}")

        if op_name in ("issue", "shuffle"):
            expected_keys = _SHUFFLE_KEYS if op_name == "shuffle" else _ISSUE_KEYS
            _check_exact_keys(op_obj, expected_keys, location)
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
            op_cls = ShuffleOp if op_name == "shuffle" else IssueOp
            parsed.append(op_cls(unit=unit, n=n, after=after, token=token))
        elif op_name in ("load", "store", "cp_async"):
            if op_name == "cp_async":
                expected_keys = _CP_ASYNC_KEYS
            elif op_name == "load" and is_v5:
                expected_keys = _LOAD_KEYS_V5
            else:
                expected_keys = _MEM_OP_KEYS
            _check_exact_keys(op_obj, expected_keys, location)
            if op_name == "cp_async" and panel_slots < 1:
                raise PlanError(
                    f"cp_async requires template {tid!r} panel_slots >= 1 at {location}"
                )
            unit = _require_nonempty_str(op_obj["unit"], f"{location}.unit")
            buf_id = _require_nonempty_str(op_obj["buffer"], f"{location}.buffer")
            if buf_id not in buffers:
                raise PlanError(f"Unknown buffer {buf_id!r} at {location}")
            acc_bytes = op_obj["bytes"]
            if type(acc_bytes) is not int:
                raise PlanError(
                    f"Invalid access width bytes={acc_bytes!r} at {location}; expected integer"
                )
            if acc_bytes in VALID_ACCESS_BYTES:
                align_bytes = acc_bytes
                max_static_lanes = 32
            elif op_name == "cp_async" and acc_bytes in VALID_CP_ASYNC_BULK_BYTES:
                align_bytes = 32
                max_static_lanes = 1
            else:
                if op_name == "cp_async":
                    raise PlanError(
                        f"Invalid cp_async width bytes={acc_bytes!r} at {location}; "
                        f"expected one of {sorted(VALID_ACCESS_BYTES)} or multiple of 32 in [32, 1024]"
                    )
                raise PlanError(
                    f"Invalid access width bytes={acc_bytes!r} at {location}; "
                    f"expected one of {sorted(VALID_ACCESS_BYTES)}"
                )

            cache = "cg"
            if op_name == "load" and is_v5:
                raw_cache = op_obj["cache"]
                if type(raw_cache) is not str or raw_cache not in VALID_LOAD_CACHES:
                    raise PlanError(
                        f"Invalid load cache {raw_cache!r} at {location}; "
                        f"expected one of {sorted(VALID_LOAD_CACHES)}"
                    )
                cache = raw_cache

            lanes = _parse_lanes(
                op_obj["lanes"],
                is_v4=is_v4_or_v5,
                max_static_lanes=max_static_lanes,
                arrays=arrays,
                enclosing_depth=loop_depth,
                location=location,
            )
            address = _parse_address(
                op_obj["address"],
                align_bytes=align_bytes,
                enclosing_depth=loop_depth,
                is_v4=is_v4_or_v5,
                arrays=arrays,
                location=location,
            )
            slot: SlotSpec | None = None
            if op_name == "cp_async":
                slot = _parse_slot_spec(
                    op_obj["slot"],
                    enclosing_depth=loop_depth,
                    panel_slots=panel_slots,
                    role_first_warp=role_first_warp,
                    role_warps=role_warps,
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
            if op_name == "load":
                parsed.append(
                    LoadOp(
                        unit=unit,
                        buffer=buf_id,
                        bytes=acc_bytes,
                        lanes=lanes,
                        address=address,
                        after=after,
                        token=token,
                        cache=cache,
                    )
                )
            elif op_name == "store":
                parsed.append(
                    StoreOp(
                        unit=unit,
                        buffer=buf_id,
                        bytes=acc_bytes,
                        lanes=lanes,
                        address=address,
                        after=after,
                        token=token,
                    )
                )
            else:
                assert slot is not None
                parsed.append(
                    CpAsyncOp(
                        unit=unit,
                        buffer=buf_id,
                        bytes=acc_bytes,
                        lanes=lanes,
                        address=address,
                        slot=slot,
                        after=after,
                        token=token,
                    )
                )
        elif op_name in ("shared_load", "shared_store", "atomic"):
            _check_exact_keys(op_obj, _SMEM_OP_KEYS, location)
            unit = _require_nonempty_str(op_obj["unit"], f"{location}.unit")
            acc_bytes = op_obj["bytes"]
            allowed_bytes = VALID_ATOMIC_BYTES if op_name == "atomic" else VALID_ACCESS_BYTES
            if type(acc_bytes) is not int or acc_bytes not in allowed_bytes:
                raise PlanError(
                    f"Invalid {op_name} width bytes={acc_bytes!r} at {location}; "
                    f"expected one of {sorted(allowed_bytes)}"
                )
            lanes = _parse_lanes(
                op_obj["lanes"],
                is_v4=True,
                max_static_lanes=32,
                arrays=arrays,
                enclosing_depth=loop_depth,
                location=location,
            )
            n = _require_int(op_obj["n"], f"{location}.n", minimum=1)
            address_smem = _parse_shared_address(
                op_obj["address"],
                align_bytes=acc_bytes,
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
            if op_name == "shared_load":
                parsed.append(
                    SharedLoadOp(
                        unit=unit,
                        bytes=acc_bytes,
                        lanes=lanes,
                        n=n,
                        address=address_smem,
                        after=after,
                        token=token,
                    )
                )
            elif op_name == "shared_store":
                parsed.append(
                    SharedStoreOp(
                        unit=unit,
                        bytes=acc_bytes,
                        lanes=lanes,
                        n=n,
                        address=address_smem,
                        after=after,
                        token=token,
                    )
                )
            else:
                parsed.append(
                    AtomicOp(
                        unit=unit,
                        bytes=acc_bytes,
                        lanes=lanes,
                        n=n,
                        address=address_smem,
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
            raw_count = op_obj["count"]
            count: Union[int, IndexSpec]
            if is_v4_or_v5:
                if type(raw_count) is int:
                    count = _require_int(raw_count, f"{location}.count", minimum=0)
                elif isinstance(raw_count, dict):
                    count = _parse_index_spec(
                        raw_count,
                        arrays=arrays,
                        enclosing_depth=loop_depth,
                        require_int32_zero_lane=True,
                        location=f"{location}.count",
                    )
                else:
                    raise PlanError(
                        f"Expected integer >= 0 or IndexSpec object for {location}.count, "
                        f"got {raw_count!r}"
                    )
            else:
                count = _require_int(raw_count, f"{location}.count", minimum=1)

            scopes.append(set())
            try:
                body = _parse_program(
                    op_obj["body"],
                    tid=tid,
                    role_idx=role_idx,
                    role_first_warp=role_first_warp,
                    role_warps=role_warps,
                    panel_slots=panel_slots,
                    plan_version=plan_version,
                    arrays=arrays,
                    buffers=buffers,
                    scopes=scopes,
                    loop_depth=loop_depth + 1,
                    barrier_warps=barrier_warps,
                    prefix=op_path,
                )
            finally:
                scopes.pop()
            parsed.append(LoopOp(count=count, body=body))
        elif op_name in ("panel_acquire", "panel_commit", "panel_wait", "panel_release"):
            expected_keys = (
                _PANEL_COMMIT_KEYS if op_name == "panel_commit" else _PANEL_SLOT_OP_KEYS
            )
            _check_exact_keys(op_obj, expected_keys, location)
            if panel_slots < 1:
                raise PlanError(
                    f"{op_name} requires template {tid!r} panel_slots >= 1 at {location}"
                )
            slot = _parse_slot_spec(
                op_obj["slot"],
                enclosing_depth=loop_depth,
                panel_slots=panel_slots,
                role_first_warp=role_first_warp,
                role_warps=role_warps,
                location=location,
            )
            if op_name == "panel_acquire":
                parsed.append(PanelAcquireOp(slot=slot))
            elif op_name == "panel_commit":
                producers = _require_int(
                    op_obj["producers"], f"{location}.producers", minimum=1
                )
                readers = _require_int(
                    op_obj["readers"], f"{location}.readers", minimum=1
                )
                parsed.append(
                    PanelCommitOp(slot=slot, producers=producers, readers=readers)
                )
            elif op_name == "panel_wait":
                parsed.append(PanelWaitOp(slot=slot))
            else:
                parsed.append(PanelReleaseOp(slot=slot))
        else:
            raise PlanError(f"unsupported operation {op_name} at {location}")

    return tuple(parsed)


def _index_extrema(
    *,
    offset: int,
    cta: int,
    cta_div: int,
    warp: int,
    lane: int,
    loop: tuple[int, ...],
    max_ctas: int,
    role_first_warp: int,
    role_warps: int,
    max_lanes: int,
    loop_counts: tuple[int, ...],
) -> tuple[int, int]:
    lo = offset
    hi = offset
    terms = (
        (cta, 0, (max_ctas - 1) // cta_div),
        (warp, role_first_warp, role_first_warp + role_warps - 1),
        (lane, 0, 0 if lane == 0 else max_lanes - 1),
    )
    for coef, v_min, v_max in terms:
        if coef >= 0:
            lo += coef * v_min
            hi += coef * v_max
        else:
            lo += coef * v_max
            hi += coef * v_min
    for coef, count in zip(loop, loop_counts):
        v_max = count - 1
        if coef >= 0:
            hi += coef * v_max
        else:
            lo += coef * v_max
    return lo, hi


def _check_index_bounds(
    *,
    offset: int,
    cta: int,
    cta_div: int,
    warp: int,
    lane: int,
    loop: tuple[int, ...],
    numel: int,
    max_ctas: int,
    role_first_warp: int,
    role_warps: int,
    max_lanes: int,
    loop_counts: tuple[int, ...],
    array_label: str,
    location: str,
    err_cls: type[ValueError] = PlanError,
) -> None:
    lo, hi = _index_extrema(
        offset=offset,
        cta=cta,
        cta_div=cta_div,
        warp=warp,
        lane=lane,
        loop=loop,
        max_ctas=max_ctas,
        role_first_warp=role_first_warp,
        role_warps=role_warps,
        max_lanes=max_lanes,
        loop_counts=loop_counts,
    )
    if lo < 0 or hi >= numel:
        raise err_cls(
            f"IndexSpec range [{lo}, {hi}] out of array {array_label} bounds [0, {numel}) at {location}"
        )


def _gather_max_offset(div_val: int, mul_q: int, mul_r: int, max_val: int | None) -> int:
    if max_val is None or max_val < 0:
        return 0
    q_hi = max_val // div_val
    rem_hi = max_val % div_val
    ans = q_hi * mul_q + rem_hi * mul_r
    if max_val >= div_val:
        prev = (q_hi - 1) * mul_q + (div_val - 1) * mul_r
        if prev > ans:
            ans = prev
    return ans


def _shared_min_addr(
    *,
    offset: int,
    warp: int,
    lane: int,
    loop: tuple[int, ...],
    role_first_warp: int,
    role_warps: int,
    lanes: int,
    loop_counts: tuple[int, ...],
) -> int:
    lo = offset
    terms = [
        (warp, role_first_warp, role_first_warp + role_warps - 1),
        (lane, 0, lanes - 1),
    ]
    for coef, count in zip(loop, loop_counts):
        terms.append((coef, 0, count - 1))
    for coef, v_min, v_max in terms:
        lo += coef * v_min if coef >= 0 else coef * v_max
    return lo


def _affine_extrema(
    addr: AddressSpec,
    *,
    base: int,
    max_ctas: int,
    role_first_warp: int,
    role_warps: int,
    lanes: int,
    loop_counts: tuple[int, ...],
    g_max: int = 0,
) -> tuple[int, int]:
    lo = base + addr.offset
    hi = base + addr.offset + g_max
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
    arrays: Mapping[str, ArraySpec],
    buffers: Mapping[str, BufferSpec],
    loop_counts: tuple[int, ...],
    static_reachable: bool = True,
    prefix: str = "",
) -> None:
    for idx, op in enumerate(ops):
        op_path = f"{prefix}.body[{idx}]" if prefix else str(idx)
        location = f"template {tid} role {role_idx} op {op_path}"
        if isinstance(op, (LoadOp, StoreOp, CpAsyncOp)):
            if not static_reachable:
                continue
            if isinstance(op.lanes, IndexSpec):
                lanes_arr = arrays[op.lanes.array]
                _check_index_bounds(
                    offset=op.lanes.offset,
                    cta=op.lanes.cta,
                    cta_div=op.lanes.cta_div,
                    warp=op.lanes.warp,
                    lane=op.lanes.lane,
                    loop=op.lanes.loop,
                    numel=lanes_arr.numel,
                    max_ctas=max_ctas,
                    role_first_warp=role_first_warp,
                    role_warps=role_warps,
                    max_lanes=0,
                    loop_counts=loop_counts,
                    array_label=repr(op.lanes.array),
                    location=f"{location}.lanes",
                    err_cls=PlanError,
                )
                max_allowed = 1 if (isinstance(op, CpAsyncOp) and op.bytes >= 32) else 32
                max_lanes = (
                    0
                    if lanes_arr.max_val is None
                    else min(max_allowed, max(0, lanes_arr.max_val))
                )
            else:
                max_lanes = op.lanes

            if max_lanes == 0:
                continue

            g_max = 0
            gather = op.address.gather
            if gather is not None:
                g_arr = arrays[gather.index.array]
                _check_index_bounds(
                    offset=gather.index.offset,
                    cta=gather.index.cta,
                    cta_div=gather.index.cta_div,
                    warp=gather.index.warp,
                    lane=gather.index.lane,
                    loop=gather.index.loop,
                    numel=g_arr.numel,
                    max_ctas=max_ctas,
                    role_first_warp=role_first_warp,
                    role_warps=role_warps,
                    max_lanes=max_lanes,
                    loop_counts=loop_counts,
                    array_label=repr(gather.index.array),
                    location=f"{location}.address.gather.index",
                    err_cls=PlanError,
                )
                g_max = _gather_max_offset(gather.div, gather.mul_q, gather.mul_r, g_arr.max_val)

            buf = buffers[op.buffer]
            lo, hi = _affine_extrema(
                op.address,
                base=buf.base,
                max_ctas=max_ctas,
                role_first_warp=role_first_warp,
                role_warps=role_warps,
                lanes=max_lanes,
                loop_counts=loop_counts,
                g_max=g_max,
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
        elif isinstance(op, (SharedLoadOp, SharedStoreOp, AtomicOp)):
            if not static_reachable:
                continue
            if isinstance(op.lanes, IndexSpec):
                lanes_arr = arrays[op.lanes.array]
                _check_index_bounds(
                    offset=op.lanes.offset,
                    cta=op.lanes.cta,
                    cta_div=op.lanes.cta_div,
                    warp=op.lanes.warp,
                    lane=op.lanes.lane,
                    loop=op.lanes.loop,
                    numel=lanes_arr.numel,
                    max_ctas=max_ctas,
                    role_first_warp=role_first_warp,
                    role_warps=role_warps,
                    max_lanes=0,
                    loop_counts=loop_counts,
                    array_label=repr(op.lanes.array),
                    location=f"{location}.lanes",
                    err_cls=PlanError,
                )
                max_lanes = (
                    0
                    if lanes_arr.max_val is None
                    else min(32, max(0, lanes_arr.max_val))
                )
            else:
                max_lanes = op.lanes

            if max_lanes == 0:
                continue

            lo = _shared_min_addr(
                offset=op.address.offset,
                warp=op.address.warp,
                lane=op.address.lane,
                loop=op.address.loop,
                role_first_warp=role_first_warp,
                role_warps=role_warps,
                lanes=max_lanes,
                loop_counts=loop_counts,
            )
            if lo < 0:
                raise PlanError(
                    f"Shared memory address lower bound {lo} is negative at {location}"
                )
        elif isinstance(op, LoopOp):
            if isinstance(op.count, IndexSpec):
                cnt_arr = arrays[op.count.array]
                if static_reachable:
                    _check_index_bounds(
                        offset=op.count.offset,
                        cta=op.count.cta,
                        cta_div=op.count.cta_div,
                        warp=op.count.warp,
                        lane=op.count.lane,
                        loop=op.count.loop,
                        numel=cnt_arr.numel,
                        max_ctas=max_ctas,
                        role_first_warp=role_first_warp,
                        role_warps=role_warps,
                        max_lanes=0,
                        loop_counts=loop_counts,
                        array_label=repr(op.count.array),
                        location=f"{location}.count",
                        err_cls=PlanError,
                    )
                max_count = 0 if cnt_arr.max_val is None else max(0, cnt_arr.max_val)
            else:
                max_count = op.count
            child_reachable = static_reachable and (max_count > 0)
            _check_mem_bounds_in_ops(
                op.body,
                tid=tid,
                role_idx=role_idx,
                role_first_warp=role_first_warp,
                role_warps=role_warps,
                max_ctas=max_ctas,
                arrays=arrays,
                buffers=buffers,
                loop_counts=loop_counts + (max_count,),
                static_reachable=child_reachable,
                prefix=op_path,
            )


def _check_template_panel_commit_warps(
    ops: tuple[PlanOp, ...],
    *,
    tid: str,
    role_idx: int,
    cta_warps: int,
    prefix: str = "",
) -> None:
    for idx, op in enumerate(ops):
        op_path = f"{prefix}.body[{idx}]" if prefix else str(idx)
        location = f"template {tid} role {role_idx} op {op_path}"
        if isinstance(op, PanelCommitOp):
            if op.producers > cta_warps:
                raise PlanError(
                    f"panel_commit producers ({op.producers}) exceeds CTA warps ({cta_warps}) "
                    f"at {location}"
                )
            if op.readers > cta_warps:
                raise PlanError(
                    f"panel_commit readers ({op.readers}) exceeds CTA warps ({cta_warps}) "
                    f"at {location}"
                )
        elif isinstance(op, LoopOp):
            _check_template_panel_commit_warps(
                op.body,
                tid=tid,
                role_idx=role_idx,
                cta_warps=cta_warps,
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
    panel_slots: int,
    prof: BoardProfile,
    prefix: str = "",
) -> None:
    for idx, op in enumerate(ops):
        op_path = f"{prefix}.body[{idx}]" if prefix else str(idx)
        location = f"template {tid} role {role_idx} op {op_path}"
        if isinstance(
            op,
            (
                IssueOp,
                LoadOp,
                StoreOp,
                CpAsyncOp,
                ShuffleOp,
                SharedLoadOp,
                SharedStoreOp,
                AtomicOp,
            ),
        ):
            if op.unit not in prof.units:
                raise PlanError(f"Unknown unit {op.unit!r} at {location}")
            if isinstance(op, CpAsyncOp) and panel_slots < 1:
                raise PlanError(
                    f"cp_async requires template {tid!r} panel_slots >= 1 at {location}"
                )
            if isinstance(op, LoadOp) and op.cache == "ca":
                if prof.schema != PROFILE_SCHEMA_V4:
                    raise PlanError(
                        f"load with cache='ca' requires {PROFILE_SCHEMA_V4!r} profile, "
                        f"got {prof.schema!r} at {location}"
                    )
                if prof.l1_smem_total_bytes <= 0:
                    raise PlanError(
                        f"load with cache='ca' requires l1_smem_total_bytes > 0 "
                        f"(got {prof.l1_smem_total_bytes}) at {location}"
                    )
        elif isinstance(op, BarrierOp):
            if op.id >= prof.barriers_per_cta:
                raise PlanError(
                    f"Barrier id {op.id} out of range [0, {prof.barriers_per_cta}) at {location}"
                )
            if op.warps > cta_warps:
                raise PlanError(
                    f"Barrier {op.id} warps ({op.warps}) exceeds CTA warps ({cta_warps}) at {location}"
                )
        elif isinstance(op, (PanelAcquireOp, PanelCommitOp, PanelWaitOp, PanelReleaseOp)):
            if panel_slots < 1:
                raise PlanError(
                    f"Panel op requires template {tid!r} panel_slots >= 1 at {location}"
                )
            if isinstance(op, PanelCommitOp):
                if op.producers > cta_warps:
                    raise PlanError(
                        f"panel_commit producers ({op.producers}) exceeds CTA warps "
                        f"({cta_warps}) at {location}"
                    )
                if op.readers > cta_warps:
                    raise PlanError(
                        f"panel_commit readers ({op.readers}) exceeds CTA warps "
                        f"({cta_warps}) at {location}"
                    )
        elif isinstance(op, LoopOp):
            _validate_ops_against_profile(
                op.body,
                tid=tid,
                role_idx=role_idx,
                cta_warps=cta_warps,
                panel_slots=panel_slots,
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
                panel_slots=tmpl.panel_slots,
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


def _validate_arrays(
    raw_arrays: Any,
    arrays_dir: str | Path | None,
) -> dict[str, ArraySpec]:
    arr_map = _require_dict(raw_arrays, "plan.arrays")
    if not arr_map:
        return {}
    if arrays_dir is None:
        raise PlanError(
            "arrays_dir is required when plan.arrays declares external binary arrays"
        )
    parsed: dict[str, ArraySpec] = {}
    for aid, raw_entry in arr_map.items():
        aid_s = _require_nonempty_str(aid, "array ID")
        entry_label = f"arrays[{aid_s!r}]"
        entry = _require_dict(raw_entry, entry_label)
        _check_exact_keys(entry, _ARRAY_KEYS, entry_label)

        dtype = _require_nonempty_str(entry["dtype"], f"{entry_label}.dtype")
        if dtype not in VALID_ARRAY_DTYPES:
            raise PlanError(
                f"Invalid dtype {dtype!r} for {entry_label}; expected one of {sorted(VALID_ARRAY_DTYPES)}"
            )

        raw_shape = _require_list(entry["shape"], f"{entry_label}.shape")
        if not raw_shape:
            raise PlanError(f"{entry_label}.shape must be non-empty")
        shape_list: list[int] = []
        for dim_idx, raw_dim in enumerate(raw_shape):
            if type(raw_dim) is not int or raw_dim < 0:
                raise PlanError(
                    f"Expected non-negative integer for {entry_label}.shape[{dim_idx}], "
                    f"got {raw_dim!r}"
                )
            shape_list.append(raw_dim)
        numel = math.prod(shape_list)
        if numel > MAX_INT32:
            raise PlanError(
                f"Array {aid_s!r} element count ({numel}) exceeds 2^31 - 1 ({MAX_INT32})"
            )

        sha256 = entry["sha256"]
        if not _is_lower_sha256(sha256):
            raise PlanError(
                f"Expected 64-character lowercase hex sha256 for {entry_label}, got {sha256!r}"
            )

        relpath, _ = _validate_array_relpath(
            entry["file"], f"{entry_label}.file", err_cls=PlanError
        )
        min_val, max_val = _read_and_verify_array_file(
            relpath=relpath,
            dtype=dtype,
            numel=numel,
            sha256=sha256,
            arrays_dir=arrays_dir,
            label=repr(aid_s),
            err_cls=PlanError,
        )
        parsed[aid_s] = ArraySpec(
            id=aid_s,
            file=relpath,
            dtype=dtype,
            shape=tuple(shape_list),
            numel=numel,
            sha256=sha256,
            min_val=min_val,
            max_val=max_val,
        )
    return parsed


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
    arrays_dir: str | Path | None = None,
) -> ExecutionPlan:
    """Validate a decoded plan mapping against andante.sm120.plan.v3, v4 or v5 (and optionally a profile)."""
    if not isinstance(data, Mapping):
        raise PlanError(f"Expected JSON object for plan, got {type(data).__name__}")
    plan_obj = dict(data)
    if "schema" not in plan_obj:
        raise PlanError(f"Missing 'schema' in plan; expected one of {sorted(PLAN_SCHEMAS)}")
    schema = plan_obj["schema"]
    if schema not in PLAN_SCHEMAS:
        raise PlanError(
            f"Unsupported plan schema {schema!r}, expected one of {sorted(PLAN_SCHEMAS)}"
        )
    if schema == PLAN_SCHEMA_V3:
        plan_version = 3
    elif schema == PLAN_SCHEMA_V4:
        plan_version = 4
    else:
        plan_version = 5
    is_v4_or_v5 = plan_version >= 4
    _check_exact_keys(plan_obj, _PLAN_KEYS_V4 if is_v4_or_v5 else _PLAN_KEYS_V3, "plan")

    labels = _require_dict(plan_obj["labels"], "plan.labels")
    try:
        plan_digest_hex = canonical_digest(plan_obj)
    except ValueError as exc:
        raise PlanError(f"Plan contains non-finite JSON values: {exc}") from exc

    interval = _validate_interval(plan_obj["interval"])
    resolved_arrays_dir = _normalize_arrays_dir(arrays_dir, err_cls=PlanError)
    arrays = _validate_arrays(plan_obj["arrays"], resolved_arrays_dir) if is_v4_or_v5 else {}
    buffers = _validate_buffers(plan_obj["buffers"])

    raw_templates = _require_dict(plan_obj["templates"], "plan.templates")
    if not raw_templates:
        raise PlanError("Plan must define at least one template")

    expected_tmpl_keys = _TEMPLATE_KEYS_V4 if is_v4_or_v5 else _TEMPLATE_KEYS_V3
    templates: dict[str, TemplateSpec] = {}
    for tid, raw_tmpl in raw_templates.items():
        tid_s = _require_nonempty_str(tid, "template ID")
        tmpl_obj = _require_dict(raw_tmpl, f"templates[{tid_s!r}]")
        _check_exact_keys(tmpl_obj, expected_tmpl_keys, f"templates[{tid_s!r}]")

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
        panel_slots = (
            _require_int(
                tmpl_obj["panel_slots"],
                f"templates[{tid_s!r}].panel_slots",
                minimum=0,
                maximum=MAX_PANEL_SLOTS,
            )
            if is_v4_or_v5
            else 0
        )

        raw_roles = _require_list(tmpl_obj["roles"], f"templates[{tid_s!r}].roles")
        if not raw_roles:
            raise PlanError(f"Template {tid_s!r} must define at least one role")

        barrier_warps: dict[int, int] = {}
        roles: list[RoleSpec] = []
        first_warp = 0
        for role_idx, raw_role in enumerate(raw_roles):
            role_label = f"templates[{tid_s!r}].roles[{role_idx}]"
            role_obj = _require_dict(raw_role, role_label)
            _check_exact_keys(role_obj, _ROLE_KEYS, role_label)
            warps = _require_int(role_obj["warps"], f"{role_label}.warps", minimum=1)
            program = _parse_program(
                role_obj["program"],
                tid=tid_s,
                role_idx=role_idx,
                role_first_warp=first_warp,
                role_warps=warps,
                panel_slots=panel_slots,
                plan_version=plan_version,
                arrays=arrays,
                buffers=buffers,
                scopes=[set()],
                loop_depth=0,
                barrier_warps=barrier_warps,
            )
            roles.append(RoleSpec(warps=warps, program=program))
            first_warp += warps

        if is_v4_or_v5:
            for role_idx, role in enumerate(roles):
                _check_template_panel_commit_warps(
                    role.program, tid=tid_s, role_idx=role_idx, cta_warps=first_warp
                )

        templates[tid_s] = TemplateSpec(
            id=tid_s,
            threads=threads,
            regs_per_thread=regs,
            static_smem=static_smem,
            dynamic_smem=dynamic_smem,
            roles=tuple(roles),
            panel_slots=panel_slots,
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
                arrays=arrays,
                buffers=buffers,
                loop_counts=(),
                static_reachable=True,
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
        schema=schema,
        arrays=arrays,
        arrays_dir=resolved_arrays_dir,
    )
    if profile is not None:
        validate_plan_for_profile(plan, profile)
    return plan


def read_plan(
    path: str | Path,
    profile: BoardProfile | Mapping[str, Any] | None = None,
    arrays_dir: str | Path | None = None,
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
    resolved_arrays_dir = (
        p.parent
        if arrays_dir is None
        else _normalize_arrays_dir(arrays_dir, err_cls=PlanError)
    )
    return validate_plan(data, profile=profile, arrays_dir=resolved_arrays_dir)


def _reverify_arrays(arrays: Mapping[str, ArraySpec], arrays_dir: Path) -> None:
    for aid, spec in arrays.items():
        min_val, max_val = _read_and_verify_array_file(
            relpath=spec.file,
            dtype=spec.dtype,
            numel=spec.numel,
            sha256=spec.sha256,
            arrays_dir=arrays_dir,
            label=repr(aid),
            err_cls=PlanError,
        )
        if min_val != spec.min_val or max_val != spec.max_val:
            raise PlanError(
                f"Array {aid!r} contents at {arrays_dir} do not match previously validated bounds"
            )


def load_plan(
    plan_or_path: ExecutionPlan | str | Path | Mapping[str, Any],
    profile: BoardProfile | Mapping[str, Any] | None = None,
    arrays_dir: str | Path | None = None,
) -> ExecutionPlan:
    """Return a validated ExecutionPlan from a path, mapping or ExecutionPlan."""
    if isinstance(plan_or_path, ExecutionPlan):
        result = plan_or_path
        if arrays_dir is not None:
            new_dir = _normalize_arrays_dir(arrays_dir, err_cls=PlanError)
            assert new_dir is not None
            if result.arrays and new_dir != result.arrays_dir:
                _reverify_arrays(result.arrays, new_dir)
            result = replace(result, arrays_dir=new_dir)
        if profile is not None:
            validate_plan_for_profile(result, profile)
        return result
    if isinstance(plan_or_path, (str, Path)):
        return read_plan(plan_or_path, profile=profile, arrays_dir=arrays_dir)
    if isinstance(plan_or_path, Mapping):
        return validate_plan(plan_or_path, profile=profile, arrays_dir=arrays_dir)
    raise PlanError(
        f"Expected ExecutionPlan, path or mapping, got {type(plan_or_path).__name__}"
    )


def plan_digest(
    plan_or_path: ExecutionPlan | str | Path | Mapping[str, Any],
    arrays_dir: str | Path | None = None,
) -> str:
    """Return the canonical SHA-256 hex digest for a validated execution plan."""
    return load_plan(plan_or_path, arrays_dir=arrays_dir).digest

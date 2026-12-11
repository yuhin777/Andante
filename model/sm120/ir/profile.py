"""Strict board profile loader and validator for andante.sm120.profile.v3 and v4."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

PROFILE_SCHEMA_V3 = "andante.sm120.profile.v3"
PROFILE_SCHEMA_V4 = "andante.sm120.profile.v4"
PROFILE_SCHEMA = PROFILE_SCHEMA_V3
PROFILE_SCHEMAS = frozenset({PROFILE_SCHEMA_V3, PROFILE_SCHEMA_V4})

MAX_INT32 = (1 << 31) - 1
MAX_BARRIERS_PER_CTA = 1024
MAX_L1_SETS = 1024
MAX_L1_WAYS = 32

_ENTRY_KEYS = frozenset({"value", "unit", "source", "evidence"})
_VALID_SOURCES = frozenset({"device_attribute", "probe", "fit", "assumption"})
_UNIT_REQUIRED_KEYS = frozenset({"scope", "count", "interval", "latency"})
_UNIT_ALLOWED_KEYS_V4 = _UNIT_REQUIRED_KEYS | frozenset({"resource"})
_VALID_SCOPES = frozenset({"partition", "sm"})
_VALID_ARBITRATION = frozenset({"oldest", "round_robin"})
_VALID_L2_HASH = frozenset({"linear", "xor7"})

# (expected_unit, kind, min_value, max_value)
_PROFILE_SPEC_V3: dict[str, tuple[str, str, int | None, int | None]] = {
    "core_mhz": ("MHz", "int", 100, 5000),
    "sms": ("count", "int", 1, MAX_INT32),
    "partitions_per_sm": ("count", "int", 1, MAX_INT32),
    "warp_size": ("threads", "int", 32, 32),
    "max_threads_per_block": ("threads", "int", 1, MAX_INT32),
    "max_blocks_per_sm": ("count", "int", 1, MAX_INT32),
    "max_warps_per_sm": ("count", "int", 1, MAX_INT32),
    "regs_per_sm": ("registers", "int", 1, MAX_INT32),
    "max_regs_per_thread": ("registers", "int", 1, MAX_INT32),
    "reg_alloc_unit": ("registers", "int", 1, MAX_INT32),
    "smem_per_sm": ("bytes", "int", 0, MAX_INT32),
    "smem_per_block_optin": ("bytes", "int", 0, MAX_INT32),
    "smem_reserved_per_block": ("bytes", "int", 0, MAX_INT32),
    "smem_alloc_unit": ("bytes", "int", 1, MAX_INT32),
    "barriers_per_cta": ("count", "int", 0, MAX_BARRIERS_PER_CTA),
    "grid_launch_cycles": ("cycles", "int", 0, MAX_INT32),
    "cta_launch_cycles": ("cycles", "int", 0, MAX_INT32),
    "cta_dispatch_q16": ("q16_cycles", "int", 1, MAX_INT32),
    "issue_per_partition": ("count", "int", 1, MAX_INT32),
    "barrier_release_cycles": ("cycles", "int", 0, MAX_INT32),
    "barrier_cycles_per_warp": ("cycles", "int", 0, MAX_INT32),
    "graph_launch_cycles": ("cycles", "int", 0, MAX_INT32),
    "arbitration": ("policy", "policy", None, None),
    "units": ("table", "table", None, None),
    "l2_mhz": ("MHz", "int", 100, 5000),
    "dram_mhz": ("MHz", "int", 1, MAX_INT32),
    "l2_partitions": ("count", "int", 1, MAX_INT32),
    "l2_sets": ("count", "int", 1, MAX_INT32),
    "l2_ways": ("count", "int", 1, 31),
    "l2_mshrs": ("count", "int", 1, 1024),
    "l2_merge_limit": ("count", "int", 1, MAX_INT32),
    "l2_lookup_queue": ("count", "int", 1, MAX_INT32),
    "l2_hash": ("policy", "l2_hash", None, None),
    "dram_channels": ("count", "int", 1, MAX_INT32),
    "rop_cycles": ("cycles", "int", 0, MAX_INT32),
    "return_cycles": ("cycles", "int", 0, MAX_INT32),
    "dram_latency_q16": ("q16_cycles", "int", 0, MAX_INT32),
    "dram_service_q16": ("q16_cycles", "int", 0, MAX_INT32),
    "sm_sector_q16": ("q16_cycles", "int", 1, MAX_INT32),
    "sm_line_q16": ("q16_cycles", "int", 0, MAX_INT32),
    "sm_queue_sectors": ("count", "int", 32, MAX_INT32),
    "l2_writeback_entries": ("count", "int", 4, MAX_INT32),
    "dram_banks": ("count", "int", 1, MAX_INT32),
    "dram_row_bytes": ("bytes", "int", 128, MAX_INT32),
    "dram_row_miss_q16": ("q16_cycles", "int", 0, MAX_INT32),
    "dram_row_window": ("count", "int", 0, 1024),
}

_PROFILE_SPEC = _PROFILE_SPEC_V3

_PROFILE_SPEC_V4_EXTRA: dict[str, tuple[str, str, int | None, int | None]] = {
    "l1_smem_total_bytes": ("bytes", "int", 0, MAX_INT32),
    "l1_sets": ("count", "int", 1, MAX_L1_SETS),
    "l1_ways": ("count", "int", 1, MAX_L1_WAYS),
    "l1_hit_cycles": ("cycles", "int", 1, MAX_INT32),
}

_PROFILE_SPEC_V4: dict[str, tuple[str, str, int | None, int | None]] = {
    **_PROFILE_SPEC_V3,
    **_PROFILE_SPEC_V4_EXTRA,
}

_EXPECTED_PROFILE_KEYS_V3 = frozenset(_PROFILE_SPEC_V3)
_EXPECTED_PROFILE_KEYS_V4 = frozenset(_PROFILE_SPEC_V4)


class ProfileError(ValueError):
    """Raised when a board profile violates the andante.sm120.profile.v3 or v4 contract."""


def _reject_json_constant(token: str) -> Any:
    raise ProfileError(f"Unsupported non-finite JSON constant {token!r}")


def canonical_digest(value: Any) -> str:
    """Return the canonical JSON SHA-256 hex digest of a JSON-compatible object."""
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ProfileError(f"Value is not valid finite JSON: {exc}") from exc
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _require_dict(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProfileError(f"Expected JSON object for {label}, got {type(value).__name__}")
    return value


def _check_exact_keys(mapping: Mapping[str, Any], expected: frozenset[str], label: str) -> None:
    keys = set(mapping)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        parts: list[str] = []
        if missing:
            parts.append(f"missing entries {missing}")
        if extra:
            parts.append(f"unknown entries {extra}")
        raise ProfileError(f"Invalid keys in {label}: {', '.join(parts)}")


def _require_int(value: Any, name: str, unit: str, min_val: int | None, max_val: int | None) -> int:
    if type(value) is not int:
        raise ProfileError(
            f"Profile entry {name!r} (unit {unit!r}) requires an integer value, got {value!r}"
        )
    if min_val is not None and max_val is not None:
        if min_val == max_val and value != min_val:
            raise ProfileError(
                f"Profile entry {name!r} (unit {unit!r}) value {value} must be {min_val}"
            )
        if not (min_val <= value <= max_val):
            raise ProfileError(
                f"Profile entry {name!r} (unit {unit!r}) value {value} must be in [{min_val}, {max_val}]"
            )
    if min_val is not None and value < min_val:
        raise ProfileError(
            f"Profile entry {name!r} (unit {unit!r}) value {value} must be >= {min_val}"
        )
    if max_val is not None and value > max_val:
        raise ProfileError(
            f"Profile entry {name!r} (unit {unit!r}) value {value} must be <= {max_val}"
        )
    return value


@dataclass(frozen=True)
class UnitSpec:
    """Validated service specification for one hardware execution unit."""

    scope: str
    count: int
    interval: int
    latency: int
    resource: str | None = None


@dataclass(frozen=True)
class BoardProfile:
    """Validated board profile matching andante.sm120.profile.v3 or v4."""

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
    barrier_cycles_per_warp: int
    graph_launch_cycles: int
    arbitration: str
    units: dict[str, UnitSpec]
    l2_mhz: int
    dram_mhz: int
    l2_partitions: int
    l2_sets: int
    l2_ways: int
    l2_mshrs: int
    l2_merge_limit: int
    l2_lookup_queue: int
    l2_hash: str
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
    raw: dict[str, Any]
    digest: str
    schema: str = PROFILE_SCHEMA_V3
    l1_smem_total_bytes: int = 0
    l1_sets: int = 1
    l1_ways: int = 1
    l1_hit_cycles: int = 1

    @property
    def regs_per_partition(self) -> int:
        """Number of registers owned by each warp scheduling partition."""
        return self.regs_per_sm // self.partitions_per_sm

    def sorted_unit_names(self) -> tuple[str, ...]:
        """Return hardware unit names in deterministic sorted order."""
        return tuple(sorted(self.units))

    def unit_indices(self) -> dict[str, int]:
        """Map unit names to lowered integer unit indices (sorted by unit name)."""
        return {name: idx for idx, name in enumerate(self.sorted_unit_names())}

    def effective_resource(self, unit_name: str) -> str:
        """Return the effective shared-resource pool name for `unit_name`."""
        spec = self.units[unit_name]
        return spec.resource if spec.resource is not None else unit_name

    def sorted_resource_names(self) -> tuple[str, ...]:
        """Return effective resource pool names in deterministic sorted order."""
        return tuple(sorted({self.effective_resource(name) for name in self.units}))

    def resource_indices(self) -> dict[str, int]:
        """Map effective resource pool names to lowered integer resource indices."""
        return {name: idx for idx, name in enumerate(self.sorted_resource_names())}


def _validate_units_table(raw_units: Any, *, is_v4: bool) -> dict[str, UnitSpec]:
    units_obj = _require_dict(raw_units, "profile['units'].value")
    parsed: dict[str, UnitSpec] = {}
    resource_specs: dict[str, tuple[str, str, int]] = {}
    for uname, uspec in units_obj.items():
        if not isinstance(uname, str) or not uname:
            raise ProfileError(f"Invalid unit name {uname!r} in profile units table")
        spec_d = _require_dict(uspec, f"units[{uname!r}]")
        if is_v4:
            keys = set(spec_d)
            missing = sorted(_UNIT_REQUIRED_KEYS - keys)
            extra = sorted(keys - _UNIT_ALLOWED_KEYS_V4)
            if missing or extra:
                parts: list[str] = []
                if missing:
                    parts.append(f"missing entries {missing}")
                if extra:
                    parts.append(f"unknown entries {extra}")
                raise ProfileError(f"Invalid keys in units[{uname!r}]: {', '.join(parts)}")
        else:
            _check_exact_keys(spec_d, _UNIT_REQUIRED_KEYS, f"units[{uname!r}]")

        scope = spec_d["scope"]
        if not isinstance(scope, str) or scope not in _VALID_SCOPES:
            raise ProfileError(
                f"Unit {uname!r} has invalid scope {scope!r}; expected one of {sorted(_VALID_SCOPES)}"
            )
        count = spec_d["count"]
        if type(count) is not int or not (1 <= count <= MAX_INT32):
            raise ProfileError(
                f"Unit {uname!r} count must be an integer in [1, {MAX_INT32}], got {count!r}"
            )
        interval = spec_d["interval"]
        if type(interval) is not int or not (1 <= interval <= MAX_INT32):
            raise ProfileError(
                f"Unit {uname!r} interval must be an integer in [1, {MAX_INT32}], got {interval!r}"
            )
        latency = spec_d["latency"]
        if type(latency) is not int or not (interval <= latency <= MAX_INT32):
            raise ProfileError(
                f"Unit {uname!r} latency ({latency!r}) must be an integer in "
                f"[{interval}, {MAX_INT32}]"
            )

        if is_v4 and "resource" in spec_d:
            resource = spec_d["resource"]
            if not isinstance(resource, str) or not resource:
                raise ProfileError(
                    f"Unit {uname!r} resource must be a non-empty string, got {resource!r}"
                )
        else:
            resource = uname

        if resource in resource_specs:
            first_unit, first_scope, first_count = resource_specs[resource]
            if scope != first_scope or count != first_count:
                raise ProfileError(
                    f"Unit {uname!r} shares resource {resource!r} with unit {first_unit!r} "
                    f"but declares (scope={scope!r}, count={count}) != "
                    f"(scope={first_scope!r}, count={first_count})"
                )
        else:
            resource_specs[resource] = (uname, scope, count)

        parsed[uname] = UnitSpec(
            scope=scope,
            count=count,
            interval=interval,
            latency=latency,
            resource=resource,
        )
    return parsed


def _is_power_of_two(value: int) -> bool:
    return value >= 1 and (value & (value - 1)) == 0


def validate_profile(data: Mapping[str, Any]) -> BoardProfile:
    """Validate a decoded profile mapping against andante.sm120.profile.v3 or v4."""
    if not isinstance(data, Mapping):
        raise ProfileError(f"Expected JSON object for profile, got {type(data).__name__}")
    profile_obj = dict(data)
    if "schema" not in profile_obj:
        raise ProfileError(
            f"Missing 'schema' in profile; expected one of {sorted(PROFILE_SCHEMAS)}"
        )
    schema = profile_obj["schema"]
    if schema not in PROFILE_SCHEMAS:
        raise ProfileError(
            f"Unsupported profile schema {schema!r}, expected one of {sorted(PROFILE_SCHEMAS)}"
        )
    is_v4 = schema == PROFILE_SCHEMA_V4
    spec_table = _PROFILE_SPEC_V4 if is_v4 else _PROFILE_SPEC_V3
    expected_keys = _EXPECTED_PROFILE_KEYS_V4 if is_v4 else _EXPECTED_PROFILE_KEYS_V3

    entries_obj = {k: v for k, v in profile_obj.items() if k != "schema"}
    _check_exact_keys(entries_obj, expected_keys, "profile")

    values: dict[str, Any] = {}
    for name, (expected_unit, kind, min_val, max_val) in spec_table.items():
        entry = _require_dict(entries_obj[name], f"profile[{name!r}]")
        _check_exact_keys(entry, _ENTRY_KEYS, f"profile[{name!r}]")

        unit = entry["unit"]
        if unit != expected_unit:
            raise ProfileError(
                f"Profile entry {name!r} has unit {unit!r}, expected {expected_unit!r}"
            )

        source = entry["source"]
        if not isinstance(source, str) or source not in _VALID_SOURCES:
            raise ProfileError(
                f"Profile entry {name!r} has invalid source {source!r}; "
                f"expected one of {sorted(_VALID_SOURCES)}"
            )

        evidence = entry["evidence"]
        if not isinstance(evidence, str):
            raise ProfileError(
                f"Profile entry {name!r} evidence must be a string, got {type(evidence).__name__}"
            )
        if source != "assumption" and not evidence.strip():
            raise ProfileError(
                f"Profile entry {name!r} with source {source!r} requires non-empty evidence"
            )

        val = entry["value"]
        if kind == "int":
            values[name] = _require_int(val, name, expected_unit, min_val, max_val)
        elif kind == "policy":
            if not isinstance(val, str) or val not in _VALID_ARBITRATION:
                raise ProfileError(
                    f"Profile entry {name!r} (unit {expected_unit!r}) value {val!r} must be one of "
                    f"{sorted(_VALID_ARBITRATION)}"
                )
            values[name] = val
        elif kind == "l2_hash":
            if not isinstance(val, str) or val not in _VALID_L2_HASH:
                raise ProfileError(
                    f"Profile entry {name!r} (unit {expected_unit!r}) value {val!r} must be one of "
                    f"{sorted(_VALID_L2_HASH)}"
                )
            values[name] = val
        elif kind == "table":
            values[name] = _validate_units_table(val, is_v4=is_v4)
        else:
            raise AssertionError(f"Unhandled spec kind {kind!r}")

    if values["regs_per_sm"] % values["partitions_per_sm"] != 0:
        raise ProfileError(
            f"Profile entry 'regs_per_sm' ({values['regs_per_sm']}) must divide evenly by "
            f"'partitions_per_sm' ({values['partitions_per_sm']})"
        )
    if not _is_power_of_two(values["l2_partitions"]):
        raise ProfileError(
            f"Profile entry 'l2_partitions' ({values['l2_partitions']}) must be a power of two"
        )
    if not _is_power_of_two(values["l2_sets"]):
        raise ProfileError(
            f"Profile entry 'l2_sets' ({values['l2_sets']}) must be a power of two"
        )
    if values["l2_hash"] == "xor7" and (
        values["l2_partitions"] != 128 or values["l2_sets"] != 256
    ):
        raise ProfileError(
            f"Profile entry 'l2_hash' 'xor7' requires l2_partitions=128 and l2_sets=256, "
            f"got l2_partitions={values['l2_partitions']}, l2_sets={values['l2_sets']}"
        )
    if not _is_power_of_two(values["dram_row_bytes"]):
        raise ProfileError(
            f"Profile entry 'dram_row_bytes' ({values['dram_row_bytes']}) must be a power of two"
        )
    if is_v4 and not _is_power_of_two(values["l1_sets"]):
        raise ProfileError(
            f"Profile entry 'l1_sets' ({values['l1_sets']}) must be a power of two"
        )

    digest_hex = canonical_digest(profile_obj)
    return BoardProfile(
        core_mhz=values["core_mhz"],
        sms=values["sms"],
        partitions_per_sm=values["partitions_per_sm"],
        warp_size=values["warp_size"],
        max_threads_per_block=values["max_threads_per_block"],
        max_blocks_per_sm=values["max_blocks_per_sm"],
        max_warps_per_sm=values["max_warps_per_sm"],
        regs_per_sm=values["regs_per_sm"],
        max_regs_per_thread=values["max_regs_per_thread"],
        reg_alloc_unit=values["reg_alloc_unit"],
        smem_per_sm=values["smem_per_sm"],
        smem_per_block_optin=values["smem_per_block_optin"],
        smem_reserved_per_block=values["smem_reserved_per_block"],
        smem_alloc_unit=values["smem_alloc_unit"],
        barriers_per_cta=values["barriers_per_cta"],
        grid_launch_cycles=values["grid_launch_cycles"],
        cta_launch_cycles=values["cta_launch_cycles"],
        cta_dispatch_q16=values["cta_dispatch_q16"],
        issue_per_partition=values["issue_per_partition"],
        barrier_release_cycles=values["barrier_release_cycles"],
        barrier_cycles_per_warp=values["barrier_cycles_per_warp"],
        graph_launch_cycles=values["graph_launch_cycles"],
        arbitration=values["arbitration"],
        units=values["units"],
        l2_mhz=values["l2_mhz"],
        dram_mhz=values["dram_mhz"],
        l2_partitions=values["l2_partitions"],
        l2_sets=values["l2_sets"],
        l2_ways=values["l2_ways"],
        l2_mshrs=values["l2_mshrs"],
        l2_merge_limit=values["l2_merge_limit"],
        l2_lookup_queue=values["l2_lookup_queue"],
        l2_hash=values["l2_hash"],
        dram_channels=values["dram_channels"],
        rop_cycles=values["rop_cycles"],
        return_cycles=values["return_cycles"],
        dram_latency_q16=values["dram_latency_q16"],
        dram_service_q16=values["dram_service_q16"],
        sm_sector_q16=values["sm_sector_q16"],
        sm_line_q16=values["sm_line_q16"],
        sm_queue_sectors=values["sm_queue_sectors"],
        l2_writeback_entries=values["l2_writeback_entries"],
        dram_banks=values["dram_banks"],
        dram_row_bytes=values["dram_row_bytes"],
        dram_row_miss_q16=values["dram_row_miss_q16"],
        dram_row_window=values["dram_row_window"],
        raw=dict(profile_obj),
        digest=digest_hex,
        schema=schema,
        l1_smem_total_bytes=values["l1_smem_total_bytes"] if is_v4 else 0,
        l1_sets=values["l1_sets"] if is_v4 else 1,
        l1_ways=values["l1_ways"] if is_v4 else 1,
        l1_hit_cycles=values["l1_hit_cycles"] if is_v4 else 1,
    )


def read_profile(path: str | Path) -> BoardProfile:
    """Read and validate a board profile JSON file from disk."""
    p = Path(path)
    if not p.is_file():
        raise ProfileError(f"Profile file does not exist: {p}")
    try:
        text = p.read_text(encoding="utf-8")
        data = json.loads(text, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, OSError) as exc:
        raise ProfileError(f"Invalid profile JSON in {p}: {exc}") from exc
    return validate_profile(data)


def load_profile(profile_or_path: BoardProfile | str | Path | Mapping[str, Any]) -> BoardProfile:
    """Return a validated BoardProfile from a path, mapping or BoardProfile."""
    if isinstance(profile_or_path, BoardProfile):
        return profile_or_path
    if isinstance(profile_or_path, (str, Path)):
        return read_profile(profile_or_path)
    if isinstance(profile_or_path, Mapping):
        return validate_profile(profile_or_path)
    raise ProfileError(
        f"Expected BoardProfile, path or mapping, got {type(profile_or_path).__name__}"
    )


def profile_digest(profile_or_path: BoardProfile | str | Path | Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 hex digest for a validated profile."""
    return load_profile(profile_or_path).digest

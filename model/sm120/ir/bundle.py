"""Strict capture bundle writer and reader for andante.sm120.capture.v1."""

from __future__ import annotations

import array
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

SCHEMA = "andante.sm120.capture.v1"
MODE = "trace_conditioned"

_MANIFEST_KEYS = frozenset({
    "schema",
    "workload",
    "endpoint",
    "mode",
    "backend",
    "source",
    "device",
    "case",
    "layout",
    "stages",
    "arrays",
})
_ARRAY_RECORD_KEYS = frozenset({"file", "dtype", "shape", "sha256", "unit", "producer"})
_ARRAY_INPUT_KEYS = frozenset({"data", "dtype", "shape", "unit", "producer"})
_STAGE_KEYS = frozenset({"name", "outputs"})

_WORKLOAD_ARRAYS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "csa": (
        frozenset({"table_main", "table_extra", "ids", "counts", "local", "extra", "lens"}),
        frozenset({"scores", "out"}),
    ),
    "msa": (
        frozenset({"visible", "ids", "q2k"}),
        frozenset({"scores", "union_blocks", "union_masks", "union_count", "out"}),
    ),
}


class CaptureError(ValueError):
    """Raised when a capture bundle violates the schema, digest, endpoint or data contract."""


@dataclass(frozen=True)
class DTypeSpec:
    name: str
    typecode: str
    itemsize: int


def _pick_code(candidates: tuple[str, ...], itemsize: int, dtype_name: str) -> DTypeSpec:
    for code in candidates:
        if array.array(code).itemsize == itemsize:
            return DTypeSpec(dtype_name, code, itemsize)
    raise RuntimeError(f"Host Python array module lacks a {itemsize}-byte typecode for {dtype_name}")


DTYPES: dict[str, DTypeSpec] = {
    "int8": _pick_code(("b",), 1, "int8"),
    "uint8": _pick_code(("B",), 1, "uint8"),
    "int16": _pick_code(("h",), 2, "int16"),
    "uint16": _pick_code(("H",), 2, "uint16"),
    "int32": _pick_code(("i", "l"), 4, "int32"),
    "int64": _pick_code(("q", "l"), 8, "int64"),
    "float32": _pick_code(("f",), 4, "float32"),
    "bfloat16": _pick_code(("H",), 2, "bfloat16"),
}


def _reject_json_constant(token: str) -> Any:
    raise CaptureError(f"Unsupported non-finite JSON constant {token!r}")


def _require_nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise CaptureError(f"Expected non-empty string for {label}, got {value!r}")
    return value


def _require_dict(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CaptureError(f"Expected JSON object for {label}, got {type(value).__name__}")
    return value


def _check_exact_keys(mapping: dict[str, Any], expected: frozenset[str], label: str) -> None:
    keys = set(mapping)
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing keys {missing}")
        if extra:
            parts.append(f"unknown keys {extra}")
        raise CaptureError(f"Invalid keys in {label}: {', '.join(parts)}")


def _validate_shape(shape: Any, label: str) -> list[int]:
    if not isinstance(shape, (list, tuple)):
        raise CaptureError(f"Expected list of non-negative ints for {label}, got {type(shape).__name__}")
    result: list[int] = []
    for idx, dim in enumerate(shape):
        if type(dim) is not int or dim < 0:
            raise CaptureError(f"Invalid dimension {dim!r} at {label}[{idx}]; expected non-negative int")
        result.append(dim)
    return result


def _validate_stages_structure(stages: Any) -> list[dict[str, Any]]:
    if not isinstance(stages, list):
        raise CaptureError(f"Expected list for stages, got {type(stages).__name__}")
    seen_stages: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for idx, entry in enumerate(stages):
        stage_obj = _require_dict(entry, f"stages[{idx}]")
        _check_exact_keys(stage_obj, _STAGE_KEYS, f"stages[{idx}]")
        name = _require_nonempty_str(stage_obj["name"], f"stages[{idx}].name")
        if name in seen_stages:
            raise CaptureError(f"Duplicate stage {name!r} in stages")
        seen_stages.add(name)
        outputs = stage_obj["outputs"]
        if not isinstance(outputs, list):
            raise CaptureError(f"Expected list for stages[{idx}].outputs")
        seen_outputs: set[str] = set()
        norm_outputs: list[str] = []
        for out_idx, arr_name in enumerate(outputs):
            if not isinstance(arr_name, str) or not arr_name.isidentifier():
                raise CaptureError(
                    f"Stage {name!r} output[{out_idx}]={arr_name!r} is not a valid Python identifier"
                )
            if arr_name in seen_outputs:
                raise CaptureError(f"Stage {name!r} lists duplicate output {arr_name!r}")
            seen_outputs.add(arr_name)
            norm_outputs.append(arr_name)
        normalized.append({"name": name, "outputs": norm_outputs})
    return normalized


def load_endpoints() -> dict[str, Any]:
    """Load the authoritative endpoint and stage table from endpoints.json."""
    path = Path(__file__).resolve().parent.parent / "endpoints.json"
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(data, dict) or data.get("schema") != "andante.sm120.endpoints.v1":
        raise CaptureError(f"Invalid endpoints manifest at {path}")
    return data


@dataclass
class BundleArray:
    """Metadata and typed access for one array inside a validated bundle."""

    name: str
    file: str
    dtype: str
    shape: tuple[int, ...]
    sha256: str
    unit: str
    producer: str
    path: Path
    _cached: array.array | None = field(default=None, repr=False, compare=False)

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.numel * DTYPES[self.dtype].itemsize

    def as_bytes(self) -> bytes:
        return self.path.read_bytes()

    def as_array(self) -> array.array:
        if self._cached is not None:
            return self._cached
        if self.dtype == "bfloat16":
            raise CaptureError(
                f"Array {self.name!r} has dtype 'bfloat16', which is stored as raw 2-byte words and not decoded"
            )
        spec = DTYPES[self.dtype]
        arr = array.array(spec.typecode)
        arr.frombytes(self.path.read_bytes())
        if sys.byteorder != "little" and arr.itemsize > 1:
            arr.byteswap()
        self._cached = arr
        return arr


@dataclass(frozen=True)
class Bundle:
    """Validated capture bundle containing manifest metadata and typed arrays."""

    path: Path
    manifest: dict[str, Any]
    manifest_sha256: str
    arrays: dict[str, BundleArray]

    @property
    def schema(self) -> str:
        return self.manifest["schema"]

    @property
    def workload(self) -> str:
        return self.manifest["workload"]

    @property
    def endpoint(self) -> str:
        return self.manifest["endpoint"]

    @property
    def mode(self) -> str:
        return self.manifest["mode"]

    @property
    def case(self) -> dict[str, Any]:
        return self.manifest["case"]

    @property
    def layout(self) -> dict[str, Any]:
        return self.manifest["layout"]

    @property
    def stages(self) -> list[dict[str, Any]]:
        return self.manifest["stages"]

    def array(self, name: str) -> array.array:
        if name not in self.arrays:
            raise CaptureError(f"Array {name!r} is not present in bundle")
        return self.arrays[name].as_array()


def _to_little_endian_bytes(data: Any, name: str) -> bytes:
    if isinstance(data, array.array) and sys.byteorder != "little" and data.itemsize > 1:
        swapped = array.array(data.typecode, data)
        swapped.byteswap()
        return swapped.tobytes()
    try:
        view = memoryview(data)
    except TypeError as exc:
        raise CaptureError(f"Array {name!r} data must be bytes-like, got {type(data).__name__}") from exc
    try:
        return view.tobytes()
    finally:
        view.release()


def write_bundle(
    path: str | Path,
    *,
    workload: str,
    endpoint: str,
    backend: dict[str, Any],
    source: dict[str, Any],
    device: dict[str, Any],
    case: dict[str, Any],
    layout: dict[str, Any],
    stages: list[dict[str, Any]],
    arrays: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Write a capture bundle to a new directory and return the manifest dict."""
    target = Path(path)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Bundle directory already exists: {target}")

    workload_s = _require_nonempty_str(workload, "workload")
    endpoint_s = _require_nonempty_str(endpoint, "endpoint")
    backend_d = dict(_require_dict(backend, "backend"))
    source_d = dict(_require_dict(source, "source"))
    device_d = dict(_require_dict(device, "device"))
    case_d = dict(_require_dict(case, "case"))
    layout_d = dict(_require_dict(layout, "layout"))
    norm_stages = _validate_stages_structure(stages)
    arrays_in = _require_dict(arrays, "arrays")

    manifest_arrays: dict[str, dict[str, Any]] = {}
    payloads: dict[str, bytes] = {}
    for name, spec in arrays_in.items():
        if not isinstance(name, str) or not name.isidentifier():
            raise CaptureError(f"Array name {name!r} is not a valid Python identifier")
        spec_d = _require_dict(spec, f"arrays[{name!r}]")
        _check_exact_keys(spec_d, _ARRAY_INPUT_KEYS, f"arrays[{name!r}]")
        dtype = _require_nonempty_str(spec_d["dtype"], f"arrays[{name!r}].dtype")
        if dtype not in DTYPES:
            raise CaptureError(f"Unknown dtype {dtype!r} for array {name!r}")
        shape = _validate_shape(spec_d["shape"], f"arrays[{name!r}].shape")
        unit = _require_nonempty_str(spec_d["unit"], f"arrays[{name!r}].unit")
        producer = _require_nonempty_str(spec_d["producer"], f"arrays[{name!r}].producer")
        raw = _to_little_endian_bytes(spec_d["data"], name)
        expected_nbytes = math.prod(shape) * DTYPES[dtype].itemsize
        if len(raw) != expected_nbytes:
            raise CaptureError(
                f"Array {name!r} byte length {len(raw)} does not match shape {shape} * {dtype} "
                f"({expected_nbytes} bytes)"
            )
        digest = hashlib.sha256(raw).hexdigest()
        manifest_arrays[name] = {
            "file": f"arrays/{name}.bin",
            "dtype": dtype,
            "shape": shape,
            "sha256": digest,
            "unit": unit,
            "producer": producer,
        }
        payloads[name] = raw

    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "workload": workload_s,
        "endpoint": endpoint_s,
        "mode": MODE,
        "backend": backend_d,
        "source": source_d,
        "device": device_d,
        "case": case_d,
        "layout": layout_d,
        "stages": norm_stages,
        "arrays": manifest_arrays,
    }
    try:
        manifest_text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise CaptureError(f"Manifest is not valid JSON without NaN/Inf: {exc}") from exc

    target.mkdir(parents=True, exist_ok=False)
    arrays_dir = target / "arrays"
    arrays_dir.mkdir(exist_ok=False)
    for name, raw in payloads.items():
        (arrays_dir / f"{name}.bin").write_bytes(raw)
    (target / "manifest.json").write_text(manifest_text, encoding="utf-8")
    return manifest


def _hash_and_check_file(path: Path, expected_nbytes: int, expected_sha256: str, name: str) -> None:
    if not path.exists():
        raise CaptureError(f"Missing binary file for array {name!r}: {path}")
    if path.is_symlink() or not path.is_file():
        raise CaptureError(f"Array {name!r} path is not a regular file: {path}")
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            hasher.update(chunk)
    if total != expected_nbytes:
        raise CaptureError(
            f"Size mismatch for array {name!r}: expected {expected_nbytes} bytes, got {total}"
        )
    actual_sha256 = hasher.hexdigest()
    if actual_sha256 != expected_sha256:
        raise CaptureError(
            f"SHA-256 digest mismatch for array {name!r}: expected {expected_sha256}, got {actual_sha256}"
        )


def _validate_endpoints_and_producers(
    workload: str,
    endpoint: str,
    stages: list[dict[str, Any]],
    arrays_meta: dict[str, dict[str, Any]],
) -> None:
    endpoints_doc = load_endpoints()
    workloads = endpoints_doc["workloads"]
    if workload not in workloads:
        raise CaptureError(f"Unknown workload {workload!r}; expected one of {sorted(workloads)}")
    wl_spec = workloads[workload]
    ep_map = wl_spec["endpoints"]
    if endpoint not in ep_map:
        raise CaptureError(
            f"Unknown endpoint {endpoint!r} for workload {workload!r}; expected one of {sorted(ep_map)}"
        )
    ep_spec = ep_map[endpoint]
    if ep_spec["status"] != "available":
        reason = ep_spec.get("reason", "not available")
        raise CaptureError(
            f"Endpoint {endpoint!r} for workload {workload!r} has status {ep_spec['status']!r}: {reason}"
        )

    stage_defs = wl_spec["stages"]
    stage_names_all = [s["name"] for s in stage_defs]
    first_stage = ep_spec["first"]
    if first_stage not in stage_names_all:
        raise CaptureError(
            f"Endpoint {endpoint!r} for workload {workload!r} references unknown first stage {first_stage!r}"
        )
    expected_stages = stage_names_all[stage_names_all.index(first_stage) :]
    recorded_names = [s["name"] for s in stages]
    recorded_set = set(recorded_names)

    unrecorded_producers = [
        (arr_name, rec["producer"])
        for arr_name, rec in arrays_meta.items()
        if rec["producer"] != "input" and rec["producer"] not in recorded_set
    ]

    if recorded_names != expected_stages:
        extra_msg = ""
        if unrecorded_producers:
            details = ", ".join(
                f"array {arr_name!r} declares unrecorded producer stage {prod!r}"
                for arr_name, prod in unrecorded_producers
            )
            extra_msg = f" ({details})"
        raise CaptureError(
            f"Stage sequence mismatch for {workload}/{endpoint}: "
            f"expected {expected_stages}, got {recorded_names}{extra_msg}"
        )

    if unrecorded_producers:
        arr_name, prod = unrecorded_producers[0]
        raise CaptureError(
            f"Array {arr_name!r} declares producer stage {prod!r}, which is not in recorded stages {recorded_names}"
        )

    stage_writes = {
        s["name"]: set(s["writes"])
        for s in stage_defs
        if s["name"] in recorded_set
    }
    expected_producer: dict[str, str] = {}
    for arr_name in arrays_meta:
        writers = [st for st in expected_stages if arr_name in stage_writes[st]]
        if len(writers) > 1:
            raise CaptureError(
                f"Contract error: array {arr_name!r} is written by multiple stages {writers}"
            )
        expected_producer[arr_name] = writers[0] if writers else "input"

    for arr_name, rec in arrays_meta.items():
        if rec["producer"] != expected_producer[arr_name]:
            raise CaptureError(
                f"Producer mismatch for array {arr_name!r} on {workload}/{endpoint}: "
                f"expected producer {expected_producer[arr_name]!r}, got {rec['producer']!r}"
            )

    required_arrays, optional_arrays = _WORKLOAD_ARRAYS[workload]
    missing_req = sorted(required_arrays - set(arrays_meta))
    if missing_req:
        raise CaptureError(
            f"Missing required array(s) for workload {workload!r}: {missing_req}"
        )
    unknown_arrays = sorted(set(arrays_meta) - (required_arrays | optional_arrays))
    if unknown_arrays:
        raise CaptureError(
            f"Unknown array(s) for workload {workload!r}: {unknown_arrays}"
        )

    for stage in stages:
        st_name = stage["name"]
        declared = stage["outputs"]
        for arr_name in declared:
            if arr_name not in arrays_meta:
                raise CaptureError(
                    f"Stage {st_name!r} lists uncaptured array {arr_name!r} in outputs"
                )
        expected_outputs = {
            arr_name for arr_name, prod in expected_producer.items() if prod == st_name
        }
        declared_set = set(declared)
        if declared_set != expected_outputs:
            missing = sorted(expected_outputs - declared_set)
            unexpected = sorted(declared_set - expected_outputs)
            raise CaptureError(
                f"Stage {st_name!r} outputs mismatch: missing {missing}, unexpected {unexpected}"
            )


def read_bundle(path: str | Path) -> Bundle:
    """Read and strictly validate a capture bundle directory."""
    root = Path(path)
    if not root.exists():
        raise CaptureError(f"Bundle directory does not exist: {root}")
    if root.is_symlink() or not root.is_dir():
        raise CaptureError(f"Bundle path is not a directory: {root}")

    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if entry.is_symlink():
            raise CaptureError(f"Symlinks are not allowed in bundle directory: {entry.name}")
        if entry.name not in ("manifest.json", "arrays"):
            raise CaptureError(f"Stray entry in bundle directory: {entry.name}")

    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise CaptureError(f"Missing manifest.json in bundle directory: {root}")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CaptureError(f"Invalid manifest.json: {exc}") from exc

    manifest = _require_dict(manifest, "manifest.json")
    _check_exact_keys(manifest, _MANIFEST_KEYS, "manifest.json")

    if manifest["schema"] != SCHEMA:
        raise CaptureError(f"Unsupported schema {manifest['schema']!r}, expected {SCHEMA!r}")
    if manifest["mode"] != MODE:
        raise CaptureError(f"Unsupported mode {manifest['mode']!r}, expected {MODE!r}")

    workload = _require_nonempty_str(manifest["workload"], "manifest.workload")
    endpoint = _require_nonempty_str(manifest["endpoint"], "manifest.endpoint")
    _require_dict(manifest["backend"], "manifest.backend")
    _require_dict(manifest["source"], "manifest.source")
    _require_dict(manifest["device"], "manifest.device")
    _require_dict(manifest["case"], "manifest.case")
    _require_dict(manifest["layout"], "manifest.layout")
    stages = _validate_stages_structure(manifest["stages"])
    raw_arrays = _require_dict(manifest["arrays"], "manifest.arrays")

    arrays_dir = root / "arrays"
    if raw_arrays and (not arrays_dir.exists() or arrays_dir.is_symlink() or not arrays_dir.is_dir()):
        raise CaptureError(f"Missing arrays directory in bundle: {arrays_dir}")
    if arrays_dir.exists():
        if arrays_dir.is_symlink() or not arrays_dir.is_dir():
            raise CaptureError(f"Invalid arrays directory in bundle: {arrays_dir}")
        expected_filenames = {f"{name}.bin" for name in raw_arrays if isinstance(name, str)}
        for entry in sorted(arrays_dir.iterdir(), key=lambda p: p.name):
            if entry.is_symlink() or not entry.is_file():
                raise CaptureError(f"Stray or non-regular entry in arrays directory: arrays/{entry.name}")
            if entry.name not in expected_filenames:
                raise CaptureError(f"Stray file not named in manifest: arrays/{entry.name}")

    parsed_meta: dict[str, dict[str, Any]] = {}
    bundle_arrays: dict[str, BundleArray] = {}
    for name, rec in raw_arrays.items():
        if not isinstance(name, str) or not name.isidentifier():
            raise CaptureError(f"Array name {name!r} is not a valid Python identifier")
        rec_d = _require_dict(rec, f"arrays[{name!r}]")
        _check_exact_keys(rec_d, _ARRAY_RECORD_KEYS, f"arrays[{name!r}]")

        expected_file = f"arrays/{name}.bin"
        if rec_d["file"] != expected_file:
            raise CaptureError(
                f"Invalid file field for array {name!r}: expected {expected_file!r}, got {rec_d['file']!r}"
            )
        dtype = _require_nonempty_str(rec_d["dtype"], f"arrays[{name!r}].dtype")
        if dtype not in DTYPES:
            raise CaptureError(f"Unknown dtype {dtype!r} for array {name!r}")
        shape = _validate_shape(rec_d["shape"], f"arrays[{name!r}].shape")
        sha256 = _require_nonempty_str(rec_d["sha256"], f"arrays[{name!r}].sha256")
        if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
            raise CaptureError(f"Invalid sha256 hex digest {sha256!r} for array {name!r}")
        unit = _require_nonempty_str(rec_d["unit"], f"arrays[{name!r}].unit")
        producer = _require_nonempty_str(rec_d["producer"], f"arrays[{name!r}].producer")

        array_path = arrays_dir / f"{name}.bin"
        expected_nbytes = math.prod(shape) * DTYPES[dtype].itemsize
        _hash_and_check_file(array_path, expected_nbytes, sha256, name)

        parsed_meta[name] = {
            "file": expected_file,
            "dtype": dtype,
            "shape": shape,
            "sha256": sha256,
            "unit": unit,
            "producer": producer,
        }
        bundle_arrays[name] = BundleArray(
            name=name,
            file=expected_file,
            dtype=dtype,
            shape=tuple(shape),
            sha256=sha256,
            unit=unit,
            producer=producer,
            path=array_path,
        )

    _validate_endpoints_and_producers(workload, endpoint, stages, parsed_meta)
    return Bundle(
        path=root,
        manifest=manifest,
        manifest_sha256=manifest_sha256,
        arrays=bundle_arrays,
    )

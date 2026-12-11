"""SM120 prediction runner and diagnostic occupancy helper."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Any, Mapping

from .ir.lower import (
    LOWERED_SCHEMA_V5,
    LoweredPlan,
    format_lowered,
    lower_to_plan,
    ordered_template_ids,
)
from .ir.plan import ExecutionPlan, load_plan, occupancy
from .ir.profile import BoardProfile, load_profile

ENGINE_OUTPUT_SCHEMA_V2 = "andante.sm120.engine-output.v2"
ENGINE_OUTPUT_SCHEMA_V3 = "andante.sm120.engine-output.v3"
ENGINE_OUTPUT_SCHEMA = ENGINE_OUTPUT_SCHEMA_V2
PREDICTION_SCHEMA_V2 = "andante.sm120.prediction.v2"
PREDICTION_SCHEMA_V3 = "andante.sm120.prediction.v3"
PREDICTION_SCHEMA = PREDICTION_SCHEMA_V2

_ENGINE_OUTPUT_KEYS = frozenset(
    {"schema", "cycles", "grids", "templates", "ctas_per_sm", "peak_resident_ctas", "memory"}
)
_GRID_OUT_KEYS = frozenset({"start", "end"})
_TMPL_OUT_KEYS = frozenset({"occupancy", "limit", "stalls"})
_STALL_ORDER = (
    "launch",
    "issued",
    "dependency",
    "barrier",
    "memory_queue",
    "unit_busy",
    "issue_slot",
)
_STALL_KEYS = frozenset(_STALL_ORDER)
_MEMORY_ORDER_V2 = (
    "useful_bytes",
    "load_sectors",
    "store_sectors",
    "l2_hits",
    "l2_merges",
    "l2_misses",
    "retries",
    "dram_read_sectors",
    "dram_write_sectors",
)
_MEMORY_ORDER_V3 = ("l1_hits", "l1_merges", "l1_misses", *_MEMORY_ORDER_V2)
_MEMORY_KEYS_V2 = frozenset(_MEMORY_ORDER_V2)
_MEMORY_KEYS_V3 = frozenset(_MEMORY_ORDER_V3)
_LIMIT_NAMES = frozenset({"blocks", "warps", "regs", "smem"})

DEFAULT_RUNTIME_DIR = Path(__file__).resolve().parent / "runtime"
DEFAULT_ENGINE_PATH = DEFAULT_RUNTIME_DIR / "build" / "sm120-engine"
DEFAULT_BUILD_SCRIPT = DEFAULT_RUNTIME_DIR / "build.sh"


class EngineError(RuntimeError):
    """Raised when building or running the SM120 C++ engine fails or returns invalid JSON."""


def _reject_json_constant(token: str) -> Any:
    raise EngineError(f"Engine output contains non-finite JSON constant {token!r}")


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _engine_needs_rebuild(binary: Path, runtime_dir: Path) -> bool:
    if not binary.is_file():
        return True
    bin_mtime_ns = binary.stat().st_mtime_ns
    build_dir = runtime_dir / "build"
    candidates: list[Path] = []
    build_script = runtime_dir / "build.sh"
    if build_script.is_file():
        candidates.append(build_script)
    for pattern in ("*.cpp", "*.hpp"):
        for src in runtime_dir.rglob(pattern):
            if build_dir not in src.parents and src.is_file():
                candidates.append(src)
    return any(src.stat().st_mtime_ns > bin_mtime_ns for src in candidates)


def ensure_engine_binary(engine_path: str | Path | None = None) -> Path:
    """Return path to the sm120-engine executable, building or rebuilding via build.sh if needed."""
    if engine_path is not None:
        target = Path(engine_path)
        if not target.is_file():
            raise EngineError(f"Engine binary does not exist: {target}")
        return target

    if not _engine_needs_rebuild(DEFAULT_ENGINE_PATH, DEFAULT_RUNTIME_DIR):
        return DEFAULT_ENGINE_PATH

    if not DEFAULT_BUILD_SCRIPT.is_file():
        raise EngineError(
            f"Engine binary missing or stale ({DEFAULT_ENGINE_PATH}) and build script not found "
            f"({DEFAULT_BUILD_SCRIPT})"
        )

    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        ["bash", str(DEFAULT_BUILD_SCRIPT)],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise EngineError(
            f"Failed to build sm120-engine via {DEFAULT_BUILD_SCRIPT} "
            f"(exit {proc.returncode}): {detail}"
        )
    if not DEFAULT_ENGINE_PATH.is_file():
        raise EngineError(
            f"Build script {DEFAULT_BUILD_SCRIPT} completed without creating {DEFAULT_ENGINE_PATH}"
        )
    return DEFAULT_ENGINE_PATH


def _require_nonneg_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise EngineError(f"Expected non-negative integer for {label}, got {value!r}")
    return value


def _validate_engine_output(
    raw_text: str,
    lowered: LoweredPlan,
) -> dict[str, Any]:
    try:
        data = json.loads(raw_text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise EngineError(f"Invalid JSON from sm120-engine: {exc}") from exc

    if not isinstance(data, dict):
        raise EngineError(f"Engine output must be a JSON object, got {type(data).__name__}")
    if set(data) != _ENGINE_OUTPUT_KEYS:
        raise EngineError(f"Unexpected keys in engine output: {sorted(data)}")
    is_v5 = lowered.schema == LOWERED_SCHEMA_V5
    expected_out_schema = (
        ENGINE_OUTPUT_SCHEMA_V3 if is_v5 else ENGINE_OUTPUT_SCHEMA_V2
    )
    if data["schema"] != expected_out_schema:
        raise EngineError(
            f"Unsupported engine output schema {data['schema']!r}, expected {expected_out_schema!r}"
        )

    cycles = _require_nonneg_int(data["cycles"], "engine.cycles")

    grids = data["grids"]
    if not isinstance(grids, list) or len(grids) != len(lowered.grids):
        raise EngineError(
            f"Engine output 'grids' length mismatch: expected {len(lowered.grids)}"
        )
    norm_grids: list[dict[str, int]] = []
    for idx, entry in enumerate(grids):
        if not isinstance(entry, dict) or set(entry) != _GRID_OUT_KEYS:
            raise EngineError(f"Invalid engine output grids[{idx}] keys")
        start = _require_nonneg_int(entry["start"], f"engine.grids[{idx}].start")
        end = _require_nonneg_int(entry["end"], f"engine.grids[{idx}].end")
        norm_grids.append({"start": start, "end": end})

    templates = data["templates"]
    if not isinstance(templates, list) or len(templates) != len(lowered.templates):
        raise EngineError(
            f"Engine output 'templates' length mismatch: expected {len(lowered.templates)}"
        )
    norm_templates: list[dict[str, Any]] = []
    for idx, entry in enumerate(templates):
        if not isinstance(entry, dict) or set(entry) != _TMPL_OUT_KEYS:
            raise EngineError(f"Invalid engine output templates[{idx}] keys")
        occ = _require_nonneg_int(entry["occupancy"], f"engine.templates[{idx}].occupancy")
        if occ < 1:
            raise EngineError(f"Engine output templates[{idx}].occupancy must be >= 1, got {occ}")
        limit = entry["limit"]
        if not isinstance(limit, str) or limit not in _LIMIT_NAMES:
            raise EngineError(f"Invalid engine output templates[{idx}].limit {limit!r}")
        stalls = entry["stalls"]
        if not isinstance(stalls, dict) or set(stalls) != _STALL_KEYS:
            raise EngineError(f"Invalid engine output templates[{idx}].stalls keys")
        norm_stalls = {
            key: _require_nonneg_int(stalls[key], f"engine.templates[{idx}].stalls.{key}")
            for key in _STALL_ORDER
        }
        norm_templates.append({"occupancy": occ, "limit": limit, "stalls": norm_stalls})

    ctas_per_sm = data["ctas_per_sm"]
    if not isinstance(ctas_per_sm, list) or len(ctas_per_sm) != lowered.profile.sms:
        raise EngineError(
            f"Engine output 'ctas_per_sm' length mismatch: expected {lowered.profile.sms}"
        )
    norm_ctas_per_sm = [
        _require_nonneg_int(val, f"engine.ctas_per_sm[{idx}]")
        for idx, val in enumerate(ctas_per_sm)
    ]

    peak_resident_ctas = _require_nonneg_int(
        data["peak_resident_ctas"], "engine.peak_resident_ctas"
    )

    memory_order = _MEMORY_ORDER_V3 if is_v5 else _MEMORY_ORDER_V2
    memory_keys = _MEMORY_KEYS_V3 if is_v5 else _MEMORY_KEYS_V2
    memory = data["memory"]
    if not isinstance(memory, dict) or set(memory) != memory_keys:
        raise EngineError("Invalid engine output 'memory' keys")
    norm_memory = {
        key: _require_nonneg_int(memory[key], f"engine.memory.{key}")
        for key in memory_order
    }

    return {
        "cycles": cycles,
        "grids": norm_grids,
        "templates": norm_templates,
        "ctas_per_sm": norm_ctas_per_sm,
        "peak_resident_ctas": peak_resident_ctas,
        "memory": norm_memory,
    }


def template_occupancy_report(
    plan: ExecutionPlan | str | Path | Mapping[str, Any],
    profile: BoardProfile | str | Path | Mapping[str, Any],
    arrays_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute diagnostic per-template occupancy in lowered template order."""
    prof = load_profile(profile)
    exec_plan = load_plan(plan, profile=prof, arrays_dir=arrays_dir)
    entries = []
    for tid in ordered_template_ids(exec_plan):
        ctas, limit = occupancy(exec_plan.templates[tid], prof)
        entries.append({"id": tid, "occupancy": ctas, "limit": limit})
    return {"templates": entries}


def predict_plan(
    plan: ExecutionPlan | str | Path | Mapping[str, Any],
    profile: BoardProfile | str | Path | Mapping[str, Any],
    *,
    engine_path: str | Path | None = None,
    arrays_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate, lower, run the SM120 C++ engine and return prediction.v2 or prediction.v3."""
    prof = load_profile(profile)
    exec_plan = load_plan(plan, profile=prof, arrays_dir=arrays_dir)
    lowered = lower_to_plan(exec_plan, prof, arrays_dir=arrays_dir)
    lowered_text = format_lowered(lowered)
    lowered_bytes = lowered_text.encode("ascii")

    eff_arrays_dir = Path(arrays_dir) if arrays_dir is not None else exec_plan.arrays_dir
    if lowered.arrays and eff_arrays_dir is None:
        raise EngineError("arrays_dir is required when arrays are declared")

    engine_bin = ensure_engine_binary(engine_path)
    engine_sha256 = _sha256_file(engine_bin)

    with TemporaryDirectory() as tmpdir:
        lowered_path = Path(tmpdir) / "lowered.txt"
        lowered_path.write_bytes(lowered_bytes)
        lowered_sha256 = _sha256_file(lowered_path)

        cmd = [str(engine_bin), "run", str(lowered_path)]
        if lowered.arrays:
            assert eff_arrays_dir is not None
            cmd.extend(["--arrays-dir", str(eff_arrays_dir)])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            raise EngineError(
                f"sm120-engine failed with exit code {proc.returncode}: {err}"
            )

    engine_out = _validate_engine_output(proc.stdout, lowered)
    cycles = engine_out["cycles"]
    microseconds = cycles / prof.core_mhz

    pred_schema = (
        PREDICTION_SCHEMA_V3
        if lowered.schema == LOWERED_SCHEMA_V5
        else PREDICTION_SCHEMA_V2
    )
    return {
        "schema": pred_schema,
        "plan_sha256": exec_plan.digest,
        "profile_sha256": prof.digest,
        "lowered_sha256": lowered_sha256,
        "engine_sha256": engine_sha256,
        "cycles": cycles,
        "microseconds": microseconds,
        "grids": engine_out["grids"],
        "templates": engine_out["templates"],
        "ctas_per_sm": engine_out["ctas_per_sm"],
        "peak_resident_ctas": engine_out["peak_resident_ctas"],
        "memory": engine_out["memory"],
    }

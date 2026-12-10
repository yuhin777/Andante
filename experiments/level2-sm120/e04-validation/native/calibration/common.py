"""Shared data-loading, split-guard, engine-prediction, and comparison helpers for SM120 calibration.

Multi-run calibration and blind evaluation support explicit per-subprobe source
overrides (for example passing ``--mixed-run-dir`` to supply ``mixed_pairs``
from a replacement run directory alongside the primary ``run_dir``).

Fit-fragment JSON schema (emitted by ``fit_compute.py`` and ``fit_memory.py``,
and consumed by ``assemble.py``):

.. code-block:: json

    {
      "schema": "andante.sm120.calibration-fit.v1",
      "domain": "compute | memory",
      "run_id": "<probe-run-id>",
      "entries": {
        "<profile_entry_name>": {
          "value": 0,
          "unit": "<expected_unit>",
          "source": "fit | probe | assumption",
          "evidence": "<probe IDs and run ID, or empty for assumption>"
        }
      },
      "sweeps": [
        {
          "param": "<profile_entry_name>",
          "values": [1, 2, 4],
          "effect_on_predictions": [
            {
              "value": 1,
              "calibration_mape_pct": 0.0,
              "max_abs_error_pct": 0.0
            }
          ]
        }
      ]
    }

Notes on ``entries``:
- Keys match the active board profile schema (``core_mhz``, ``units``,
  ``barrier_cycles_per_warp``, ``graph_launch_cycles``, ``dram_latency_q16``, etc.).
- Additionally, a fit fragment may specify ``"units.<unit_name>"`` with
  ``value`` equal to ``{"scope": ..., "count": ..., "interval": ..., "latency": ...}``
  and ``unit`` equal to ``"table"`` to update a single hardware unit inside
  ``profile["units"]`` without overwriting other units.
- ``schema``, ``domain``, and ``run_id`` are recommended metadata fields;
  ``assemble.py`` requires ``entries`` and ``sweeps``.

Comparison & MAPE conventions:
- ``compare(...)`` returns ``signed_rel_error = (predicted - measured) / measured``
  (fractional, e.g. ``-0.05`` for -5%) and ``signed_error_pct = 100.0 * signed_rel_error``.
- ``mape(records)`` returns percentage points (e.g. ``5.0`` means 5.0%), so the
  calibration gate is ``mape(records) <= 10.0`` and ``max_abs_error_pct <= 20.0``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Mapping, TypeVar

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.sm120.ir.profile import PROFILE_SCHEMA, validate_profile  # noqa: E402
from model.sm120.predict import predict_plan  # noqa: E402

CALIBRATION_DIR = Path(__file__).resolve().parent
PROBES_DIR = CALIBRATION_DIR.parent / "probes"
ROSTER_PATH = PROBES_DIR / "roster.json"

SUMMARY_SCHEMA = "andante.sm120.service-probe-summary.v1"
FREEZE_SCHEMA = "andante.sm120.calibration-freeze.v1"
FIT_SCHEMA = "andante.sm120.calibration-fit.v1"

# Admission-rule entries preserved from the occupancy profile.
ADMISSION_ENTRY_NAMES = frozenset(
    {
        "sms",
        "partitions_per_sm",
        "warp_size",
        "max_threads_per_block",
        "max_blocks_per_sm",
        "max_warps_per_sm",
        "regs_per_sm",
        "max_regs_per_thread",
        "reg_alloc_unit",
        "smem_per_sm",
        "smem_per_block_optin",
        "smem_reserved_per_block",
        "smem_alloc_unit",
    }
)

# Neutral uniform placeholders for hardware units prior to fitting.
_NEUTRAL_UNIT_SPEC: dict[str, Any] = {
    "scope": "partition",
    "count": 1,
    "interval": 1,
    "latency": 4,
}
DEFAULT_UNIT_SPECS: dict[str, dict[str, Any]] = {
    name: dict(_NEUTRAL_UNIT_SPEC)
    for name in (
        "branch",
        "fma",
        "imad",
        "lsu",
        "sfu",
        "tensor_bf16",
        "tensor_fp8",
        "timer",
        "uniform",
    )
}


class CalibrationError(RuntimeError):
    """Base error for calibration loading, fitting, assembly, or evaluation."""


class SplitGuardError(CalibrationError):
    """Raised when held-out rows are accessed before freeze or reach fitting code."""


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Return lowercase hex SHA-256 of a file on disk."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found for sha256: {p}")
    hasher = hashlib.sha256()
    with p.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Unsupported non-finite JSON constant {token!r}")


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON object from disk, rejecting NaN/Infinity."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {p}, got {type(data).__name__}")
    return data


def write_json(path: str | Path, payload: Mapping[str, Any], *, overwrite: bool = False) -> Path:
    """Write a formatted JSON file cleanly."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with p.open(mode, encoding="utf-8") as handle:
        handle.write(text)
    return p


def _resolve_summary_path(run_dir: str | Path) -> tuple[Path, str]:
    p = Path(run_dir)
    if p.is_dir():
        summary_path = p / "summary.json"
        run_id = p.name
    elif p.is_file():
        summary_path = p
        run_id = p.parent.name
    else:
        raise FileNotFoundError(f"Run directory or summary file does not exist: {p}")
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing summary.json in {p}")
    return summary_path, run_id


def resolve_subprobe_run_dirs(
    run_dir: str | Path,
    *,
    mixed_run_dir: str | Path | None = None,
    subprobe_run_dirs: Mapping[str, str | Path] | None = None,
) -> dict[str, Path]:
    """Resolve explicit per-subprobe override run directories for multi-run calibration."""
    del run_dir
    if subprobe_run_dirs is not None:
        resolved = {str(k): Path(v) for k, v in subprobe_run_dirs.items()}
        if mixed_run_dir is not None:
            resolved["mixed_pairs"] = Path(mixed_run_dir)
        return resolved

    if mixed_run_dir is not None:
        return {"mixed_pairs": Path(mixed_run_dir)}

    return {}


def summary_sources(
    run_dir: str | Path,
    *,
    mixed_run_dir: str | Path | None = None,
    subprobe_run_dirs: Mapping[str, str | Path] | None = None,
) -> dict[str, Path]:
    """Return mapping from source role ('primary', '<subprobe>') to ``summary.json`` paths."""
    primary_path, _ = _resolve_summary_path(run_dir)
    sources: dict[str, Path] = {"primary": primary_path}
    overrides = resolve_subprobe_run_dirs(
        run_dir,
        mixed_run_dir=mixed_run_dir,
        subprobe_run_dirs=subprobe_run_dirs,
    )
    for sub, ov_dir in sorted(overrides.items()):
        ov_path, _ = _resolve_summary_path(ov_dir)
        sources[sub] = ov_path
    return sources


def load_roster(roster_path: str | Path | None = None) -> tuple[dict[str, dict[str, Any]], str]:
    """Load frozen roster entries indexed by config_id alongside roster SHA-256."""
    rp = Path(roster_path) if roster_path is not None else ROSTER_PATH
    if not rp.is_file():
        raise FileNotFoundError(f"Missing roster file: {rp}")
    raw_bytes = rp.read_bytes()
    digest = sha256_bytes(raw_bytes)
    doc = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(doc, dict) or not isinstance(doc.get("entries"), list):
        raise ValueError(f"Malformed roster JSON at {rp}")
    by_id: dict[str, dict[str, Any]] = {}
    for entry in doc["entries"]:
        cid = entry.get("config_id")
        role = entry.get("role")
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"Roster entry missing config_id in {rp}")
        if role not in ("calibration", "held_out"):
            raise ValueError(f"Roster entry {cid!r} has invalid role {role!r}")
        if cid in by_id:
            raise ValueError(f"Duplicate config_id {cid!r} in {rp}")
        by_id[cid] = dict(entry)
    return by_id, digest


def load_clock_regime(run_dir: str | Path) -> dict[str, Any]:
    """Return the ``clock_regime`` section of ``summary.json``."""
    summary_path, _ = _resolve_summary_path(run_dir)
    doc = read_json(summary_path)
    clock_regime = doc.get("clock_regime")
    if not isinstance(clock_regime, dict):
        raise ValueError(f"Missing or invalid 'clock_regime' in {summary_path}")
    return dict(clock_regime)


def _load_single_summary(
    run_dir: str | Path,
    *,
    roster_map: Mapping[str, Mapping[str, Any]],
    roster_digest: str,
) -> list[dict[str, Any]]:
    summary_path, run_id = _resolve_summary_path(run_dir)
    doc = read_json(summary_path)
    if doc.get("schema") != SUMMARY_SCHEMA:
        raise ValueError(
            f"Unsupported summary schema {doc.get('schema')!r} in {summary_path}; "
            f"expected {SUMMARY_SCHEMA!r}"
        )
    if "roster_sha256" in doc and doc["roster_sha256"] != roster_digest:
        raise ValueError(
            f"Summary roster_sha256 {doc['roster_sha256']!r} does not match "
            f"roster file digest {roster_digest!r}"
        )

    entries = doc.get("entries")
    if not isinstance(entries, list):
        raise ValueError(f"Missing 'entries' list in {summary_path}")

    aux_by_id: dict[str, dict[str, dict[str, Any]]] = {}
    for aux in doc.get("auxiliary_metrics", []):
        if not isinstance(aux, dict):
            continue
        acid = aux.get("config_id")
        ametric = aux.get("metric")
        if isinstance(acid, str) and isinstance(ametric, str):
            aux_by_id.setdefault(acid, {})[ametric] = dict(aux)

    joined: list[dict[str, Any]] = []
    for raw_entry in entries:
        if not isinstance(raw_entry, dict):
            raise ValueError(f"Non-object entry in {summary_path}")
        cid = raw_entry.get("config_id")
        if not isinstance(cid, str) or cid not in roster_map:
            raise ValueError(f"Probe config_id {cid!r} not found in frozen roster")
        r_entry = roster_map[cid]

        if "role" in raw_entry and raw_entry["role"] != r_entry["role"]:
            raise ValueError(
                f"Role mismatch for {cid!r}: summary has {raw_entry['role']!r}, "
                f"roster has {r_entry['role']!r}"
            )
        if "metric" in raw_entry and raw_entry["metric"] != r_entry["metric"]:
            raise ValueError(
                f"Metric mismatch for {cid!r}: summary has {raw_entry['metric']!r}, "
                f"roster has {r_entry['metric']!r}"
            )
        if "unit" in raw_entry and raw_entry["unit"] != r_entry["unit"]:
            raise ValueError(
                f"Unit mismatch for {cid!r}: summary has {raw_entry['unit']!r}, "
                f"roster has {r_entry['unit']!r}"
            )

        row = dict(raw_entry)
        row["role"] = r_entry["role"]
        row["split"] = r_entry["role"]
        row.setdefault("probe", r_entry["probe"])
        row.setdefault("subprobe", r_entry["subprobe"])
        row.setdefault("params", dict(r_entry["params"]))
        row.setdefault("target_parameters", list(r_entry["target_parameters"]))
        row.setdefault("metric", r_entry["metric"])
        row.setdefault("unit", r_entry["unit"])
        row.setdefault("run_id", run_id)
        row["auxiliary_metrics"] = {
            k: dict(v) for k, v in aux_by_id.get(cid, {}).items()
        }
        joined.append(row)
    return joined


def load_summary(
    run_dir: str | Path,
    *,
    roster_path: str | Path | None = None,
    mixed_run_dir: str | Path | None = None,
    subprobe_run_dirs: Mapping[str, str | Path] | None = None,
) -> list[dict[str, Any]]:
    """Load ``summary.json`` from ``run_dir`` (with subprobe overrides) and join ``roster.json``."""
    roster_map, roster_digest = load_roster(roster_path)
    primary_rows = _load_single_summary(
        run_dir,
        roster_map=roster_map,
        roster_digest=roster_digest,
    )
    overrides = resolve_subprobe_run_dirs(
        run_dir,
        mixed_run_dir=mixed_run_dir,
        subprobe_run_dirs=subprobe_run_dirs,
    )
    if not overrides:
        return primary_rows

    override_by_cid: dict[str, dict[str, Any]] = {}
    for sub, ov_dir in sorted(overrides.items()):
        ov_rows = _load_single_summary(
            ov_dir,
            roster_map=roster_map,
            roster_digest=roster_digest,
        )
        matched = {r["config_id"]: r for r in ov_rows if r["subprobe"] == sub}
        expected_cids = {
            cid for cid, entry in roster_map.items() if entry["subprobe"] == sub
        }
        if set(matched) != expected_cids:
            missing = sorted(expected_cids - set(matched))
            raise ValueError(
                f"Subprobe override {sub!r} at {ov_dir} is missing entries {missing[:5]}"
            )
        override_by_cid.update(matched)

    merged: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    for row in primary_rows:
        cid = row["config_id"]
        seen_cids.add(cid)
        if cid in override_by_cid:
            merged.append(override_by_cid[cid])
        else:
            merged.append(row)
    for cid, row in override_by_cid.items():
        if cid not in seen_cids:
            merged.append(row)
    return merged


def load_freeze(freeze_path: str | Path) -> dict[str, Any]:
    """Read and validate a ``freeze.json`` custody record."""
    fp = Path(freeze_path)
    if not fp.is_file():
        raise SplitGuardError(
            f"Freeze record does not exist at {fp}; held-out rows are locked until freeze"
        )
    try:
        doc = read_json(fp)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SplitGuardError(f"Invalid freeze record at {fp}: {exc}") from exc
    if doc.get("schema") != FREEZE_SCHEMA:
        raise SplitGuardError(
            f"Invalid freeze record schema {doc.get('schema')!r} at {fp}; "
            f"expected {FREEZE_SCHEMA!r}"
        )
    prof_sha = doc.get("profile_sha256")
    if not isinstance(prof_sha, str) or len(prof_sha) != 64:
        raise SplitGuardError(f"Freeze record at {fp} is missing valid 'profile_sha256'")
    return doc


def rows(
    run_dir: str | Path,
    split: str,
    freeze_path: str | Path | None = None,
    *,
    roster_path: str | Path | None = None,
    mixed_run_dir: str | Path | None = None,
    subprobe_run_dirs: Mapping[str, str | Path] | None = None,
) -> list[dict[str, Any]]:
    """Return summary rows for ``split`` ('calibration' or 'held_out').

    Accessing ``held_out`` requires an explicit, valid ``freeze_path`` pointing
    to an existing ``freeze.json`` file; otherwise ``SplitGuardError`` is raised.
    """
    if split not in ("calibration", "held_out"):
        raise ValueError(f"Invalid split {split!r}; expected 'calibration' or 'held_out'")
    if split == "held_out":
        if freeze_path is None:
            raise SplitGuardError(
                "Held-out split requested without an explicit freeze.json path"
            )
        load_freeze(freeze_path)

    all_rows = load_summary(
        run_dir,
        roster_path=roster_path,
        mixed_run_dir=mixed_run_dir,
        subprobe_run_dirs=subprobe_run_dirs,
    )
    return [row for row in all_rows if row["split"] == split]


def assert_calibration(row: Mapping[str, Any]) -> None:
    """Assert that a probe row belongs to the ``calibration`` split."""
    if not isinstance(row, Mapping):
        raise SplitGuardError(f"Expected mapping for probe row, got {type(row).__name__}")
    split_val = row.get("split")
    role_val = row.get("role")
    if split_val is None and role_val is None:
        raise SplitGuardError(
            f"Probe row {row.get('config_id')!r} lacks split/role metadata"
        )
    if split_val is not None and split_val != "calibration":
        raise SplitGuardError(
            f"Non-calibration row {row.get('config_id')!r} (split={split_val!r}) reached fit"
        )
    if role_val is not None and role_val != "calibration":
        raise SplitGuardError(
            f"Non-calibration row {row.get('config_id')!r} (role={role_val!r}) reached fit"
        )
    cid = row.get("config_id")
    if isinstance(cid, str) and ROSTER_PATH.is_file():
        roster_map, _ = load_roster(ROSTER_PATH)
        if cid in roster_map and roster_map[cid]["role"] != "calibration":
            raise SplitGuardError(
                f"Roster entry {cid!r} is {roster_map[cid]['role']!r}, not 'calibration'"
            )


def predict(
    plan: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    engine_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run ``model.sm120.predict.predict_plan`` on a plan dict and profile dict."""
    return predict_plan(plan, profile, engine_path=engine_path)


_T = TypeVar("_T")
_U = TypeVar("_U")


def resolve_jobs(jobs: int | None = None) -> int:
    """Resolve worker pool size (None or 0 selects min(48, cpu_count))."""
    if jobs is None or jobs == 0:
        return min(48, max(1, os.cpu_count() or 1))
    if type(jobs) is not int or jobs < 0:
        raise ValueError(f"Expected non-negative integer for jobs, got {jobs!r}")
    return jobs


def map_ordered(
    fn: Callable[[_T], _U],
    items: Iterable[_T],
    *,
    jobs: int | None = None,
) -> list[_U]:
    """Apply ``fn`` across ``items`` using a thread pool while preserving exact input order."""
    item_list = list(items)
    if not item_list:
        return []
    workers = min(resolve_jobs(jobs), len(item_list))
    if workers <= 1:
        return [fn(item) for item in item_list]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, item_list))


def compare(
    row: Mapping[str, Any],
    metric: str,
    unit: str,
    measured: float,
    mad: float,
    predicted: float,
) -> dict[str, Any]:
    """Build a standardized comparison record with signed relative error."""
    meas_f = float(measured)
    mad_f = float(mad)
    pred_f = float(predicted)
    if not (math.isfinite(meas_f) and math.isfinite(mad_f) and math.isfinite(pred_f)):
        raise ValueError(
            f"Non-finite value in comparison for {row.get('config_id')!r}: "
            f"measured={measured!r}, mad={mad!r}, predicted={predicted!r}"
        )
    if meas_f == 0.0:
        raise ValueError(
            f"Cannot compute relative error with measured=0 for {row.get('config_id')!r}"
        )
    residual = pred_f - meas_f
    signed_rel = residual / meas_f
    abs_rel = abs(signed_rel)
    return {
        "config_id": row["config_id"],
        "probe": row.get("probe"),
        "subprobe": row.get("subprobe"),
        "role": row.get("role", row.get("split")),
        "metric": metric,
        "unit": unit,
        "measured": meas_f,
        "mad": mad_f,
        "predicted": pred_f,
        "residual": residual,
        "signed_rel_error": signed_rel,
        "abs_rel_error": abs_rel,
        "signed_error_pct": 100.0 * signed_rel,
        "abs_error_pct": 100.0 * abs_rel,
    }


def mape(records: Iterable[Mapping[str, Any]]) -> float:
    """Return Mean Absolute Percentage Error (percentage points, e.g. 5.0 for 5%)."""
    items = list(records)
    if not items:
        raise ValueError("Cannot compute MAPE over an empty sequence of records")
    total_abs_rel = 0.0
    for rec in items:
        if "abs_rel_error" in rec:
            total_abs_rel += abs(float(rec["abs_rel_error"]))
        elif "signed_rel_error" in rec:
            total_abs_rel += abs(float(rec["signed_rel_error"]))
        else:
            raise KeyError("Comparison record missing 'signed_rel_error' / 'abs_rel_error'")
    return 100.0 * total_abs_rel / len(items)


def max_abs_error_pct(records: Iterable[Mapping[str, Any]]) -> float:
    """Return maximum absolute percentage error (percentage points) over records."""
    items = list(records)
    if not items:
        raise ValueError("Cannot compute max error over an empty sequence of records")
    return max(100.0 * abs(float(r["signed_rel_error"])) for r in items)


def worst_record(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the record with the largest absolute relative error."""
    items = list(records)
    if not items:
        raise ValueError("Cannot find worst record in an empty sequence")
    return dict(max(items, key=lambda r: abs(float(r["signed_rel_error"]))))


def _assumption(value: Any, unit: str) -> dict[str, Any]:
    return {"value": value, "unit": unit, "source": "assumption", "evidence": ""}


def base_profile(admission_profile_path: str | Path) -> dict[str, Any]:
    """Build an ``andante.sm120.profile.v3`` skeleton from an admission profile.

    Admission-rule entries keep their values and provenance (``device_attribute``,
    ``fit``, or ``assumption``) from ``admission_profile_path``. Every compute
    service entry and memory entry starts with ``source='assumption'`` and empty
    ``evidence`` until fitted.
    """
    adm = read_json(admission_profile_path)
    schema = adm.get("schema")
    if schema not in (
        "andante.sm120.profile.v1",
        "andante.sm120.profile.v2",
        PROFILE_SCHEMA,
    ):
        raise ValueError(
            f"Unsupported admission profile schema {schema!r} in {admission_profile_path}"
        )

    profile: dict[str, Any] = {"schema": PROFILE_SCHEMA}
    for key in sorted(ADMISSION_ENTRY_NAMES):
        if key not in adm:
            raise ValueError(
                f"Admission profile {admission_profile_path} is missing entry {key!r}"
            )
        entry = adm[key]
        profile[key] = {
            "value": entry["value"],
            "unit": entry["unit"],
            "source": entry["source"],
            "evidence": entry["evidence"],
        }

    # Unfitted compute service entries -> assumption.
    profile["core_mhz"] = _assumption(int(adm.get("core_mhz", {}).get("value", 2550)), "MHz")
    profile["barriers_per_cta"] = _assumption(
        int(adm.get("barriers_per_cta", {}).get("value", 16)), "count"
    )
    profile["grid_launch_cycles"] = _assumption(0, "cycles")
    profile["cta_launch_cycles"] = _assumption(0, "cycles")
    profile["cta_dispatch_q16"] = _assumption(65536, "q16_cycles")
    profile["issue_per_partition"] = _assumption(1, "count")
    profile["barrier_release_cycles"] = _assumption(0, "cycles")
    profile["barrier_cycles_per_warp"] = _assumption(0, "cycles")
    profile["graph_launch_cycles"] = _assumption(0, "cycles")
    profile["arbitration"] = _assumption("oldest", "policy")
    profile["units"] = _assumption(
        {name: dict(spec) for name, spec in DEFAULT_UNIT_SPECS.items()},
        "table",
    )

    # Unfitted memory entries (memory.md) -> assumptions.
    profile["l2_mhz"] = _assumption(2500, "MHz")
    profile["dram_mhz"] = _assumption(14000, "MHz")
    profile["l2_partitions"] = _assumption(128, "count")
    profile["l2_sets"] = _assumption(256, "count")
    profile["l2_ways"] = _assumption(24, "count")
    profile["l2_mshrs"] = _assumption(32, "count")
    profile["l2_merge_limit"] = _assumption(32, "count")
    profile["l2_lookup_queue"] = _assumption(8, "count")
    profile["l2_hash"] = _assumption("xor7", "policy")
    profile["dram_channels"] = _assumption(16, "count")
    profile["rop_cycles"] = _assumption(10, "cycles")
    profile["return_cycles"] = _assumption(10, "cycles")
    profile["dram_latency_q16"] = _assumption(200 * 65536, "q16_cycles")
    profile["dram_service_q16"] = _assumption(2 * 65536, "q16_cycles")
    profile["sm_sector_q16"] = _assumption(65536 // 4, "q16_cycles")
    profile["sm_line_q16"] = _assumption(0, "q16_cycles")
    profile["sm_queue_sectors"] = _assumption(32, "count")
    profile["l2_writeback_entries"] = _assumption(32, "count")
    profile["dram_banks"] = _assumption(16, "count")
    profile["dram_row_bytes"] = _assumption(2048, "bytes")
    profile["dram_row_miss_q16"] = _assumption(0, "q16_cycles")
    profile["dram_row_window"] = _assumption(0, "count")

    validate_profile(profile)
    return profile

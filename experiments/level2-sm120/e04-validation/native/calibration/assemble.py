"""Assemble an SM120 board profile v3, check the calibration gate, and write freeze.json.

Merges:
1. Base skeleton + preserved admission rules from ``common.base_profile(...)``.
2. Compute/launch/barrier fit fragment from ``fit_compute.py``.
3. Memory fit fragment from ``fit_memory.py`` (``common.FIT_SCHEMA``).

Validates the assembled profile via ``model.sm120.ir.profile.validate_profile``,
evaluates all supported calibration probes on the SM120 C++ engine against the
assembled profile, enforces the calibration freeze gate from ``PROTOCOL.md``
(overall MAPE <= 10%, compute/launch/barrier subset MAPE <= 10%, and memory
subset MAPE <= 10%), records every individual residual > 20% with its implicated
mechanism in ``calibration_report.json`` and ``freeze.json``, and writes
``freeze.json`` unless ``--report-only`` is set.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Mapping

_CAL_DIR = Path(__file__).resolve().parent
if str(_CAL_DIR) not in sys.path:
    sys.path.insert(0, str(_CAL_DIR))

import common  # noqa: E402
import mirror_compute  # noqa: E402
from model.sm120.ir.profile import PROFILE_SCHEMA, validate_profile  # noqa: E402
from model.sm120.predict import ensure_engine_binary  # noqa: E402

CALIBRATION_MAPE_LIMIT_PCT = 10.0
CALIBRATION_COMPUTE_MAPE_LIMIT_PCT = 10.0
CALIBRATION_MEMORY_MAPE_LIMIT_PCT = 10.0
CALIBRATION_OUTLIER_THRESHOLD_PCT = 20.0

_SUBPROBE_MECHANISMS: dict[str, str] = {
    "l2_partition_conflict": (
        "l2_partition_conflict reads word_offsets[idx] via LDG.E.CONSTANT (L1/constant "
        "RO hit and cross-warp hit coalescing), and uniform affine mirrors omit per-set skew"
    ),
    "ptr_chase_loaded": (
        "Uniform affine burst mirrors approximate random-ring pointer chasing; L1-RO/TLB "
        "or per-bank DRAM scheduling effects are not separately parameterized"
    ),
    "dirty_evict_contrast": (
        "L2 clean vs dirty eviction drainage relative to foreground reads differs from "
        "strict l2_writeback_entries FIFO scheduling"
    ),
    "store_stream": (
        "Saturated pure global stores involve write-allocate bypass and DRAM write-to-read "
        "turnaround not separately parameterized in memory.md"
    ),
    "stride_perm": (
        "Sub-sector/same-line strided loads interact with SM/TEX packing and 64-bit integer "
        "address div/mod overhead beyond scalar sm_sector_q16 + sm_line_q16"
    ),
    "copy_geometry": (
        "Coupled global read+write streams combine read-miss allocation, dirty eviction "
        "backpressure, and DRAM read/write turnaround beyond dram_row_window"
    ),
    "copy_kernel": (
        "Coupled global read+write streams combine read-miss allocation, dirty eviction "
        "backpressure, and DRAM read/write turnaround beyond dram_row_window"
    ),
    "read_stream": (
        "High-concurrency L2/DRAM read streams interact with bank-group refresh or per-SM "
        "outstanding request queuing"
    ),
    "l2_mshr_merge": (
        "Multi-warp same-sector vs distinct-sector MSHR merge arbitration"
    ),
    "barrier_release": (
        "Multi-warp barrier release staging across partition arrivals"
    ),
    "grid_graph": (
        "Host/CUDA event quantization and multi-grid stream launch overlap"
    ),
    "cta_dispatch": (
        "CUDA event quantization and per-wave CTA startup stagger"
    ),
    "dep_latency": (
        "Instruction forwarding or loop-control issue overlap not resolved by scalar unit latency"
    ),
    "indep_throughput": (
        "Instruction dual-issue or partition scheduler pairing not resolved by scalar unit interval"
    ),
    "mixed_pairs": (
        "Cross-unit operand-collector / dual-issue or reconvergence interaction"
    ),
}


def _implicated_mechanism(rec: Mapping[str, Any]) -> str:
    sub = str(rec.get("subprobe", ""))
    if sub in _SUBPROBE_MECHANISMS:
        return _SUBPROBE_MECHANISMS[sub]
    return f"Unmodeled hardware mechanism in {rec.get('probe')}:{sub}"

MIRROR_FIT_SOURCE_FILES = (
    "common.py",
    "mirror_compute.py",
    "fit_compute.py",
    "mirror_memory.py",
    "fit_memory.py",
    "assemble.py",
    "evaluate.py",
)


def _try_import_mirror_memory() -> Any | None:
    try:
        import mirror_memory  # type: ignore[import-not-found]
    except ImportError:
        return None
    return mirror_memory


def _deep_copy_json(obj: Any) -> Any:
    return json.loads(json.dumps(obj))


def _merge_evidence(existing: str, extra: str) -> str:
    parts = [p.strip() for p in (existing, extra) if p and p.strip()]
    dedup: list[str] = []
    for p in parts:
        if p not in dedup:
            dedup.append(p)
    return "; ".join(dedup)


def _apply_fit_fragment(profile: dict[str, Any], fragment: Mapping[str, Any]) -> None:
    entries = fragment.get("entries")
    if not isinstance(entries, Mapping):
        raise ValueError("Fit fragment must contain an 'entries' object")

    for name, raw_entry in entries.items():
        if not isinstance(raw_entry, Mapping):
            raise ValueError(f"Fit entry {name!r} must be a JSON object")

        if name == "units":
            if not isinstance(raw_entry.get("value"), Mapping):
                raise ValueError("Fit entry 'units' must have a mapping value")
            merged_units = dict(profile["units"]["value"])
            for uname, uspec in raw_entry["value"].items():
                merged_units[uname] = dict(uspec)
            ev = _merge_evidence(
                str(profile["units"].get("evidence", "")),
                str(raw_entry.get("evidence", "")),
            )
            src = str(raw_entry.get("source", "fit"))
            if src != "assumption" and not ev:
                raise ValueError("Non-assumption 'units' entry requires non-empty evidence")
            profile["units"] = {
                "value": merged_units,
                "unit": "table",
                "source": src,
                "evidence": ev,
            }
            continue

        if name.startswith("units."):
            uname = name.split(".", 1)[1]
            if not uname or not isinstance(raw_entry.get("value"), Mapping):
                raise ValueError(f"Invalid unit override entry {name!r}")
            merged_units = dict(profile["units"]["value"])
            merged_units[uname] = dict(raw_entry["value"])
            ev = _merge_evidence(
                str(profile["units"].get("evidence", "")),
                str(raw_entry.get("evidence", "")),
            )
            src = profile["units"].get("source", "assumption")
            if src == "assumption" and raw_entry.get("source") != "assumption":
                src = str(raw_entry["source"])
            profile["units"] = {
                "value": merged_units,
                "unit": "table",
                "source": src,
                "evidence": ev,
            }
            continue

        if name in common.ADMISSION_ENTRY_NAMES:
            raise ValueError(
                f"Fit fragment attempted to overwrite admission entry {name!r}; "
                "admission provenance must remain untouched"
            )
        if name not in profile or name == "schema":
            raise ValueError(f"Unknown profile entry {name!r} in fit fragment")

        profile[name] = {
            "value": _deep_copy_json(raw_entry["value"]),
            "unit": str(raw_entry["unit"]),
            "source": str(raw_entry["source"]),
            "evidence": str(raw_entry["evidence"]),
        }


def assemble_profile(
    admission_profile_path: str | Path,
    compute_fit: Mapping[str, Any],
    memory_fit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge base profile, compute fit, and optional memory fit into a validated profile.v3."""
    profile = common.base_profile(admission_profile_path)
    _apply_fit_fragment(profile, compute_fit)
    if memory_fit is not None:
        _apply_fit_fragment(profile, memory_fit)
    profile["schema"] = PROFILE_SCHEMA
    validate_profile(profile)
    return profile


def evaluate_calibration_gate(
    run_dir: str | Path,
    profile: Mapping[str, Any],
    *,
    mixed_run_dir: str | Path | None = None,
    subprobe_run_dirs: Mapping[str, str | Path] | None = None,
    include_memory: bool = True,
    engine_path: str | Path | None = None,
    jobs: int | None = None,
) -> dict[str, Any]:
    """Run the SM120 engine on all supported calibration rows and evaluate the gate."""
    cal_rows = common.rows(
        run_dir,
        "calibration",
        mixed_run_dir=mixed_run_dir,
        subprobe_run_dirs=subprobe_run_dirs,
    )
    has_mem_rows = any(r.get("probe") == "memory" for r in cal_rows)
    mirror_memory = _try_import_mirror_memory() if (include_memory and has_mem_rows) else None
    if include_memory and has_mem_rows and mirror_memory is None:
        raise common.CalibrationError(
            "Memory calibration rows present, but mirror_memory.py could not be imported"
        )

    engine_bin = ensure_engine_binary(engine_path)
    records: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    unmirrorable: list[dict[str, Any]] = []
    ok_tasks: list[tuple[dict[str, Any], dict[str, Any], Any]] = []

    for row in cal_rows:
        common.assert_calibration(row)
        probe = row.get("probe")
        if probe in ("clock", "units", "launch"):
            mirror = mirror_compute.build_compute_mirror(row, profile)
            predictor = mirror_compute.predict_mirror
        elif probe == "memory":
            if not include_memory or mirror_memory is None:
                continue
            mirror = mirror_memory.build_memory_mirror(row, profile)
            predictor = mirror_memory.predict_mirror
        else:
            raise ValueError(f"Unknown probe type {probe!r} for {row['config_id']!r}")

        status = mirror["status"]
        if status == "unsupported":
            unsupported.append(
                {
                    "config_id": row["config_id"],
                    "probe": probe,
                    "subprobe": row.get("subprobe"),
                    "unsupported_op": mirror.get("unsupported_op"),
                    "reason": mirror.get("reason"),
                }
            )
            continue
        if status == "unmirrorable":
            unmirrorable.append(
                {
                    "config_id": row["config_id"],
                    "probe": probe,
                    "subprobe": row.get("subprobe"),
                    "unsupported_op": mirror.get("unsupported_op"),
                    "reason": mirror.get("reason"),
                }
            )
            continue
        if status != "ok":
            raise ValueError(f"Unexpected mirror status {status!r} for {row['config_id']!r}")

        ok_tasks.append((row, mirror, predictor))

    def _run_one(task: tuple[dict[str, Any], dict[str, Any], Any]) -> dict[str, Any]:
        row, mirror, predictor = task
        pred_res = predictor(mirror, profile, engine_path=engine_bin)
        return common.compare(
            row,
            row["metric"],
            row["unit"],
            float(row["median"]),
            float(row["mad"]),
            float(pred_res["predicted"]),
        )

    records = common.map_ordered(_run_one, ok_tasks, jobs=jobs)

    if not records:
        raise common.CalibrationError("No supported calibration records were evaluated")

    overall_mape = common.mape(records)
    max_abs = common.max_abs_error_pct(records)
    worst = common.worst_record(records)

    compute_records = [r for r in records if r["probe"] in ("clock", "units", "launch")]
    memory_records = [r for r in records if r["probe"] == "memory"]
    compute_mape = common.mape(compute_records) if compute_records else None
    memory_mape = common.mape(memory_records) if memory_records else None

    gate_passed = overall_mape <= CALIBRATION_MAPE_LIMIT_PCT
    if compute_mape is not None:
        gate_passed = gate_passed and (compute_mape <= CALIBRATION_COMPUTE_MAPE_LIMIT_PCT)
    if memory_mape is not None:
        gate_passed = gate_passed and (memory_mape <= CALIBRATION_MEMORY_MAPE_LIMIT_PCT)
    elif include_memory and has_mem_rows:
        gate_passed = False

    def _subset_summary(recs: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not recs:
            return None
        return {
            "count": len(recs),
            "mape_pct": common.mape(recs),
            "max_abs_error_pct": common.max_abs_error_pct(recs),
            "worst_config_id": common.worst_record(recs)["config_id"],
        }

    outliers_over_20pct = [
        {
            "config_id": rec["config_id"],
            "probe": rec["probe"],
            "subprobe": rec["subprobe"],
            "measured": rec["measured"],
            "predicted": rec["predicted"],
            "signed_error_pct": rec["signed_error_pct"],
            "abs_error_pct": rec["abs_error_pct"],
            "implicated_mechanism": _implicated_mechanism(rec),
        }
        for rec in sorted(
            (r for r in records if float(r["abs_error_pct"]) > CALIBRATION_OUTLIER_THRESHOLD_PCT),
            key=lambda r: (-float(r["abs_error_pct"]), str(r["config_id"])),
        )
    ]

    by_subprobe: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        grouped.setdefault(str(rec["subprobe"]), []).append(rec)
    for sub, recs in sorted(grouped.items()):
        by_subprobe[sub] = {
            "count": len(recs),
            "mape_pct": common.mape(recs),
            "max_abs_error_pct": common.max_abs_error_pct(recs),
            "worst_config_id": common.worst_record(recs)["config_id"],
        }

    source_run_ids = sorted({str(r.get("run_id", "")) for r in cal_rows if r.get("run_id")})
    return {
        "schema": "andante.sm120.calibration-gate-report.v1",
        "source_run_ids": source_run_ids,
        "include_memory": include_memory,
        "supported_count": len(records),
        "unsupported_count": len(unsupported),
        "unmirrorable_count": len(unmirrorable),
        "overall_mape_pct": overall_mape,
        "compute_mape_pct": compute_mape,
        "memory_mape_pct": memory_mape,
        "max_abs_error_pct": max_abs,
        "worst_point": worst,
        "gate_thresholds": {
            "overall_mape_pct_max": CALIBRATION_MAPE_LIMIT_PCT,
            "compute_mape_pct_max": CALIBRATION_COMPUTE_MAPE_LIMIT_PCT,
            "memory_mape_pct_max": CALIBRATION_MEMORY_MAPE_LIMIT_PCT,
            "outlier_report_abs_pct": CALIBRATION_OUTLIER_THRESHOLD_PCT,
        },
        "gate_passed": gate_passed,
        "by_subset": {
            "compute_launch_barrier": _subset_summary(compute_records),
            "memory": _subset_summary(memory_records),
        },
        "by_subprobe": by_subprobe,
        "outlier_count_over_20pct": len(outliers_over_20pct),
        "outliers_over_20pct": outliers_over_20pct,
        "unsupported": unsupported,
        "unmirrorable": unmirrorable,
        "records": records,
    }


def _build_freeze_record(
    *,
    run_dir: Path,
    mixed_run_dir: Path | None,
    subprobe_run_dirs: Mapping[str, str | Path] | None,
    profile_path: Path,
    validated_profile_digest: str,
    compute_fit_path: Path,
    memory_fit_path: Path | None,
    gate_report: Mapping[str, Any],
    engine_path: Path,
) -> dict[str, Any]:
    sources = common.summary_sources(
        run_dir,
        mixed_run_dir=mixed_run_dir,
        subprobe_run_dirs=subprobe_run_dirs,
    )
    summary_path = sources["primary"]
    probe_summaries = {
        role: {
            "run_id": path.parent.name,
            "sha256": common.sha256_file(path),
        }
        for role, path in sorted(sources.items())
    }
    source_run_ids = sorted({info["run_id"] for info in probe_summaries.values()})

    source_hashes: dict[str, str] = {}
    for fname in MIRROR_FIT_SOURCE_FILES:
        fpath = _CAL_DIR / fname
        if fpath.is_file():
            source_hashes[fname] = common.sha256_file(fpath)

    fit_hashes: dict[str, str] = {
        "compute_fit": common.sha256_file(compute_fit_path),
    }
    if memory_fit_path is not None and memory_fit_path.is_file():
        fit_hashes["memory_fit"] = common.sha256_file(memory_fit_path)

    return {
        "schema": common.FREEZE_SCHEMA,
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": run_dir.name if run_dir.is_dir() else run_dir.parent.name,
        "source_run_ids": source_run_ids,
        "profile_sha256": validated_profile_digest,
        "profile_file_sha256": common.sha256_file(profile_path),
        "engine_sha256": common.sha256_file(engine_path),
        "roster_sha256": common.sha256_file(common.ROSTER_PATH),
        "probe_summary_sha256": common.sha256_file(summary_path),
        "probe_summaries": probe_summaries,
        "fit_fragment_sha256": fit_hashes,
        "source_sha256": source_hashes,
        "calibration_gate": {
            "passed": bool(gate_report["gate_passed"]),
            "supported_count": gate_report["supported_count"],
            "unsupported_count": gate_report["unsupported_count"],
            "unmirrorable_count": gate_report["unmirrorable_count"],
            "overall_mape_pct": gate_report["overall_mape_pct"],
            "compute_mape_pct": gate_report["compute_mape_pct"],
            "memory_mape_pct": gate_report["memory_mape_pct"],
            "max_abs_error_pct": gate_report["max_abs_error_pct"],
            "worst_config_id": gate_report["worst_point"]["config_id"],
            "outlier_count_over_20pct": gate_report["outlier_count_over_20pct"],
            "outliers_over_20pct": gate_report["outliers_over_20pct"],
        },
    }


def run_assemble(
    run_dir: str | Path,
    admission_profile_path: str | Path,
    compute_fit_path: str | Path,
    *,
    mixed_run_dir: str | Path | None = None,
    subprobe_run_dirs: Mapping[str, str | Path] | None = None,
    memory_fit_path: str | Path | None = None,
    out_dir: str | Path,
    report_only: bool = False,
    overwrite: bool = False,
    engine_path: str | Path | None = None,
    jobs: int | None = None,
) -> dict[str, Any]:
    """Assemble profile v3, verify calibration gate, and write freeze.json if passed."""
    run_p = Path(run_dir)
    mixed_p = Path(mixed_run_dir) if mixed_run_dir is not None else None
    comp_fit_p = Path(compute_fit_path)
    mem_fit_p = Path(memory_fit_path) if memory_fit_path is not None else None
    out_p = Path(out_dir)

    compute_fit = common.read_json(comp_fit_p)
    memory_fit = common.read_json(mem_fit_p) if mem_fit_p is not None else None

    if not report_only and memory_fit is None:
        raise common.CalibrationError(
            "Cannot freeze profile without --memory-fit unless --report-only is specified"
        )

    profile = assemble_profile(admission_profile_path, compute_fit, memory_fit)
    validated = validate_profile(profile)
    engine_bin = ensure_engine_binary(engine_path)

    gate_report = evaluate_calibration_gate(
        run_p,
        profile,
        mixed_run_dir=mixed_p,
        subprobe_run_dirs=subprobe_run_dirs,
        include_memory=(memory_fit is not None),
        engine_path=engine_bin,
        jobs=jobs,
    )
    sweeps = list(compute_fit.get("sweeps", []))
    if memory_fit is not None:
        sweeps.extend(list(memory_fit.get("sweeps", [])))
    gate_report["sweeps"] = sweeps

    if not report_only and not gate_report["gate_passed"]:
        comp_s = (
            f"{gate_report['compute_mape_pct']:.2f}%"
            if gate_report["compute_mape_pct"] is not None
            else "n/a"
        )
        mem_s = (
            f"{gate_report['memory_mape_pct']:.2f}%"
            if gate_report["memory_mape_pct"] is not None
            else "n/a"
        )
        raise common.CalibrationError(
            f"Calibration gate failed: overall MAPE={gate_report['overall_mape_pct']:.2f}% "
            f"(limit {CALIBRATION_MAPE_LIMIT_PCT:.1f}%), compute MAPE={comp_s} "
            f"(limit {CALIBRATION_COMPUTE_MAPE_LIMIT_PCT:.1f}%), memory MAPE={mem_s} "
            f"(limit {CALIBRATION_MEMORY_MAPE_LIMIT_PCT:.1f}%), "
            f"outliers>20%={gate_report['outlier_count_over_20pct']} "
            f"(worst={gate_report['worst_point']['config_id']}). "
            "Pass --report-only to emit profile and report without freezing."
        )

    profile_out = out_p / "profile-rtx5090.json"
    report_out = out_p / "calibration_report.json"
    common.write_json(profile_out, profile, overwrite=overwrite)
    common.write_json(report_out, gate_report, overwrite=overwrite)

    freeze_record: dict[str, Any] | None = None
    if not report_only:
        freeze_record = _build_freeze_record(
            run_dir=run_p,
            mixed_run_dir=mixed_p,
            subprobe_run_dirs=subprobe_run_dirs,
            profile_path=profile_out,
            validated_profile_digest=validated.digest,
            compute_fit_path=comp_fit_p,
            memory_fit_path=mem_fit_p,
            gate_report=gate_report,
            engine_path=engine_bin,
        )
        common.write_json(out_p / "freeze.json", freeze_record, overwrite=overwrite)

    return {
        "profile": profile,
        "profile_path": str(profile_out),
        "report": gate_report,
        "report_path": str(report_out),
        "freeze": freeze_record,
        "freeze_path": str(out_p / "freeze.json") if freeze_record is not None else None,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Primary probe results run directory")
    parser.add_argument(
        "--mixed-run-dir",
        type=Path,
        default=None,
        help="Optional replacement run directory for mixed_pairs",
    )
    parser.add_argument(
        "--admission",
        type=Path,
        required=True,
        help="Path to admission profile JSON",
    )
    parser.add_argument(
        "--compute-fit",
        type=Path,
        required=True,
        help="Path to fit_compute.json",
    )
    parser.add_argument(
        "--memory-fit",
        type=Path,
        default=None,
        help="Path to fit_memory.json (required unless --report-only)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Local directory for assembled profile, report, and freeze.json",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Write profile and calibration report without enforcing freeze gate",
    )
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting outputs")
    parser.add_argument(
        "--engine",
        type=Path,
        default=None,
        help="Optional explicit path to sm120-engine binary",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="Parallel worker threads for engine predictions (0 = auto up to 48)",
    )
    args = parser.parse_args(argv)

    res = run_assemble(
        args.run_dir,
        args.admission,
        args.compute_fit,
        mixed_run_dir=args.mixed_run_dir,
        memory_fit_path=args.memory_fit,
        out_dir=args.out_dir,
        report_only=args.report_only,
        overwrite=args.overwrite,
        engine_path=args.engine,
        jobs=args.jobs,
    )
    rep = res["report"]
    status = "FROZEN" if res["freeze"] is not None else "REPORT-ONLY (not frozen)"
    comp_s = f"{rep['compute_mape_pct']:.2f}%" if rep["compute_mape_pct"] is not None else "n/a"
    mem_s = f"{rep['memory_mape_pct']:.2f}%" if rep["memory_mape_pct"] is not None else "n/a"
    print(
        f"[{status}] supported={rep['supported_count']}, "
        f"unsupported={rep['unsupported_count']}, unmirrorable={rep['unmirrorable_count']}, "
        f"MAPE={rep['overall_mape_pct']:.2f}% (compute={comp_s}, memory={mem_s}), "
        f"outliers>20%={rep['outlier_count_over_20pct']}, "
        f"max_abs={rep['max_abs_error_pct']:.2f}% ({rep['worst_point']['config_id']})"
    )


if __name__ == "__main__":
    main()

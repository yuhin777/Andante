"""Blind held-out evaluation for frozen SM120 board profiles.

Enforces the custody flow in PROTOCOL.md:
1. Verify ``freeze.json`` and check profile, engine, roster, summary, and source digests.
2. Blind prediction: generate held-out mirror predictions using only frozen
   ``roster.json`` configurations and compiled kernel attributes (``registers``,
   ``local_bytes``), never touching measured timings, and seal SHA-256 hashes
   into ``held_out_predictions.sha256``.
3. Join once: read ``common.rows(run_dir, "held_out", freeze_path=freeze_path)``,
   verify prediction seal, join by ``config_id``, and emit per-family MAPE,
   overall MAPE, worst point, and all residuals.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Mapping

_CAL_DIR = Path(__file__).resolve().parent
if str(_CAL_DIR) not in sys.path:
    sys.path.insert(0, str(_CAL_DIR))

import common  # noqa: E402
import mirror_compute  # noqa: E402
from model.sm120.ir.profile import canonical_digest, validate_profile  # noqa: E402
from model.sm120.predict import ensure_engine_binary  # noqa: E402

_UNTIMED_COMPILED_FIELDS = ("registers", "local_bytes")


def _import_mirror_memory() -> Any:
    try:
        import mirror_memory  # type: ignore[import-not-found]
    except ImportError as exc:
        raise common.CalibrationError(
            "mirror_memory.py is required to evaluate held-out memory probes"
        ) from exc
    return mirror_memory


def _verify_freeze_custody(
    freeze: Mapping[str, Any],
    *,
    run_dir: Path,
    mixed_run_dir: Path | None,
    subprobe_run_dirs: Mapping[str, str | Path] | None,
) -> tuple[str, dict[str, Path]]:
    """Verify required roster, probe summary, and source digests against ``freeze.json``."""
    _, roster_sha = common.load_roster()
    frozen_roster_sha = freeze.get("roster_sha256")
    if not isinstance(frozen_roster_sha, str) or not frozen_roster_sha:
        raise common.SplitGuardError("Freeze record is missing required 'roster_sha256'")
    if roster_sha != frozen_roster_sha:
        raise common.SplitGuardError(
            f"Roster sha256 mismatch vs freeze.json: "
            f"actual={roster_sha}, freeze={frozen_roster_sha}"
        )

    sources = common.summary_sources(
        run_dir,
        mixed_run_dir=mixed_run_dir,
        subprobe_run_dirs=subprobe_run_dirs,
    )
    frozen_primary_sha = freeze.get("probe_summary_sha256")
    if not isinstance(frozen_primary_sha, str) or not frozen_primary_sha:
        raise common.SplitGuardError("Freeze record is missing required 'probe_summary_sha256'")
    summary_sha = common.sha256_file(sources["primary"])
    if summary_sha != frozen_primary_sha:
        raise common.SplitGuardError(
            f"Probe summary sha256 mismatch vs freeze.json: "
            f"actual={summary_sha}, freeze={frozen_primary_sha}"
        )

    frozen_summaries = freeze.get("probe_summaries")
    if not isinstance(frozen_summaries, Mapping) or not frozen_summaries:
        raise common.SplitGuardError("Freeze record is missing required 'probe_summaries'")
    if set(sources) != set(frozen_summaries):
        raise common.SplitGuardError(
            f"Probe summary source roles mismatch vs freeze.json: "
            f"actual={sorted(sources)}, freeze={sorted(frozen_summaries)}"
        )
    for role, info in frozen_summaries.items():
        if not isinstance(info, Mapping) or not isinstance(info.get("sha256"), str):
            raise common.SplitGuardError(
                f"Malformed 'probe_summaries[{role!r}]' in freeze.json"
            )
        actual_sha = common.sha256_file(sources[role])
        if actual_sha != info["sha256"]:
            raise common.SplitGuardError(
                f"Probe summary {role!r} sha256 mismatch vs freeze.json: "
                f"actual={actual_sha}, freeze={info['sha256']}"
            )

    source_hashes = freeze.get("source_sha256")
    if not isinstance(source_hashes, Mapping) or not source_hashes:
        raise common.SplitGuardError("Freeze record is missing required 'source_sha256'")
    for fname, expected_sha in source_hashes.items():
        fpath = _CAL_DIR / fname
        if not fpath.is_file():
            raise common.SplitGuardError(f"Frozen source file missing: {fpath}")
        actual_sha = common.sha256_file(fpath)
        if actual_sha != expected_sha:
            raise common.SplitGuardError(
                f"Frozen source file {fname!r} modified after freeze: "
                f"actual={actual_sha}, freeze={expected_sha}"
            )

    return roster_sha, sources


def _verify_frozen_state(
    *,
    run_dir: Path,
    mixed_run_dir: Path | None,
    subprobe_run_dirs: Mapping[str, str | Path] | None,
    profile_path: Path,
    freeze_path: Path,
    engine_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    freeze = common.load_freeze(freeze_path)
    profile = common.read_json(profile_path)
    validated = validate_profile(profile)

    if validated.digest != freeze["profile_sha256"]:
        raise common.SplitGuardError(
            f"Profile digest mismatch vs freeze.json: "
            f"profile={validated.digest}, freeze={freeze['profile_sha256']}"
        )

    frozen_engine_sha = freeze.get("engine_sha256")
    if not isinstance(frozen_engine_sha, str) or not frozen_engine_sha:
        raise common.SplitGuardError("Freeze record is missing required 'engine_sha256'")
    engine_sha = common.sha256_file(engine_path)
    if engine_sha != frozen_engine_sha:
        raise common.SplitGuardError(
            f"Engine binary sha256 mismatch vs freeze.json: "
            f"actual={engine_sha}, freeze={frozen_engine_sha}"
        )

    _verify_freeze_custody(
        freeze,
        run_dir=run_dir,
        mixed_run_dir=mixed_run_dir,
        subprobe_run_dirs=subprobe_run_dirs,
    )
    return profile, freeze


def _untimed_held_out_specs(
    run_dir: Path,
    *,
    mixed_run_dir: Path | None = None,
    subprobe_run_dirs: Mapping[str, str | Path] | None = None,
) -> list[dict[str, Any]]:
    """Build strictly untimed held-out probe specs from roster.json + compiled attrs only."""
    roster_map, roster_sha = common.load_roster()
    sources = common.summary_sources(
        run_dir,
        mixed_run_dir=mixed_run_dir,
        subprobe_run_dirs=subprobe_run_dirs,
    )

    def _extract_compiled_attrs(summary_path: Path) -> dict[str, dict[str, Any]]:
        summary_doc = common.read_json(summary_path)
        if "roster_sha256" in summary_doc and summary_doc["roster_sha256"] != roster_sha:
            raise ValueError(
                f"Summary roster_sha256 {summary_doc['roster_sha256']!r} in {summary_path} "
                f"does not match roster file digest {roster_sha!r}"
            )
        attrs_map: dict[str, dict[str, Any]] = {}
        for entry in summary_doc.get("entries", []):
            cid = entry.get("config_id")
            if isinstance(cid, str):
                attrs: dict[str, Any] = {}
                for key in _UNTIMED_COMPILED_FIELDS:
                    if key in entry:
                        attrs[key] = entry[key]
                attrs_map[cid] = attrs
        return attrs_map

    compiled_attrs = _extract_compiled_attrs(sources["primary"])
    for sub, ov_path in sorted(sources.items()):
        if sub == "primary":
            continue
        ov_attrs = _extract_compiled_attrs(ov_path)
        for cid, r_entry in roster_map.items():
            if r_entry["subprobe"] == sub and cid in ov_attrs:
                compiled_attrs[cid] = ov_attrs[cid]

    specs: list[dict[str, Any]] = []
    for cid, r_entry in roster_map.items():
        if r_entry["role"] != "held_out":
            continue
        spec = dict(r_entry)
        spec["split"] = "held_out"
        spec.update(compiled_attrs.get(cid, {}))
        specs.append(spec)
    return specs


def predict_blind(
    run_dir: str | Path,
    profile_path: str | Path,
    freeze_path: str | Path,
    *,
    mixed_run_dir: str | Path | None = None,
    subprobe_run_dirs: Mapping[str, str | Path] | None = None,
    out_dir: str | Path,
    overwrite: bool = False,
    engine_path: str | Path | None = None,
    jobs: int | None = None,
) -> dict[str, Any]:
    """Generate blind held-out predictions and seal their SHA-256 digests."""
    run_p = Path(run_dir)
    mixed_p = Path(mixed_run_dir) if mixed_run_dir is not None else None
    prof_p = Path(profile_path)
    freeze_p = Path(freeze_path)
    out_p = Path(out_dir)
    engine_bin = ensure_engine_binary(engine_path)

    profile, freeze = _verify_frozen_state(
        run_dir=run_p,
        mixed_run_dir=mixed_p,
        subprobe_run_dirs=subprobe_run_dirs,
        profile_path=prof_p,
        freeze_path=freeze_p,
        engine_path=engine_bin,
    )
    specs = _untimed_held_out_specs(
        run_p,
        mixed_run_dir=mixed_p,
        subprobe_run_dirs=subprobe_run_dirs,
    )
    has_memory = any(s["probe"] == "memory" for s in specs)
    mirror_memory = _import_mirror_memory() if has_memory else None

    prepared: list[tuple[dict[str, Any], dict[str, Any], Any]] = []
    for spec in specs:
        probe = spec["probe"]
        if probe in ("clock", "units", "launch"):
            mirror = mirror_compute.build_compute_mirror(spec, profile)
            predictor = mirror_compute.predict_mirror
        elif probe == "memory":
            assert mirror_memory is not None
            mirror = mirror_memory.build_memory_mirror(spec, profile)
            predictor = mirror_memory.predict_mirror
        else:
            raise ValueError(f"Unknown held-out probe {probe!r} for {spec['config_id']!r}")
        prepared.append((spec, mirror, predictor))

    def _run_one(item: tuple[dict[str, Any], dict[str, Any], Any]) -> dict[str, Any]:
        spec, mirror, predictor = item
        pred_res = predictor(mirror, profile, engine_path=engine_bin)
        plan_sha256s = [canonical_digest(p) for p in mirror.get("plans", [])]
        pred_sha256s = [
            canonical_digest(p) for p in pred_res.get("predictions", [])
        ]
        return {
            "config_id": spec["config_id"],
            "probe": spec["probe"],
            "subprobe": spec["subprobe"],
            "metric": spec["metric"],
            "unit": spec["unit"],
            "status": pred_res["status"],
            "reason": pred_res.get("reason"),
            "unsupported_op": pred_res.get("unsupported_op"),
            "predicted": pred_res.get("predicted"),
            "plan_sha256s": plan_sha256s,
            "prediction_sha256s": pred_sha256s,
            "runtime_s": pred_res.get("runtime_s", 0.0),
        }

    pred_entries = common.map_ordered(_run_one, prepared, jobs=jobs)

    sources = common.summary_sources(
        run_p,
        mixed_run_dir=mixed_p,
        subprobe_run_dirs=subprobe_run_dirs,
    )
    predictions_doc = {
        "schema": "andante.sm120.held-out-predictions.v1",
        "source_run_ids": sorted({p.parent.name for p in sources.values()}),
        "profile_sha256": freeze["profile_sha256"],
        "engine_sha256": freeze["engine_sha256"],
        "roster_sha256": freeze["roster_sha256"],
        "count": len(pred_entries),
        "entries": pred_entries,
    }
    pred_json_path = out_p / "held_out_predictions.json"
    common.write_json(pred_json_path, predictions_doc, overwrite=overwrite)
    pred_file_sha = common.sha256_file(pred_json_path)

    seal_path = out_p / "held_out_predictions.sha256"
    seal_lines = [f"{pred_file_sha}  {pred_json_path.name}"]
    for item in pred_entries:
        digest = canonical_digest(item)
        seal_lines.append(f"{digest}  {item['config_id']}")
    seal_mode = "w" if overwrite else "x"
    with seal_path.open(seal_mode, encoding="utf-8") as handle:
        handle.write("\n".join(seal_lines) + "\n")

    return {
        "predictions": predictions_doc,
        "predictions_path": str(pred_json_path),
        "seal_path": str(seal_path),
        "predictions_sha256": pred_file_sha,
    }


def _verify_prediction_seal(pred_json_path: Path, seal_path: Path) -> dict[str, Any]:
    if not pred_json_path.is_file():
        raise FileNotFoundError(f"Missing blind predictions file: {pred_json_path}")
    if not seal_path.is_file():
        raise FileNotFoundError(f"Missing blind prediction seal file: {seal_path}")

    actual_sha = common.sha256_file(pred_json_path)
    seal_lines = seal_path.read_text(encoding="utf-8").splitlines()
    if not seal_lines:
        raise common.SplitGuardError(f"Empty prediction seal file: {seal_path}")
    first_sha, first_name = seal_lines[0].split(None, 1)
    if first_name.strip() != pred_json_path.name or first_sha != actual_sha:
        raise common.SplitGuardError(
            f"Prediction seal mismatch for {pred_json_path}: "
            f"actual={actual_sha}, sealed={first_sha}"
        )

    doc = common.read_json(pred_json_path)
    expected_entries = doc.get("entries", [])
    sealed_entry_map: dict[str, str] = {}
    for line in seal_lines[1:]:
        h, cid = line.split(None, 1)
        sealed_entry_map[cid.strip()] = h
    for item in expected_entries:
        cid = item["config_id"]
        if cid not in sealed_entry_map or sealed_entry_map[cid] != canonical_digest(item):
            raise common.SplitGuardError(
                f"Sealed per-probe digest mismatch for {cid!r}"
            )
    return doc


def join_held_out_once(
    run_dir: str | Path,
    freeze_path: str | Path,
    *,
    mixed_run_dir: str | Path | None = None,
    subprobe_run_dirs: Mapping[str, str | Path] | None = None,
    out_dir: str | Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Verify sealed blind predictions, join with held-out measurements once, and report."""
    run_p = Path(run_dir)
    mixed_p = Path(mixed_run_dir) if mixed_run_dir is not None else None
    freeze_p = Path(freeze_path)
    out_p = Path(out_dir)

    pred_json_path = out_p / "held_out_predictions.json"
    seal_path = out_p / "held_out_predictions.sha256"
    predictions_doc = _verify_prediction_seal(pred_json_path, seal_path)

    eval_json_path = out_p / "held_out_evaluation.json"
    if eval_json_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing single-join evaluation without --overwrite: "
            f"{eval_json_path}"
        )

    freeze = common.load_freeze(freeze_p)
    roster_sha, _ = _verify_freeze_custody(
        freeze,
        run_dir=run_p,
        mixed_run_dir=mixed_p,
        subprobe_run_dirs=subprobe_run_dirs,
    )
    if predictions_doc.get("profile_sha256") != freeze["profile_sha256"]:
        raise common.SplitGuardError(
            f"Prediction profile_sha256 mismatch vs freeze.json: "
            f"pred={predictions_doc.get('profile_sha256')!r}, freeze={freeze['profile_sha256']!r}"
        )
    if predictions_doc.get("roster_sha256") != freeze["roster_sha256"]:
        raise common.SplitGuardError(
            f"Prediction roster_sha256 mismatch vs freeze.json: "
            f"pred={predictions_doc.get('roster_sha256')!r}, freeze={freeze['roster_sha256']!r}"
        )
    if predictions_doc.get("roster_sha256") != roster_sha:
        raise common.SplitGuardError(
            f"Prediction roster_sha256 mismatch vs roster.json: "
            f"pred={predictions_doc.get('roster_sha256')!r}, actual={roster_sha!r}"
        )
    frozen_engine_sha = freeze.get("engine_sha256")
    if not isinstance(frozen_engine_sha, str) or not frozen_engine_sha:
        raise common.SplitGuardError("Freeze record is missing required 'engine_sha256'")
    if predictions_doc.get("engine_sha256") != frozen_engine_sha:
        raise common.SplitGuardError(
            f"Prediction engine_sha256 mismatch vs freeze.json: "
            f"pred={predictions_doc.get('engine_sha256')!r}, freeze={frozen_engine_sha!r}"
        )

    held_out_rows = common.rows(
        run_p,
        "held_out",
        freeze_path=freeze_p,
        mixed_run_dir=mixed_p,
        subprobe_run_dirs=subprobe_run_dirs,
    )
    preds_by_id = {e["config_id"]: e for e in predictions_doc["entries"]}
    rows_by_id = {r["config_id"]: r for r in held_out_rows}
    if set(preds_by_id) != set(rows_by_id):
        missing_preds = sorted(set(rows_by_id) - set(preds_by_id))
        extra_preds = sorted(set(preds_by_id) - set(rows_by_id))
        raise common.CalibrationError(
            f"Held-out config_id mismatch: missing_preds={missing_preds[:5]}, "
            f"extra_preds={extra_preds[:5]}"
        )

    records: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for row in held_out_rows:
        pred_entry = preds_by_id[row["config_id"]]
        if pred_entry["status"] != "ok":
            skipped.append(
                {
                    "config_id": row["config_id"],
                    "probe": row["probe"],
                    "subprobe": row["subprobe"],
                    "status": pred_entry["status"],
                    "unsupported_op": pred_entry.get("unsupported_op"),
                    "reason": pred_entry.get("reason"),
                }
            )
            continue
        rec = common.compare(
            row,
            row["metric"],
            row["unit"],
            float(row["median"]),
            float(row["mad"]),
            float(pred_entry["predicted"]),
        )
        records.append(rec)

    if not records:
        raise common.CalibrationError("No supported held-out predictions to evaluate")

    by_family: dict[str, dict[str, Any]] = {}
    fam_groups: dict[str, list[dict[str, Any]]] = {}
    by_probe: dict[str, dict[str, Any]] = {}
    probe_groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        fam_groups.setdefault(str(rec["subprobe"]), []).append(rec)
        probe_groups.setdefault(str(rec["probe"]), []).append(rec)

    for fam, recs in sorted(fam_groups.items()):
        by_family[fam] = {
            "count": len(recs),
            "mape_pct": common.mape(recs),
            "max_abs_error_pct": common.max_abs_error_pct(recs),
            "worst_config_id": common.worst_record(recs)["config_id"],
        }
    for pr, recs in sorted(probe_groups.items()):
        by_probe[pr] = {
            "count": len(recs),
            "mape_pct": common.mape(recs),
            "max_abs_error_pct": common.max_abs_error_pct(recs),
            "worst_config_id": common.worst_record(recs)["config_id"],
        }

    eval_doc = {
        "schema": "andante.sm120.held-out-evaluation.v1",
        "source_run_ids": sorted({str(r.get("run_id", "")) for r in held_out_rows if r.get("run_id")}),
        "predictions_sha256": common.sha256_file(pred_json_path),
        "profile_sha256": predictions_doc["profile_sha256"],
        "supported_count": len(records),
        "skipped_count": len(skipped),
        "overall_mape_pct": common.mape(records),
        "max_abs_error_pct": common.max_abs_error_pct(records),
        "worst_point": common.worst_record(records),
        "by_probe": by_probe,
        "by_family": by_family,
        "skipped": skipped,
        "records": records,
    }
    common.write_json(eval_json_path, eval_doc, overwrite=overwrite)

    csv_path = out_p / "held_out_evaluation.csv"
    csv_mode = "w" if overwrite else "x"
    with csv_path.open(csv_mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "config_id",
                "probe",
                "subprobe",
                "role",
                "metric",
                "unit",
                "measured",
                "mad",
                "predicted",
                "residual",
                "signed_rel_error",
                "signed_error_pct",
                "abs_error_pct",
            ],
        )
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec[k] for k in writer.fieldnames})

    return eval_doc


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
        "--profile",
        type=Path,
        required=True,
        help="Path to frozen profile-rtx5090.json",
    )
    parser.add_argument(
        "--freeze",
        type=Path,
        required=True,
        help="Explicit path to freeze.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for held-out predictions, seals, and evaluation",
    )
    parser.add_argument("--predict-only", action="store_true", help="Only predict blind and seal hashes")
    parser.add_argument("--join-only", action="store_true", help="Only verify seal and join once")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting outputs")
    parser.add_argument("--engine", type=Path, default=None, help="Optional sm120-engine binary")
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="Parallel worker threads for blind engine predictions (0 = auto up to 48)",
    )
    args = parser.parse_args(argv)

    if args.predict_only and args.join_only:
        raise ValueError("Cannot pass both --predict-only and --join-only")

    if not args.join_only:
        pred_res = predict_blind(
            args.run_dir,
            args.profile,
            args.freeze,
            mixed_run_dir=args.mixed_run_dir,
            out_dir=args.out_dir,
            overwrite=args.overwrite,
            engine_path=args.engine,
            jobs=args.jobs,
        )
        print(
            f"Sealed {pred_res['predictions']['count']} blind predictions -> "
            f"{pred_res['seal_path']} (sha256={pred_res['predictions_sha256']})"
        )

    if not args.predict_only:
        ev = join_held_out_once(
            args.run_dir,
            args.freeze,
            mixed_run_dir=args.mixed_run_dir,
            out_dir=args.out_dir,
            overwrite=args.overwrite,
        )
        print(
            f"Held-out evaluation: supported={ev['supported_count']}, skipped={ev['skipped_count']}, "
            f"overall MAPE={ev['overall_mape_pct']:.2f}%, "
            f"max abs error={ev['max_abs_error_pct']:.2f}% ({ev['worst_point']['config_id']})"
        )
        for fam, info in ev["by_family"].items():
            print(
                f"  {fam:22s}: n={info['count']:2d} MAPE={info['mape_pct']:6.2f}% "
                f"max={info['max_abs_error_pct']:7.2f}% ({info['worst_config_id']})"
            )


if __name__ == "__main__":
    main()

"""Stage 2 SM120 CSA consumer evaluation, locality-control, and scoring driver.

Pure Python 3.10+ stdlib CLI that compiles untimed CSA consumer inputs (either
archived prefix captures or validated ``andante.sm120.capture.v1`` bundles) into
``andante.sm120.plan.v4`` schedules, runs sealed ``sm120-engine`` predictions
against an explicit board profile, generates fixed-useful-bytes locality
controls, and scores sealed predictions against external reference timings.

This tracked driver contains no hardcoded measured timings, empirical ratios,
or run IDs; all inputs, profiles, reference files, and output directories are
provided via CLI flags.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import random
import re
import resource
from statistics import median
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.sm120.frontend.csa import check_csa  # noqa: E402
from model.sm120.frontend.csa_schedule import (  # noqa: E402
    CSAConsumerConfig,
    build_csa_consumer_plan,
    validate_csa_bundle_geometry,
)
from model.sm120.ir.bundle import CaptureError, read_bundle  # noqa: E402
from model.sm120.ir.plan import validate_plan  # noqa: E402
from model.sm120.predict import PREDICTION_SCHEMA, ensure_engine_binary, predict_plan  # noqa: E402

EVAL_SUMMARY_SCHEMA = "andante.sm120.stage2-csa-eval.v1"
LOCALITY_SUMMARY_SCHEMA = "andante.sm120.stage2-csa-locality.v1"
SCORE_SCHEMA = "andante.sm120.stage2-csa-score.v1"


def _pick_int32_code() -> str:
    for code in ("i", "l"):
        if array.array(code).itemsize == 4:
            return code
    raise RuntimeError("Host Python array module lacks a signed 4-byte integer typecode")


_INT32_CODE = _pick_int32_code()
_Q_FILENAME_RE = re.compile(r"^q(\d+)\.json$")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Unsupported non-finite JSON constant {token!r}")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)


def _write_json(path: Path, payload: Any, *, overwrite: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if overwrite:
        path.write_text(text, encoding="utf-8")
    else:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)


def _peak_rss_mib() -> dict[str, float]:
    """Return peak RSS in MiB for the Python process and its child engine processes."""
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    scale = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    self_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
    child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / scale
    return {
        "self_mib": round(self_rss, 3),
        "children_mib": round(child_rss, 3),
    }


def _parse_rows_csv(raw: str | None, max_rows: int) -> list[int]:
    if raw is None:
        return [max_rows]
    rows: list[int] = []
    seen: set[int] = set()
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        val = int(tok)
        if val < 1 or val > max_rows:
            raise ValueError(f"Requested prefix rows={val} out of valid range [1, {max_rows}]")
        if val not in seen:
            seen.add(val)
            rows.append(val)
    if not rows:
        raise ValueError("--rows did not specify any positive row counts")
    return rows


def _read_archived_i32(
    archive_dir: Path,
    tensors_meta: Mapping[str, Any],
    name: str,
) -> tuple[array.array, tuple[int, ...]]:
    if name not in tensors_meta:
        raise ValueError(f"Archived manifest missing required tensor {name!r}")
    meta = tensors_meta[name]
    dtype = str(meta.get("dtype", ""))
    if dtype not in ("int32", "torch.int32"):
        raise ValueError(f"Archived tensor {name!r} has unsupported dtype {dtype!r}; expected int32")
    shape = tuple(int(d) for d in meta["shape"])
    rel_file = str(meta.get("file", f"{name}.bin"))
    path = archive_dir / rel_file
    if not path.is_file():
        raise FileNotFoundError(f"Missing archived binary file for {name!r}: {path}")
    raw = path.read_bytes()
    expected_bytes = math.prod(shape) * 4
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Archived tensor {name!r} byte length {len(raw)} does not match shape {list(shape)} "
            f"({expected_bytes} bytes)"
        )
    if "bytes" in meta and int(meta["bytes"]) != len(raw):
        raise ValueError(
            f"Archived tensor {name!r} byte length {len(raw)} does not match manifest bytes "
            f"{meta['bytes']}"
        )
    if "sha256" in meta:
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != meta["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for archived tensor {name!r}: expected {meta['sha256']}, "
                f"got {actual_sha}"
            )
    arr = array.array(_INT32_CODE)
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr, shape


def _infer_archived_pool_pages(
    archive_dir: Path,
    tensors_meta: Mapping[str, Any],
    pool_name: str,
    table_name: str,
    slots_arr: array.array,
    config: CSAConsumerConfig,
) -> int:
    if pool_name in tensors_meta:
        pool_shape = tensors_meta[pool_name].get("shape")
        if (
            not isinstance(pool_shape, list)
            or len(pool_shape) != 4
            or any(type(d) is not int or d < 1 for d in pool_shape)
        ):
            raise ValueError(
                f"Archived tensor {pool_name!r} has invalid 4D pool shape {pool_shape!r}; "
                f"expected [pages, 1, {config.page_tokens}, {config.slot_bytes + config.scale_bytes}]"
            )
        pages, dim1, p_tok, p_stride = pool_shape
        expected_stride = config.slot_bytes + config.scale_bytes
        if dim1 != 1 or p_tok != config.page_tokens or p_stride != expected_stride:
            raise ValueError(
                f"Archived tensor {pool_name!r} shape {pool_shape} does not match config "
                f"[pages, 1, {config.page_tokens}, {expected_stride}]"
            )
        return pages

    max_page = -1
    if table_name in tensors_meta:
        table_arr, _ = _read_archived_i32(archive_dir, tensors_meta, table_name)
        if len(table_arr) > 0:
            t_max = max(table_arr)
            if t_max > max_page:
                max_page = t_max
    if len(slots_arr) > 0:
        s_max = max(slots_arr)
        if s_max >= 0:
            s_page = s_max // config.page_tokens
            if s_page > max_page:
                max_page = s_page
    return max(1, max_page + 1)


def _prepare_out_dir(out_dir: Path, *, overwrite: bool) -> None:
    if out_dir.exists() and not overwrite:
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory already exists and is non-empty: {out_dir} "
                "(pass --overwrite to allow writing into an existing directory)"
            )
    out_dir.mkdir(parents=True, exist_ok=True)


def _run_prefix_case(
    *,
    local_slots: array.array,
    extra_slots: array.array,
    lens: array.array,
    counts: array.array,
    num_rows: int,
    window: int,
    top_k: int,
    pool_main_pages: int,
    pool_extra_pages: int,
    capacity_rows: int | None,
    config: CSAConsumerConfig,
    profile_path: Path,
    engine_bin: Path,
    out_dir: Path,
    case_name: str,
    keep_plans: bool,
    overwrite: bool,
    extra_labels: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile one CSA consumer prefix plan, run sealed prediction, and record metrics."""
    pred_path = out_dir / "predictions" / f"{case_name}.json"

    def _compile_and_predict(work_dir: Path) -> tuple[dict[str, Any], float, float]:
        t0 = time.perf_counter()
        plan = build_csa_consumer_plan(
            local_slots=local_slots,
            extra_slots=extra_slots,
            lens=lens,
            counts=counts,
            num_rows=num_rows,
            window=window,
            top_k=top_k,
            pool_main_pages=pool_main_pages,
            pool_extra_pages=pool_extra_pages,
            out_arrays_dir=work_dir,
            arrays_subdir="arrays",
            capacity_rows=capacity_rows,
            config=config,
            labels=extra_labels,
        )
        validate_plan(plan, arrays_dir=work_dir)
        if keep_plans:
            _write_json(work_dir / "plan.json", plan, overwrite=overwrite)
        t1 = time.perf_counter()
        pred = predict_plan(
            plan,
            profile_path,
            engine_path=engine_bin,
            arrays_dir=work_dir,
        )
        t2 = time.perf_counter()
        return pred, t1 - t0, t2 - t1

    if keep_plans:
        plan_dir = out_dir / "plans" / case_name
        plan_dir.mkdir(parents=True, exist_ok=True)
        pred, compile_s, predict_s = _compile_and_predict(plan_dir)
    else:
        with TemporaryDirectory(prefix=f"andante_csa_{case_name}_") as tmp:
            pred, compile_s, predict_s = _compile_and_predict(Path(tmp))

    _write_json(pred_path, pred, overwrite=overwrite)
    tmpl = pred["templates"][0]
    return {
        "case": case_name,
        "rows": num_rows,
        "capacity_rows": num_rows if capacity_rows is None else capacity_rows,
        "ctas": config.replicate_h * num_rows,
        "prediction_file": str(pred_path.relative_to(out_dir)),
        "plan_sha256": pred["plan_sha256"],
        "profile_sha256": pred["profile_sha256"],
        "lowered_sha256": pred["lowered_sha256"],
        "engine_sha256": pred["engine_sha256"],
        "cycles": pred["cycles"],
        "microseconds": pred["microseconds"],
        "occupancy": tmpl["occupancy"],
        "limit": tmpl["limit"],
        "peak_resident_ctas": pred["peak_resident_ctas"],
        "stalls": tmpl["stalls"],
        "memory": pred["memory"],
        "compile_seconds": round(compile_s, 6),
        "predict_seconds": round(predict_s, 6),
        "total_seconds": round(compile_s + predict_s, 6),
        "peak_rss": _peak_rss_mib(),
    }


def _cmd_predict_archived(args: argparse.Namespace) -> int:
    archive_dir: Path = args.archive_dir
    manifest_path = archive_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing archived manifest.json in {archive_dir}")
    manifest = _load_json(manifest_path)
    tensors_meta = manifest.get("tensors")
    if not isinstance(tensors_meta, dict):
        raise ValueError(f"Archived manifest {manifest_path} missing 'tensors' object")

    config = CSAConsumerConfig(
        page_tokens=args.page_tokens,
        graph_launch=bool(args.graph_launch),
    )

    local_all, local_shape = _read_archived_i32(archive_dir, tensors_meta, "local")
    extra_all, extra_shape = _read_archived_i32(archive_dir, tensors_meta, "extra")
    lens_all, lens_shape = _read_archived_i32(archive_dir, tensors_meta, "lens")
    counts_all, counts_shape = _read_archived_i32(archive_dir, tensors_meta, "counts")

    if len(local_shape) != 2 or len(extra_shape) != 2 or len(lens_shape) != 1 or len(counts_shape) != 1:
        raise ValueError(
            f"Unexpected archived shapes: local={local_shape}, extra={extra_shape}, "
            f"lens={lens_shape}, counts={counts_shape}"
        )
    available_rows, window = local_shape
    if extra_shape[0] != available_rows or lens_shape[0] != available_rows or counts_shape[0] != available_rows:
        raise ValueError("Inconsistent row counts across archived local/extra/lens/counts arrays")
    top_k = extra_shape[1]

    pool_main_pages = _infer_archived_pool_pages(
        archive_dir, tensors_meta, "pool_main", "table_main", local_all, config
    )
    pool_extra_pages = _infer_archived_pool_pages(
        archive_dir, tensors_meta, "pool_extra", "table_extra", extra_all, config
    )

    row_list = _parse_rows_csv(args.rows, available_rows)
    max_req_rows = max(row_list)
    if args.capacity_rows is not None:
        if args.capacity_rows < 1 or args.capacity_rows < max_req_rows:
            raise ValueError(
                f"--capacity-rows ({args.capacity_rows}) must be >= 1 and >= max requested rows "
                f"({max_req_rows})"
            )
        capacity_rows = args.capacity_rows
    else:
        manifest_shape = manifest.get("shape", {})
        if not isinstance(manifest_shape, dict):
            raise ValueError("Expected an archived shape object")
        default_cap = int(manifest_shape.get("capacity_rows", manifest_shape.get("rows", available_rows)))
        if "capacity_rows" in manifest_shape and default_cap < available_rows:
            raise ValueError("Archived allocation cannot hold the populated rows")
        capacity_rows = max(default_cap, max_req_rows)

    _prepare_out_dir(args.out_dir, overwrite=args.overwrite)
    engine_bin = ensure_engine_binary(args.engine)

    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    for r in row_list:
        rec = _run_prefix_case(
            local_slots=local_all if r == available_rows else local_all[: r * window],
            extra_slots=extra_all if r == available_rows else extra_all[: r * top_k],
            lens=lens_all if r == available_rows else lens_all[:r],
            counts=counts_all if r == available_rows else counts_all[:r],
            num_rows=r,
            window=window,
            top_k=top_k,
            pool_main_pages=pool_main_pages,
            pool_extra_pages=pool_extra_pages,
            capacity_rows=capacity_rows,
            config=config,
            profile_path=args.profile,
            engine_bin=engine_bin,
            out_dir=args.out_dir,
            case_name=f"q{r}",
            keep_plans=args.keep_plans,
            overwrite=args.overwrite,
            extra_labels={"source_kind": "archived_capture"},
        )
        results.append(rec)

    summary = {
        "schema": EVAL_SUMMARY_SCHEMA,
        "mode": "predict-archived",
        "source_dir": str(archive_dir),
        "profile_path": str(args.profile),
        "graph_launch": config.graph_launch,
        "window": window,
        "top_k": top_k,
        "page_tokens": config.page_tokens,
        "pool_main_pages": pool_main_pages,
        "pool_extra_pages": pool_extra_pages,
        "available_rows": available_rows,
        "wall_seconds": round(time.perf_counter() - t_start, 6),
        "peak_rss": _peak_rss_mib(),
        "cases": results,
    }
    _write_json(args.out_dir / "summary.json", summary, overwrite=args.overwrite)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_predict_bundle(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    bundle = read_bundle(args.bundle)
    if bundle.workload != "csa":
        raise CaptureError(f"Expected CSA capture bundle, got workload {bundle.workload!r}")
    if not args.no_validate_bundle:
        check_csa(bundle)

    layout = bundle.layout
    if "page_tokens" not in layout:
        raise CaptureError("CSA bundle layout missing required key 'page_tokens'")
    raw_page_tokens = layout["page_tokens"]
    if type(raw_page_tokens) is not int or raw_page_tokens < 1:
        raise CaptureError(
            f"CSA bundle layout.page_tokens must be a positive int, got {raw_page_tokens!r}"
        )
    config = CSAConsumerConfig(
        page_tokens=raw_page_tokens,
        graph_launch=bool(args.graph_launch),
    )
    total_rows, _page_tokens, window, top_k = validate_csa_bundle_geometry(bundle, config)
    row_list = _parse_rows_csv(args.rows, total_rows)
    if args.capacity_rows is not None:
        max_req_rows = max(row_list)
        if args.capacity_rows < 1 or args.capacity_rows < max_req_rows:
            raise ValueError(
                f"--capacity-rows ({args.capacity_rows}) must be >= 1 and >= max requested rows "
                f"({max_req_rows})"
            )

    table_main = bundle.array("table_main")
    table_extra = bundle.array("table_extra")
    local_all = bundle.array("local")
    extra_all = bundle.array("extra")
    lens_all = bundle.array("lens")
    counts_all = bundle.array("counts")

    local_max = max(local_all) if len(local_all) else -1
    extra_max = max(extra_all) if len(extra_all) else -1
    max_main_page = max(
        max(table_main) if len(table_main) else -1,
        local_max // config.page_tokens if local_max >= 0 else -1,
    )
    max_extra_page = max(
        max(table_extra) if len(table_extra) else -1,
        extra_max // config.page_tokens if extra_max >= 0 else -1,
    )
    pool_main_pages = max(1, max_main_page + 1)
    pool_extra_pages = max(1, max_extra_page + 1)

    _prepare_out_dir(args.out_dir, overwrite=args.overwrite)
    engine_bin = ensure_engine_binary(args.engine)

    results: list[dict[str, Any]] = []
    for r in row_list:
        eff_cap = args.capacity_rows if args.capacity_rows is not None else r
        if eff_cap < r:
            raise ValueError(f"--capacity-rows ({eff_cap}) must be >= requested rows ({r})")
        rec = _run_prefix_case(
            local_slots=local_all if r == total_rows else local_all[: r * window],
            extra_slots=extra_all if r == total_rows else extra_all[: r * top_k],
            lens=lens_all if r == total_rows else lens_all[:r],
            counts=counts_all if r == total_rows else counts_all[:r],
            num_rows=r,
            window=window,
            top_k=top_k,
            pool_main_pages=pool_main_pages,
            pool_extra_pages=pool_extra_pages,
            capacity_rows=eff_cap,
            config=config,
            profile_path=args.profile,
            engine_bin=engine_bin,
            out_dir=args.out_dir,
            case_name=f"q{r}",
            keep_plans=args.keep_plans,
            overwrite=args.overwrite,
            extra_labels={
                "source_kind": "capture_v1_bundle",
                "bundle_manifest_sha256": bundle.manifest_sha256,
                "bundle_endpoint": bundle.endpoint,
            },
        )
        results.append(rec)

    summary = {
        "schema": EVAL_SUMMARY_SCHEMA,
        "mode": "predict-bundle",
        "bundle_dir": str(args.bundle),
        "bundle_manifest_sha256": bundle.manifest_sha256,
        "bundle_endpoint": bundle.endpoint,
        "profile_path": str(args.profile),
        "graph_launch": config.graph_launch,
        "window": window,
        "top_k": top_k,
        "page_tokens": config.page_tokens,
        "pool_main_pages": pool_main_pages,
        "pool_extra_pages": pool_extra_pages,
        "bundle_total_rows": total_rows,
        "wall_seconds": round(time.perf_counter() - t_start, 6),
        "peak_rss": _peak_rss_mib(),
        "cases": results,
    }
    _write_json(args.out_dir / "summary.json", summary, overwrite=args.overwrite)
    print(json.dumps(summary, indent=2))
    return 0


def build_locality_control_slots(
    *,
    num_rows: int,
    width: int,
    page_tokens: int,
    seed: int,
) -> tuple[int, dict[str, array.array]]:
    """Construct page-aligned fixed-useful-bytes slot layouts for 4 locality controls.

    All four controls (``shared``, ``contiguous``, ``permuted``, ``disjoint``)
    share identical pool page counts, identical per-token intra-page offsets,
    identical ``useful_bytes``, and identical ``load_sectors`` / ``store_sectors``.
    """
    if num_rows < 2:
        raise ValueError(f"locality-controls requires num_rows >= 2, got {num_rows}")
    if width < 1 or page_tokens < 1:
        raise ValueError(f"width ({width}) and page_tokens ({page_tokens}) must be positive")

    pages_per_row = (width + page_tokens - 1) // page_tokens
    active_pages = num_rows * pages_per_row
    stride = 2
    pool_pages = active_pages * stride

    rng = random.Random(seed)
    perm_pages = list(range(active_pages))
    rng.shuffle(perm_pages)

    def _expand_pages(row_page_fn: Any) -> array.array:
        out = array.array(_INT32_CODE)
        for r in range(num_rows):
            row_pages = [row_page_fn(r, p) for p in range(pages_per_row)]
            for col in range(width):
                p_idx, off = divmod(col, page_tokens)
                out.append(row_pages[p_idx] * page_tokens + off)
        return out

    controls = {
        "shared": _expand_pages(lambda _r, p: p),
        "contiguous": _expand_pages(lambda r, p: r * pages_per_row + p),
        "permuted": _expand_pages(lambda r, p: perm_pages[r * pages_per_row + p]),
        "disjoint": _expand_pages(lambda r, p: (p * num_rows + r) * stride),
    }
    return pool_pages, controls


def _cmd_locality_controls(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    num_rows = args.rows
    window = args.window
    top_k = args.top_k
    config = CSAConsumerConfig(
        page_tokens=args.page_tokens,
        graph_launch=bool(args.graph_launch),
    )

    pool_main_pages, main_controls = build_locality_control_slots(
        num_rows=num_rows,
        width=window,
        page_tokens=config.page_tokens,
        seed=args.seed,
    )
    pool_extra_pages, extra_controls = build_locality_control_slots(
        num_rows=num_rows,
        width=top_k,
        page_tokens=config.page_tokens,
        seed=args.seed + 1,
    )
    lens = array.array(_INT32_CODE, [window] * num_rows)
    counts = array.array(_INT32_CODE, [top_k] * num_rows)

    _prepare_out_dir(args.out_dir, overwrite=args.overwrite)
    engine_bin = ensure_engine_binary(args.engine)

    order = ("shared", "contiguous", "permuted", "disjoint")
    results: dict[str, dict[str, Any]] = {}
    for name in order:
        results[name] = _run_prefix_case(
            local_slots=main_controls[name],
            extra_slots=extra_controls[name],
            lens=lens,
            counts=counts,
            num_rows=num_rows,
            window=window,
            top_k=top_k,
            pool_main_pages=pool_main_pages,
            pool_extra_pages=pool_extra_pages,
            capacity_rows=num_rows,
            config=config,
            profile_path=args.profile,
            engine_bin=engine_bin,
            out_dir=args.out_dir,
            case_name=name,
            keep_plans=args.keep_plans,
            overwrite=args.overwrite,
            extra_labels={"source_kind": "locality_control", "control": name, "seed": args.seed},
        )

    useful_values = {results[name]["memory"]["useful_bytes"] for name in order}
    if len(useful_values) != 1:
        raise RuntimeError(
            f"Fixed-useful-bytes invariant violated across locality controls: {useful_values}"
        )
    load_sectors_values = {results[name]["memory"]["load_sectors"] for name in order}
    store_sectors_values = {results[name]["memory"]["store_sectors"] for name in order}

    base_us = results["contiguous"]["microseconds"]
    comparison = {
        name: {
            "cycles": results[name]["cycles"],
            "microseconds": results[name]["microseconds"],
            "ratio_vs_contiguous": (
                round(results[name]["microseconds"] / base_us, 6) if base_us > 0 else None
            ),
            "useful_bytes": results[name]["memory"]["useful_bytes"],
            "load_sectors": results[name]["memory"]["load_sectors"],
            "store_sectors": results[name]["memory"]["store_sectors"],
            "l2_hits": results[name]["memory"]["l2_hits"],
            "l2_merges": results[name]["memory"]["l2_merges"],
            "l2_misses": results[name]["memory"]["l2_misses"],
            "dram_read_sectors": results[name]["memory"]["dram_read_sectors"],
            "dram_write_sectors": results[name]["memory"]["dram_write_sectors"],
        }
        for name in order
    }

    report = {
        "schema": LOCALITY_SUMMARY_SCHEMA,
        "profile_path": str(args.profile),
        "graph_launch": config.graph_launch,
        "rows": num_rows,
        "window": window,
        "top_k": top_k,
        "page_tokens": config.page_tokens,
        "pool_main_pages": pool_main_pages,
        "pool_extra_pages": pool_extra_pages,
        "seed": args.seed,
        "useful_bytes_identical": True,
        "load_sectors_identical": len(load_sectors_values) == 1,
        "store_sectors_identical": len(store_sectors_values) == 1,
        "wall_seconds": round(time.perf_counter() - t_start, 6),
        "peak_rss": _peak_rss_mib(),
        "comparison": comparison,
        "cases": [results[name] for name in order],
    }
    _write_json(args.out_dir / "locality_controls.json", report, overwrite=args.overwrite)
    print(json.dumps(report, indent=2))
    return 0


_REF_TIMING_KEYS = ("measured_us", "hardware_us", "reference_us", "microseconds", "us")


def _require_pos_finite_float(value: Any, label: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"Expected positive finite number for {label}, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Expected positive finite number for {label}, got {value!r}")
    return val


def _extract_timing_us(value: Any, label: str) -> float:
    if isinstance(value, Mapping):
        for key in _REF_TIMING_KEYS:
            if key in value:
                return _require_pos_finite_float(value[key], f"{label}.{key}")
        raise ValueError(
            f"{label} missing timing key; expected one of {list(_REF_TIMING_KEYS)}"
        )
    return _require_pos_finite_float(value, label)


def _load_predictions_map(path: Path) -> dict[int, dict[str, Any]]:
    """Load row-keyed sealed predictions from a summary.json or directory."""
    if path.is_file():
        doc = _load_json(path)
        if not isinstance(doc, dict) or not isinstance(doc.get("cases"), list):
            raise ValueError(f"Unsupported predictions summary format in {path}")
        preds: dict[int, dict[str, Any]] = {}
        for idx, item in enumerate(doc["cases"]):
            if not isinstance(item, dict) or "rows" not in item:
                raise ValueError(f"Invalid prediction case at {path} cases[{idx}]")
            raw_r = item["rows"]
            if type(raw_r) is not int or raw_r < 1:
                raise ValueError(f"Invalid positive int 'rows' at {path} cases[{idx}]: {raw_r!r}")
            if raw_r in preds:
                raise ValueError(
                    f"Duplicate prediction entry for rows={raw_r} in {path}"
                )
            us = _require_pos_finite_float(
                item.get("microseconds"), f"{path} cases[{idx}].microseconds"
            )
            cycles = item.get("cycles")
            if type(cycles) is not int or cycles < 0:
                raise ValueError(f"Invalid 'cycles' at {path} cases[{idx}]: {cycles!r}")
            preds[raw_r] = {
                "microseconds": us,
                "cycles": cycles,
                "plan_sha256": item.get("plan_sha256"),
                "lowered_sha256": item.get("lowered_sha256"),
            }
        if not preds:
            raise ValueError(f"Predictions summary {path} contains no cases")
        return preds

    if path.is_dir():
        summary_file = path / "summary.json"
        if summary_file.is_file():
            return _load_predictions_map(summary_file)
        scan_dir = path / "predictions" if (path / "predictions").is_dir() else path
        preds = {}
        for entry in sorted(scan_dir.iterdir(), key=lambda p: p.name):
            match = _Q_FILENAME_RE.match(entry.name)
            if match and entry.is_file():
                doc = _load_json(entry)
                if not isinstance(doc, dict) or doc.get("schema") != PREDICTION_SCHEMA:
                    raise ValueError(f"Expected {PREDICTION_SCHEMA} in {entry}")
                r = int(match.group(1))
                if r < 1:
                    raise ValueError(f"Invalid row count {r} from filename {entry.name}")
                if r in preds:
                    raise ValueError(f"Duplicate prediction file for rows={r} in {scan_dir}")
                us = _require_pos_finite_float(
                    doc.get("microseconds"), f"{entry}.microseconds"
                )
                cycles = doc.get("cycles")
                if type(cycles) is not int or cycles < 0:
                    raise ValueError(f"Invalid 'cycles' in {entry}: {cycles!r}")
                preds[r] = {
                    "microseconds": us,
                    "cycles": cycles,
                    "plan_sha256": doc.get("plan_sha256"),
                    "lowered_sha256": doc.get("lowered_sha256"),
                }
        if not preds:
            raise ValueError(f"No summary.json or q<N>.json prediction files found in {path}")
        return preds

    raise FileNotFoundError(f"Predictions path does not exist: {path}")


def _load_reference_timings_us(path: Path) -> dict[int, float]:
    """Load external reference timings (microseconds) from JSON or alternating-block JSONL."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty reference timings file: {path}")

    # Try standard JSON document first, unless the text is a single-line JSONL record.
    try:
        doc = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError:
        doc = None

    if isinstance(doc, dict) and "cases" not in doc and "rows" in doc and (
        "ns" in doc or "us" in doc
    ):
        # Single-line JSONL block record (e.g. {"rows": 1, "block": 1, "ns": [...]}).
        doc = None

    if isinstance(doc, dict):
        if isinstance(doc.get("cases"), list):
            out: dict[int, float] = {}
            for idx, entry in enumerate(doc["cases"]):
                if not isinstance(entry, dict) or "rows" not in entry:
                    raise ValueError(f"Invalid reference case at {path} cases[{idx}]")
                raw_r = entry["rows"]
                if type(raw_r) is not int or raw_r < 1:
                    raise ValueError(
                        f"Invalid positive int 'rows' at {path} cases[{idx}]: {raw_r!r}"
                    )
                if raw_r in out:
                    raise ValueError(f"Duplicate reference row {raw_r} in {path}")
                out[raw_r] = _extract_timing_us(entry, f"{path} cases[{idx}] (rows={raw_r})")
            if not out:
                raise ValueError(f"Reference cases list is empty in {path}")
            return out

        mapping = doc.get("timings_us") if isinstance(doc.get("timings_us"), dict) else doc
        out = {}
        for k, v in mapping.items():
            key_s = str(k)
            if key_s.startswith("q") and key_s[1:].isdigit():
                r = int(key_s[1:])
            elif key_s.isdigit():
                r = int(key_s)
            else:
                continue
            if r < 1:
                raise ValueError(f"Reference row key {k!r} must be >= 1 in {path}")
            if r in out:
                raise ValueError(
                    f"Duplicate reference row {r} (colliding key {k!r}) in {path}"
                )
            out[r] = _extract_timing_us(v, f"{path}[{k!r}]")
        if out:
            return out
        raise ValueError(f"Could not extract row timings from JSON object in {path}")

    # Fall back to JSONL alternating-block format: {"rows": N, "block": B, "ns": [...]}
    by_rows: dict[int, list[float]] = {}
    seen_blocks: set[tuple[int, int]] = set()
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line, parse_constant=_reject_json_constant)
        if not isinstance(item, dict) or "rows" not in item:
            raise ValueError(f"Invalid JSONL reference record at {path}:{line_no}")
        raw_r = item["rows"]
        if type(raw_r) is not int or raw_r < 1:
            raise ValueError(
                f"Invalid positive int 'rows' at {path}:{line_no}: {raw_r!r}"
            )
        if "block" in item:
            raw_blk = item["block"]
            if type(raw_blk) is not int:
                raise ValueError(f"Invalid int 'block' at {path}:{line_no}: {raw_blk!r}")
            key = (raw_r, raw_blk)
            if key in seen_blocks:
                raise ValueError(
                    f"Duplicate JSONL block {raw_blk} for rows={raw_r} at {path}:{line_no}"
                )
            seen_blocks.add(key)
        if "ns" in item:
            raw_ns = item["ns"]
            if not isinstance(raw_ns, list) or not raw_ns:
                raise ValueError(f"Expected non-empty 'ns' list at {path}:{line_no}")
            samples: list[float] = []
            for s_idx, sample in enumerate(raw_ns):
                samples.append(
                    _require_pos_finite_float(sample, f"{path}:{line_no}.ns[{s_idx}]")
                )
            val_us = float(median(samples)) / 1000.0
        elif "us" in item:
            val_us = _require_pos_finite_float(item["us"], f"{path}:{line_no}.us")
        else:
            raise ValueError(f"Missing 'ns' or 'us' in JSONL record at {path}:{line_no}")
        by_rows.setdefault(raw_r, []).append(val_us)

    if not by_rows:
        raise ValueError(f"No reference records parsed from {path}")
    return {r: float(median(vals)) for r, vals in by_rows.items()}


def score_predictions(
    *,
    predictions_by_row: Mapping[int, Mapping[str, Any]],
    reference_us_by_row: Mapping[int, float],
    pairs: list[tuple[int, int]] | None = None,
    time_limit_pct: float = 10.0,
    ratio_limit_pct: float = 5.0,
) -> dict[str, Any]:
    """Compute signed residuals, relative errors, and wave ratio errors against reference timings."""
    if type(time_limit_pct) is bool or not math.isfinite(time_limit_pct) or time_limit_pct < 0.0:
        raise ValueError(f"time_limit_pct must be finite and non-negative, got {time_limit_pct!r}")
    if type(ratio_limit_pct) is bool or not math.isfinite(ratio_limit_pct) or ratio_limit_pct < 0.0:
        raise ValueError(f"ratio_limit_pct must be finite and non-negative, got {ratio_limit_pct!r}")

    pred_us_map: dict[int, float] = {}
    for r, entry in predictions_by_row.items():
        if not isinstance(entry, Mapping) or "microseconds" not in entry:
            raise ValueError(f"Prediction entry for rows={r} missing 'microseconds'")
        pred_us_map[r] = _require_pos_finite_float(
            entry["microseconds"], f"predictions[{r}].microseconds"
        )
    ref_us_map: dict[int, float] = {}
    for r, raw_ref in reference_us_by_row.items():
        ref_us_map[r] = _require_pos_finite_float(raw_ref, f"reference[{r}]")

    common_rows = sorted(set(pred_us_map) & set(ref_us_map))
    missing_prediction_rows = sorted(set(ref_us_map) - set(pred_us_map))
    extra_prediction_rows = sorted(set(pred_us_map) - set(ref_us_map))
    if not common_rows:
        raise ValueError("No overlapping row counts between predictions and reference timings")

    case_rows: list[dict[str, Any]] = []
    for r in common_rows:
        pred_us = pred_us_map[r]
        ref_us = ref_us_map[r]
        residual_us = pred_us - ref_us
        rel_err_pct = 100.0 * residual_us / ref_us
        abs_err_pct = abs(rel_err_pct)
        case_rows.append(
            {
                "rows": r,
                "predicted_us": pred_us,
                "reference_us": ref_us,
                "residual_us": residual_us,
                "rel_error_pct": rel_err_pct,
                "abs_error_pct": abs_err_pct,
                "passed": abs_err_pct <= time_limit_pct,
            }
        )

    eff_pairs = (
        list(pairs)
        if pairs
        else [(common_rows[i], common_rows[i + 1]) for i in range(len(common_rows) - 1)]
    )
    pair_rows: list[dict[str, Any]] = []
    for a, b in eff_pairs:
        if a not in pred_us_map or b not in pred_us_map:
            raise ValueError(f"Pair ({a}, {b}) missing from predictions")
        if a not in ref_us_map or b not in ref_us_map:
            raise ValueError(f"Pair ({a}, {b}) missing from reference timings")
        pred_ratio = pred_us_map[b] / pred_us_map[a]
        ref_ratio = ref_us_map[b] / ref_us_map[a]
        ratio_err_pct = 100.0 * (pred_ratio - ref_ratio) / ref_ratio
        abs_ratio_err_pct = abs(ratio_err_pct)
        pair_rows.append(
            {
                "pair": [a, b],
                "predicted_ratio": pred_ratio,
                "reference_ratio": ref_ratio,
                "ratio_error_pct": ratio_err_pct,
                "abs_ratio_error_pct": abs_ratio_err_pct,
                "passed": abs_ratio_err_pct <= ratio_limit_pct,
            }
        )

    max_time_err = max(c["abs_error_pct"] for c in case_rows)
    mape_pct = sum(c["abs_error_pct"] for c in case_rows) / len(case_rows)
    max_ratio_err = max((p["abs_ratio_error_pct"] for p in pair_rows), default=0.0)
    overall_passed = (
        not missing_prediction_rows
        and all(c["passed"] for c in case_rows)
        and all(p["passed"] for p in pair_rows)
    )

    return {
        "schema": SCORE_SCHEMA,
        "gates": {
            "time_limit_pct": time_limit_pct,
            "ratio_limit_pct": ratio_limit_pct,
        },
        "overall_passed": overall_passed,
        "missing_prediction_rows": missing_prediction_rows,
        "extra_prediction_rows": extra_prediction_rows,
        "mape_pct": mape_pct,
        "max_abs_time_error_pct": max_time_err,
        "max_abs_ratio_error_pct": max_ratio_err,
        "cases": case_rows,
        "pairs": pair_rows,
    }


def _cmd_score(args: argparse.Namespace) -> int:
    preds = _load_predictions_map(args.predictions)
    refs = _load_reference_timings_us(args.reference)
    pairs = [(int(a), int(b)) for a, b in args.pair] if args.pair else None
    report = score_predictions(
        predictions_by_row=preds,
        reference_us_by_row=refs,
        pairs=pairs,
        time_limit_pct=args.time_limit_pct,
        ratio_limit_pct=args.ratio_limit_pct,
    )
    report["predictions_path"] = str(args.predictions)
    report["reference_path"] = str(args.reference)

    if args.out is not None:
        _write_json(args.out, report, overwrite=args.overwrite)
    print(json.dumps(report, indent=2))
    if args.require_pass and not report["overall_passed"]:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval_stage2_csa.py",
        description="Stage 2 SM120 CSA consumer prediction, locality control, and scoring runner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_arch = sub.add_parser(
        "predict-archived",
        help="Compile and predict prefix launches from an archived CSA capture directory.",
    )
    p_arch.add_argument("--archive-dir", type=Path, required=True, help="Archived capture directory containing manifest.json and .bin arrays.")
    p_arch.add_argument("--profile", type=Path, required=True, help="SM120 board profile JSON (andante.sm120.profile.v3).")
    p_arch.add_argument("--rows", type=str, default=None, help="Comma-separated prefix row counts (e.g. 1,84,86). Defaults to all archived rows.")
    p_arch.add_argument("--capacity-rows", type=int, default=None, help="Buffer row capacity (defaults to shape.capacity_rows, shape.rows or archived count).")
    p_arch.add_argument("--page-tokens", type=int, default=64, help="KV tokens per physical page (default: 64).")
    p_arch.add_argument("--graph-launch", action="store_true", help="Set interval.graph_launch=true.")
    p_arch.add_argument("--engine", type=Path, default=None, help="Optional path to sm120-engine binary.")
    p_arch.add_argument("--keep-plans", action="store_true", help="Persist compiled plan.json and binary arrays under --out-dir/plans/.")
    p_arch.add_argument("--out-dir", type=Path, required=True, help="Output directory for sealed predictions and summary.json.")
    p_arch.add_argument("--overwrite", action="store_true", help="Allow overwriting existing files in --out-dir.")
    p_arch.set_defaults(func=_cmd_predict_archived)

    p_bun = sub.add_parser(
        "predict-bundle",
        help="Compile and predict prefix or full launches from an andante.sm120.capture.v1 CSA bundle.",
    )
    p_bun.add_argument("--bundle", type=Path, required=True, help="CSA capture.v1 bundle directory.")
    p_bun.add_argument("--profile", type=Path, required=True, help="SM120 board profile JSON (andante.sm120.profile.v3).")
    p_bun.add_argument("--rows", type=str, default=None, help="Comma-separated prefix row counts (e.g. 82,84,85,86,88,170). Defaults to full bundle rows.")
    p_bun.add_argument("--capacity-rows", type=int, default=None, help="Optional buffer row capacity (>= requested rows).")
    p_bun.add_argument("--no-validate-bundle", action="store_true", help="Skip check_csa value checks (read_bundle manifest/digest checks still run).")
    p_bun.add_argument("--graph-launch", action="store_true", help="Set interval.graph_launch=true.")
    p_bun.add_argument("--engine", type=Path, default=None, help="Optional path to sm120-engine binary.")
    p_bun.add_argument("--keep-plans", action="store_true", help="Persist compiled plan.json and binary arrays under --out-dir/plans/.")
    p_bun.add_argument("--out-dir", type=Path, required=True, help="Output directory for sealed predictions and summary.json.")
    p_bun.add_argument("--overwrite", action="store_true", help="Allow overwriting existing files in --out-dir.")
    p_bun.set_defaults(func=_cmd_predict_bundle)

    p_loc = sub.add_parser(
        "locality-controls",
        help="Run deterministic fixed-useful-bytes locality controls (shared, contiguous, permuted, disjoint).",
    )
    p_loc.add_argument("--profile", type=Path, required=True, help="SM120 board profile JSON (andante.sm120.profile.v3).")
    p_loc.add_argument("--rows", type=int, default=86, help="Number of query rows (>= 2, default: 86).")
    p_loc.add_argument("--window", type=int, default=128, help="Local raw-token window per row (default: 128).")
    p_loc.add_argument("--top-k", type=int, default=512, help="Compressed extra tokens per row (default: 512).")
    p_loc.add_argument("--page-tokens", type=int, default=64, help="KV tokens per physical page (default: 64).")
    p_loc.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for permuted layout (default: 42).")
    p_loc.add_argument("--graph-launch", action="store_true", help="Set interval.graph_launch=true.")
    p_loc.add_argument("--engine", type=Path, default=None, help="Optional path to sm120-engine binary.")
    p_loc.add_argument("--keep-plans", action="store_true", help="Persist compiled plan.json and binary arrays under --out-dir/plans/.")
    p_loc.add_argument("--out-dir", type=Path, required=True, help="Output directory for sealed predictions and locality_controls.json.")
    p_loc.add_argument("--overwrite", action="store_true", help="Allow overwriting existing files in --out-dir.")
    p_loc.set_defaults(func=_cmd_locality_controls)

    p_score = sub.add_parser(
        "score",
        help="Score sealed predictions against an external reference timings JSON/JSONL file.",
    )
    p_score.add_argument("--predictions", type=Path, required=True, help="Predictions summary.json or directory containing sealed q<N>.json files.")
    p_score.add_argument("--reference", type=Path, required=True, help="External reference timings JSON or alternating-block JSONL file.")
    p_score.add_argument("--pair", nargs=2, type=int, action="append", default=None, metavar=("ROWS_A", "ROWS_B"), help="Row-count pair for wave ratio comparison (repeatable).")
    p_score.add_argument("--time-limit-pct", type=float, default=10.0, help="Per-case absolute relative error gate in percent (default: 10.0).")
    p_score.add_argument("--ratio-limit-pct", type=float, default=5.0, help="Paired wave-ratio absolute relative error gate in percent (default: 5.0).")
    p_score.add_argument("--out", type=Path, default=None, help="Optional JSON path to write the score report.")
    p_score.add_argument("--overwrite", action="store_true", help="Allow overwriting --out if it already exists.")
    p_score.add_argument("--require-pass", action="store_true", help="Exit with code 1 if any time or wave-ratio gate fails.")
    p_score.set_defaults(func=_cmd_score)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

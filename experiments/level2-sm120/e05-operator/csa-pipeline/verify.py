#!/usr/bin/env python3
"""Verify CSA operator run outputs (`ids.bin`, optional `phys_map.bin`, `out.bin`) against `FIXTURE_DIR/`.

Checks:
  1. Exact `uint32` winner ID match across all `[Q, 512]` entries (`ref_ids.bin`).
  2. Strict causal underfill padding check (`0xffffffff` at indices >= min(512, n_visible[r])).
  3. Optional `phys_map.bin` (`[Q, 640] int32`) check against mapped compressed + local slots (`-1` padded).
  4. BF16 `out.bin` (`[Q, 64, 512] uint16`) numerical precision vs FP64/FP32 `ref_out_fp32.bin`
     (`all_finite`, batch `rel_l2`, per-row `max_row_rel_l2`, `max_abs`, `rms`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PAD_ID = 0xFFFFFFFF
WINDOW = 128


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype("<u4") << 16).view("<f4")


def f32_to_bf16_bits_rne(values: np.ndarray) -> np.ndarray:
    u32 = np.asarray(values, dtype="<f4").view("<u4")
    is_nan = (u32 & 0x7FFFFFFF) > 0x7F800000
    lsb = (u32 >> 16) & 1
    rounded = u32 + 0x7FFF + lsb
    out = np.where(is_nan, (u32 >> 16) | 0x0040, rounded >> 16)
    return out.astype("<u2")


def _resolve_run_file(run_dir: Path | None, override: Path | None, candidates: tuple[str, ...]) -> Path | None:
    if override is not None:
        return override
    if run_dir is None:
        return None
    for name in candidates:
        p = run_dir / name
        if p.is_file():
            return p
    return None


def verify_run(
    fixture_dir: Path,
    run_dir: Path | None = None,
    *,
    ids_path: Path | None = None,
    out_path: Path | None = None,
    phys_map_path: Path | None = None,
    rel_l2_tol: float = 0.01,
    max_abs_tol: float = 0.05,
    check_fixture_sha256: bool = False,
) -> dict[str, Any]:
    meta_path = fixture_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing fixture metadata: {meta_path}")
    meta = json.loads(meta_path.read_text())

    if check_fixture_sha256 and "sha256" in meta:
        for fname, exp_sha in meta["sha256"].items():
            actual_sha = sha256_file(fixture_dir / fname)
            if actual_sha != exp_sha:
                raise ValueError(f"Fixture {fname} SHA-256 mismatch: {actual_sha} != {exp_sha}")

    q_rows = int(meta["Q"])
    n_c = int(meta["N_c"])
    k_topk = int(meta["K"])
    h_q = int(meta["H_q"])
    d_qk = int(meta["D_qk"])
    kv_stride_rows = int(meta["kv_stride_rows"])

    n_visible = np.fromfile(fixture_dir / "n_visible.bin", dtype="<u4")
    local_cnt = np.fromfile(fixture_dir / "local_cnt.bin", dtype="<u4")
    ref_ids = np.fromfile(fixture_dir / "ref_ids.bin", dtype="<u4").reshape(q_rows, k_topk)
    ref_out = np.fromfile(fixture_dir / "ref_out_fp32.bin", dtype="<f4").reshape(q_rows, h_q, d_qk)

    resolved_ids = _resolve_run_file(run_dir, ids_path, ("ids.bin", "observed-ids.bin"))
    resolved_out = _resolve_run_file(run_dir, out_path, ("out.bin", "output.bf16", "output.bin"))
    resolved_phys = _resolve_run_file(run_dir, phys_map_path, ("phys_map.bin", "physical.bin"))

    if resolved_ids is None or not resolved_ids.is_file():
        raise FileNotFoundError(f"Missing ids.bin output (searched in {run_dir})")
    if resolved_out is None or not resolved_out.is_file():
        raise FileNotFoundError(f"Missing out.bin output (searched in {run_dir})")

    # --- 1. Winner ID & Underfill Padding Check ---
    exp_ids_bytes = q_rows * k_topk * 4
    actual_ids_bytes = resolved_ids.stat().st_size
    if actual_ids_bytes != exp_ids_bytes:
        raise ValueError(f"ids file size {actual_ids_bytes} != expected {exp_ids_bytes} bytes")
    actual_ids = np.fromfile(resolved_ids, dtype="<u4").reshape(q_rows, k_topk)

    ids_eq = actual_ids == ref_ids
    ids_matched = int(ids_eq.sum())
    ids_total = int(ref_ids.size)
    ids_exact_ok = ids_matched == ids_total

    valid_ids_total = 0
    valid_ids_matched = 0
    underfill_slots = 0
    underfill_matched = 0
    ascending_ok = True
    first_id_mismatch: dict[str, Any] | None = None

    for r in range(q_rows):
        nv = int(n_visible[r])
        vk = min(k_topk, nv)
        valid_ids_total += vk
        valid_ids_matched += int((actual_ids[r, :vk] == ref_ids[r, :vk]).sum())
        if vk > 0:
            row_valid = actual_ids[r, :vk]
            if not ((row_valid < nv).all() and (vk == 1 or (row_valid[1:] > row_valid[:-1]).all())):
                ascending_ok = False
        pad_n = k_topk - vk
        if pad_n > 0:
            underfill_slots += pad_n
            underfill_matched += int((actual_ids[r, vk:] == PAD_ID).sum())
        if first_id_mismatch is None and not ids_eq[r].all():
            bad_col = int(np.flatnonzero(~ids_eq[r])[0])
            first_id_mismatch = {
                "row": r,
                "index": bad_col,
                "n_visible": nv,
                "actual": int(actual_ids[r, bad_col]),
                "expected": int(ref_ids[r, bad_col]),
            }

    underfill_ok = underfill_matched == underfill_slots

    # --- 2. Optional Physical Map Check ---
    phys_report: dict[str, Any] = {"checked": False, "ok": True}
    if resolved_phys is not None and resolved_phys.is_file():
        total_slots_per_row = k_topk + WINDOW
        exp_phys_bytes = q_rows * total_slots_per_row * 4
        if resolved_phys.stat().st_size != exp_phys_bytes:
            phys_report = {
                "checked": True,
                "ok": False,
                "error": f"phys_map size {resolved_phys.stat().st_size} != expected {exp_phys_bytes}",
            }
        else:
            actual_phys = np.fromfile(resolved_phys, dtype="<i4").reshape(q_rows, total_slots_per_row)
            token_map_raw = np.fromfile(fixture_dir / "token_map.bin", dtype="<i4")
            tmap_2d = token_map_raw.reshape(q_rows, n_c) if kv_stride_rows > 0 else None
            local_map = np.fromfile(fixture_dir / "local_map.bin", dtype="<i4").reshape(q_rows, WINDOW)

            exp_comp_first = np.full((q_rows, total_slots_per_row), -1, dtype="<i4")
            exp_local_first = np.full((q_rows, total_slots_per_row), -1, dtype="<i4")
            for r in range(q_rows):
                vk = min(k_topk, int(n_visible[r]))
                vl = int(local_cnt[r])
                tmap_r = tmap_2d[r] if tmap_2d is not None else token_map_raw
                if vk > 0:
                    mapped_c = tmap_r[ref_ids[r, :vk].astype(np.int64)]
                    exp_comp_first[r, :vk] = mapped_c
                    exp_local_first[r, WINDOW : WINDOW + vk] = mapped_c
                if vl > 0:
                    exp_comp_first[r, k_topk : k_topk + vl] = local_map[r, :vl]
                    exp_local_first[r, :vl] = local_map[r, :vl]

            match_comp_first = int((actual_phys == exp_comp_first).sum())
            match_local_first = int((actual_phys == exp_local_first).sum())
            total_phys = int(actual_phys.size)
            if match_comp_first == total_phys:
                phys_report = {
                    "checked": True,
                    "ok": True,
                    "layout": "compressed_then_local",
                    "matched": match_comp_first,
                    "total": total_phys,
                }
            elif match_local_first == total_phys:
                phys_report = {
                    "checked": True,
                    "ok": True,
                    "layout": "local_then_compressed",
                    "matched": match_local_first,
                    "total": total_phys,
                }
            else:
                phys_report = {
                    "checked": True,
                    "ok": False,
                    "layout": "mismatch",
                    "matched_compressed_first": match_comp_first,
                    "matched_local_first": match_local_first,
                    "total": total_phys,
                }

    # --- 3. BF16 Attention Output Check ---
    exp_out_bytes = q_rows * h_q * d_qk * 2
    actual_out_bytes = resolved_out.stat().st_size
    if actual_out_bytes != exp_out_bytes:
        raise ValueError(f"out file size {actual_out_bytes} != expected {exp_out_bytes} bytes")

    actual_out_u16 = np.fromfile(resolved_out, dtype="<u2").reshape(q_rows, h_q, d_qk)
    actual_out_f32 = bf16_bits_to_f32(actual_out_u16)
    all_finite = bool(np.isfinite(actual_out_f32).all())

    if all_finite:
        diff = actual_out_f32.astype(np.float64) - ref_out.astype(np.float64)
        ref_f64 = ref_out.astype(np.float64)
        denom = float(np.linalg.norm(ref_f64.ravel()))
        rel_l2 = float(np.linalg.norm(diff.ravel()) / (denom if denom > 0.0 else 1.0))
        row_norms = np.linalg.norm(ref_f64.reshape(q_rows, -1), axis=1)
        row_diffs = np.linalg.norm(diff.reshape(q_rows, -1), axis=1)
        row_rel_l2 = row_diffs / np.where(row_norms > 0.0, row_norms, 1.0)
        max_row_rel_l2 = float(row_rel_l2.max())
        mean_row_rel_l2 = float(row_rel_l2.mean())
        max_abs = float(np.abs(diff).max())
        rms = float(np.sqrt(np.mean(diff * diff)))
    else:
        rel_l2 = float("inf")
        max_row_rel_l2 = float("inf")
        mean_row_rel_l2 = float("inf")
        max_abs = float("inf")
        rms = float("inf")

    ref_bf16_u16 = f32_to_bf16_bits_rne(ref_out)
    exact_bf16_matches = int((actual_out_u16 == ref_bf16_u16).sum())

    out_ok = (
        all_finite
        and (rel_l2 <= rel_l2_tol)
        and (max_row_rel_l2 <= rel_l2_tol)
        and (max_abs <= max_abs_tol)
    )
    passed = bool(ids_exact_ok and underfill_ok and ascending_ok and phys_report["ok"] and out_ok)

    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "fixture": meta["name"],
        "suite": meta["suite"],
        "split": meta["split"],
        "Q": q_rows,
        "N_c": n_c,
        "files": {
            "ids": str(resolved_ids),
            "out": str(resolved_out),
            "phys_map": str(resolved_phys) if resolved_phys is not None and resolved_phys.is_file() else None,
            "out_sha256": sha256_file(resolved_out),
            "ids_sha256": sha256_file(resolved_ids),
        },
        "ids": {
            "exact_ok": ids_exact_ok,
            "matched": ids_matched,
            "total": ids_total,
            "valid_matched": valid_ids_matched,
            "valid_total": valid_ids_total,
            "ascending_order_ok": ascending_ok,
            "underfill_padding_ok": underfill_ok,
            "underfill_padding_matched": underfill_matched,
            "underfill_padding_slots": underfill_slots,
            "first_mismatch": first_id_mismatch,
        },
        "phys_map": phys_report,
        "output": {
            "ok": out_ok,
            "all_finite": all_finite,
            "rel_l2": rel_l2,
            "max_row_rel_l2": max_row_rel_l2,
            "mean_row_rel_l2": mean_row_rel_l2,
            "max_abs": max_abs,
            "rms": rms,
            "rel_l2_tol": rel_l2_tol,
            "max_abs_tol": max_abs_tol,
            "exact_bf16_vs_rounded_oracle": exact_bf16_matches,
            "elements": int(ref_out.size),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_dir", type=Path, help="Path to FIXTURE_DIR containing meta.json and references.")
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        default=None,
        help="Run directory containing ids.bin, out.bin, and optional phys_map.bin.",
    )
    parser.add_argument("--ids", type=Path, default=None, help="Explicit path to ids.bin.")
    parser.add_argument("--out", type=Path, default=None, help="Explicit path to BF16 out.bin.")
    parser.add_argument("--phys-map", type=Path, default=None, help="Explicit path to optional phys_map.bin.")
    parser.add_argument("--rel-l2-tol", type=float, default=0.01, help="Maximum allowed relative L2 error.")
    parser.add_argument("--max-abs-tol", type=float, default=0.05, help="Maximum allowed absolute error.")
    parser.add_argument(
        "--check-fixture-sha256",
        action="store_true",
        help="Verify SHA-256 digests of all fixture binaries against meta.json.",
    )
    parser.add_argument("--json", type=Path, default=None, help="Optional path to save JSON verification report.")
    args = parser.parse_args()

    report = verify_run(
        args.fixture_dir,
        args.run_dir,
        ids_path=args.ids,
        out_path=args.out,
        phys_map_path=args.phys_map,
        rel_l2_tol=args.rel_l2_tol,
        max_abs_tol=args.max_abs_tol,
        check_fixture_sha256=args.check_fixture_sha256,
    )
    text = json.dumps(report, indent=2) + "\n"
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text)
    print(text, end="")
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()

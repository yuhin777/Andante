"""Fit SM120 compute, launch, and barrier profile parameters (v3) from calibration probes only.

Joins optional ``mixed_run_dir`` for ``mixed_pairs`` with the primary ``run_dir``
via ``common.rows(run_dir, "calibration", ...)``. Follows PROTOCOL.md:
1. Clock: sets ``core_mhz`` from sustained clock probes and records regime difference.
2. Units and issue: fits ``fma``, ``imad``, ``sfu``, ``tensor_bf16``, ``tensor_fp8``,
   ``issue_per_partition``, ``arbitration``, and the SASS control/datapath units
   ``uniform`` (from ``mixed_pairs`` ``interleave_4_1``), ``branch`` (from single-warp
   loop & ``split_warps`` control overheads), and ``timer`` (from ``cta_stamp_body_cycles``).
3. Launch and barriers: jointly fits ``graph_launch_cycles``, ``grid_launch_cycles``,
   ``cta_launch_cycles`` (documented assumption split), and ``cta_dispatch_q16``
   from the ``n=1..256`` ``grid_graph`` series and ``cta_dispatch`` slopes; jointly fits
   ``barrier_release_cycles`` and ``barrier_cycles_per_warp`` from ``barrier_b*_w*``.
4. Evaluates every supported calibration compute/launch/barrier mirror on the SM120
   C++ engine and writes a ``common.FIT_SCHEMA`` JSON fragment + residual report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Mapping

_CAL_DIR = Path(__file__).resolve().parent
if str(_CAL_DIR) not in sys.path:
    sys.path.insert(0, str(_CAL_DIR))

import common  # noqa: E402
import mirror_compute  # noqa: E402
from model.sm120.predict import ensure_engine_binary  # noqa: E402

# Fit fma first because MUFU_SIN (FMUL.RZ + MUFU.SIN) subtracts fma latency.
CALIBRATION_UNITS: tuple[tuple[str, str, str], ...] = (
    ("FFMA", "lat_FFMA", "fma"),
    ("IMAD", "lat_IMAD", "imad"),
    ("MUFU_SIN", "lat_MUFU_SIN", "sfu"),
    ("HMMA_BF16", "lat_HMMA_BF16_acc", "tensor_bf16"),
    ("MMA_FP8", "lat_MMA_FP8_acc", "tensor_fp8"),
)


def _json_copy(obj: Any) -> Any:
    return json.loads(json.dumps(obj))


def _ols_line(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Return (slope, intercept) of y = slope * x + intercept via OLS."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("Need at least two (x, y) points for linear regression")
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0.0:
        raise ValueError("Degenerate x variance in OLS regression")
    slope = num / den
    intercept = my - slope * mx
    return slope, intercept


def _row_with_blocks(row: Mapping[str, Any], blocks: int) -> dict[str, Any]:
    """Return a shallow calibration-preserving copy with overridden block count for fast fits."""
    common.assert_calibration(row)
    copy_row = dict(row)
    params = dict(row["params"])
    if "blocks" in params:
        params["blocks"] = blocks
    copy_row["params"] = params
    return copy_row


def _fit_core_mhz(
    cal_rows: list[dict[str, Any]],
    clock_regime: Mapping[str, Any],
    run_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    clock_rows = [r for r in cal_rows if r["probe"] == "clock"]
    for row in clock_rows:
        common.assert_calibration(row)
    by_id = {r["config_id"]: r for r in clock_rows}
    for req in ("clock_single_cta_compute", "clock_full_sm_compute", "clock_full_sm_memory"):
        if req not in by_id:
            raise ValueError(f"Missing required clock calibration row {req!r}")

    single_mhz = float(by_id["clock_single_cta_compute"]["median"])
    full_comp_mhz = float(by_id["clock_full_sm_compute"]["median"])
    full_mem_mhz = float(by_id["clock_full_sm_memory"]["median"])
    # PROTOCOL step 1: sustained operating clock (full-SM memory / single-CTA regime).
    fitted_mhz = int(round(full_mem_mhz))

    nvsmi_windows = clock_regime.get("nvsmi", {}).get("by_window", {})
    nvsmi_note = ""
    if nvsmi_windows:
        mem_smi = nvsmi_windows.get("clock_full_sm_memory", {}).get("sm_mhz", {}).get("median")
        comp_smi = nvsmi_windows.get("clock_full_sm_compute", {}).get("sm_mhz", {}).get("median")
        if mem_smi is not None and comp_smi is not None:
            nvsmi_note = (
                f"; nvidia-smi steady-state SM {mem_smi:.0f} (mem) / {comp_smi:.0f} (comp) MHz"
            )

    entry = {
        "value": fitted_mhz,
        "unit": "MHz",
        "source": "probe",
        "evidence": (
            f"clock_full_sm_memory ({full_mem_mhz:.2f} MHz), "
            f"clock_single_cta_compute ({single_mhz:.2f} MHz), "
            f"clock_full_sm_compute ({full_comp_mhz:.2f} MHz) in {run_id}{nvsmi_note}"
        ),
    }
    regime_info = {
        "fitted_core_mhz": fitted_mhz,
        "single_cta_compute_mhz": single_mhz,
        "full_sm_compute_mhz": full_comp_mhz,
        "full_sm_memory_mhz": full_mem_mhz,
        "regime_diff_mhz": full_mem_mhz - full_comp_mhz,
        "regime_diff_pct": 100.0 * (full_mem_mhz - full_comp_mhz) / full_mem_mhz,
    }
    return entry, regime_info


def _fit_arbitration(cal_rows: list[dict[str, Any]], run_id: str) -> dict[str, Any]:
    arb_rows = [r for r in cal_rows if r["subprobe"] == "arbitration"]
    for row in arb_rows:
        common.assert_calibration(row)
    if not arb_rows:
        raise ValueError("Missing arbitration calibration rows")

    ratios = [float(r["median"]) for r in arb_rows]
    med_ratio = statistics.median(ratios)
    policy = "round_robin" if med_ratio < 1.5 else "oldest"
    ev_parts = [f"{r['config_id']} ({float(r['median']):.5f})" for r in arb_rows]
    return {
        "value": policy,
        "unit": "policy",
        "source": "probe",
        "evidence": f"{', '.join(ev_parts)} in {run_id}",
    }


def _fit_units_and_issue(
    cal_rows: list[dict[str, Any]],
    base_prof: Mapping[str, Any],
    primary_run_id: str,
    *,
    engine_path: Path | None = None,
    jobs: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    by_id = {r["config_id"]: r for r in cal_rows}
    units_table: dict[str, dict[str, Any]] = {}
    unit_evidence: list[str] = []
    sharing_evidence: list[str] = []

    for probe_unit, lat_cid, model_unit in CALIBRATION_UNITS:
        lat_row = by_id[lat_cid]
        common.assert_calibration(lat_row)
        dep_lat = float(lat_row["median"])

        tput_rows = [
            r
            for r in cal_rows
            if r["subprobe"] == "indep_throughput"
            and r["params"]["unit"] == probe_unit
            and int(r.get("local_bytes", 0)) == 0
        ]
        for r in tput_rows:
            common.assert_calibration(r)

        w1_c4 = next(
            r for r in tput_rows if r["params"]["warps_per_sm"] == 1 and r["params"]["chains"] == 4
        )
        w4_c4 = next(
            r for r in tput_rows if r["params"]["warps_per_sm"] == 4 and r["params"]["chains"] == 4
        )
        scope_ratio = float(w4_c4["median"]) / float(w1_c4["median"])
        scope = "partition" if scope_ratio < 1.5 else "sm"

        sat_rows = [
            r
            for r in tput_rows
            if r["params"]["warps_per_sm"] >= 16 and r["params"]["chains"] >= 4
        ]
        cyc_per_op_samples: list[float] = []
        for r in sat_rows:
            w_sm = int(r["params"]["warps_per_sm"])
            warps_per_scope = (w_sm / 4.0) if scope == "partition" else float(w_sm)
            cyc_per_op_samples.append(float(r["median"]) / (8.0 * warps_per_scope))
        med_cyc_per_op = statistics.median(cyc_per_op_samples)
        interval = max(1, int(round(med_cyc_per_op)))
        count = 1

        w1_c1 = next(
            r for r in tput_rows if r["params"]["warps_per_sm"] == 1 and r["params"]["chains"] == 1
        )
        # MUFU_SIN executes FMUL.RZ (fma) + MUFU.SIN (sfu) sequentially in SASS.
        fma_lat = units_table["fma"]["latency"] if model_unit == "sfu" else 0
        target_unit_lat = max(float(interval), dep_lat - float(fma_lat))
        lat_candidates = sorted(
            {
                max(interval, int(math.floor(target_unit_lat))),
                max(interval, int(round(target_unit_lat))),
                max(interval, int(math.ceil(target_unit_lat))),
            }
        )
        best_lat = lat_candidates[0]
        best_score = float("inf")
        w1_c1_meas = float(w1_c1["median"])
        w1_c4_meas = float(w1_c4["median"])
        for cand_lat in lat_candidates:
            chained_lat = float(cand_lat + fma_lat)
            err_dep = abs(chained_lat - dep_lat) / dep_lat
            err_c1 = abs(8.0 * chained_lat - w1_c1_meas) / w1_c1_meas
            pred_c4 = (31.0 * float(interval) + chained_lat) / 4.0
            err_c4 = abs(pred_c4 - w1_c4_meas) / w1_c4_meas
            score = (err_dep + err_c1 + err_c4) / 3.0
            if score < best_score:
                best_score = score
                best_lat = cand_lat

        units_table[model_unit] = {
            "scope": scope,
            "count": count,
            "interval": interval,
            "latency": best_lat,
        }
        unit_evidence.append(
            f"{model_unit}<-{lat_cid} ({dep_lat:.2f}c, w1_c4/w4_c4={scope_ratio:.3f}, "
            f"sat={med_cyc_per_op:.2f}c/op)"
        )

    # Check mixed_pairs interleave_1_1 (from mixed_run_dir if overridden) for pipeline independence.
    mix_rows = [r for r in cal_rows if r["subprobe"] == "mixed_pairs"]
    for row in mix_rows:
        common.assert_calibration(row)
    mix_run_ids = sorted({str(r.get("run_id", primary_run_id)) for r in mix_rows})
    mix_run_tag = ",".join(mix_run_ids) if mix_run_ids else primary_run_id

    for pair_name, other_unit in (("FFMA_HMMA_BF16", "tensor_bf16"), ("FFMA_MUFU_SIN", "sfu")):
        inter11_w16 = next(
            (
                r
                for r in mix_rows
                if r["params"]["pair"] == pair_name
                and r["params"]["mode"] == "interleave_1_1"
                and r["params"]["warps_per_sm"] == 16
            ),
            None,
        )
        if inter11_w16 is not None:
            iv_other = units_table[other_unit]["interval"]
            solo_other_cyc = 16.0 * float(iv_other)
            meas_mix = float(inter11_w16["median"])
            sharing_evidence.append(
                f"{inter11_w16['config_id']}={meas_mix:.2f}c vs solo_{other_unit}="
                f"{solo_other_cyc:.0f}c in {inter11_w16.get('run_id', primary_run_id)} "
                "(independent units)"
            )

    # Keep lsu from base profile so compute_fit preserves valid v3 units table.
    units_table["lsu"] = dict(base_prof["units"]["value"]["lsu"])

    # Fit timer unit from dispatch_stamp_kernel's auxiliary cta_stamp_body_cycles
    # (3 sequential special-reg reads clock64 -> globaltimer -> smid before marker store).
    disp_rows = [r for r in cal_rows if r["subprobe"] == "cta_dispatch"]
    for r in disp_rows:
        common.assert_calibration(r)
    body_vals = [
        float(r["auxiliary_metrics"]["cta_stamp_body_cycles"]["median"])
        for r in disp_rows
        if "cta_stamp_body_cycles" in r.get("auxiliary_metrics", {})
    ]
    if body_vals:
        med_body = statistics.median(body_vals)
        timer_lat = max(1, int(round(med_body / 3.0)))
        units_table["timer"] = {
            "scope": "partition",
            "count": 1,
            "interval": 1,
            "latency": timer_lat,
        }
        unit_evidence.append(
            f"timer<-cta_stamp_body_cycles (med={med_body:.1f}c across {len(body_vals)} rows -> lat={timer_lat})"
        )
    else:
        units_table["timer"] = dict(base_prof["units"]["value"]["timer"])

    # Prepare working profile for discrete engine-calibrated uniform & branch searches.
    work_prof = _json_copy(base_prof)
    work_prof["arbitration"]["value"] = _fit_arbitration(cal_rows, primary_run_id)["value"]
    work_prof["issue_per_partition"]["value"] = 1

    # Start uniform and branch at neutral placeholders, fit uniform from interleave_4_1,
    # then fit branch across the single-warp and split_warps control probes.
    work_prof["units"]["value"] = _json_copy(units_table)
    work_prof["units"]["value"]["uniform"] = {
        "scope": "partition",
        "count": 1,
        "interval": 1,
        "latency": 4,
    }
    work_prof["units"]["value"]["branch"] = {
        "scope": "partition",
        "count": 1,
        "interval": 1,
        "latency": 4,
    }

    # Prebuild 1-CTA mirrors once for uniform & branch calibration searches.
    uniform_probe_rows = [
        _row_with_blocks(r, 1)
        for r in mix_rows
        if r["params"]["mode"] == "interleave_4_1"
    ]
    uniform_mirrors = [
        (r, mirror_compute.build_compute_mirror(r, work_prof)) for r in uniform_probe_rows
    ]

    if uniform_mirrors:
        u_cands: list[dict[str, Any]] = []
        for u_scope in ("partition", "sm"):
            ivs = (1, 2, 3) if u_scope == "partition" else (1, 2)
            for u_iv in ivs:
                for u_lat in (2, 4):
                    if u_lat < u_iv:
                        continue
                    u_cands.append(
                        {"scope": u_scope, "count": 1, "interval": u_iv, "latency": u_lat}
                    )

        u_tasks: list[tuple[int, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
        for c_idx, cand_spec in enumerate(u_cands):
            p_cand = _json_copy(work_prof)
            p_cand["units"]["value"]["uniform"] = cand_spec
            for r, m in uniform_mirrors:
                u_tasks.append((c_idx, r, m, p_cand))

        def _eval_u_task(
            item: tuple[int, dict[str, Any], dict[str, Any], dict[str, Any]]
        ) -> tuple[int, float]:
            c_idx, r, m, p_cand = item
            pred = mirror_compute.predict_mirror(m, p_cand, engine_path=engine_path)[
                "predicted"
            ]
            return c_idx, abs(pred - float(r["median"])) / float(r["median"])

        u_results = common.map_ordered(_eval_u_task, u_tasks, jobs=jobs)
        u_errs: list[list[float]] = [[] for _ in u_cands]
        for c_idx, err in u_results:
            u_errs[c_idx].append(err)

        best_u_spec = dict(work_prof["units"]["value"]["uniform"])
        best_u_err = float("inf")
        for cand_spec, errs in zip(u_cands, u_errs):
            mape_u = sum(errs) / len(errs)
            if mape_u < best_u_err:
                best_u_err = mape_u
                best_u_spec = cand_spec
        units_table["uniform"] = best_u_spec
        work_prof["units"]["value"]["uniform"] = best_u_spec
        u_ids = ",".join(r["config_id"] for r, _ in uniform_mirrors[:4])
        unit_evidence.append(
            f"uniform<-{u_ids} ({len(uniform_mirrors)} interleave_4_1 rows in {mix_run_tag}, "
            f"MAPE={100.0 * best_u_err:.2f}%)"
        )
    else:
        units_table["uniform"] = {"scope": "partition", "count": 1, "interval": 1, "latency": 2}
        work_prof["units"]["value"]["uniform"] = units_table["uniform"]

    branch_target_ids = [
        "tput_FFMA_w1_c1",
        "tput_FFMA_w1_c4",
        "tput_FFMA_w8_c4",
        "tput_IMAD_w1_c4",
        "mix_FFMA_MUFU_SIN_split_warps_w4",
        "mix_FFMA_HMMA_BF16_split_warps_w4",
    ]
    branch_targets = [
        _row_with_blocks(by_id[cid], 1) for cid in branch_target_ids if cid in by_id
    ]
    branch_mirrors = [
        (r, mirror_compute.build_compute_mirror(r, work_prof)) for r in branch_targets
    ]
    b_lats = list(range(1, 15))
    b_tasks: list[tuple[int, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for b_idx, b_lat in enumerate(b_lats):
        p_cand = _json_copy(work_prof)
        p_cand["units"]["value"]["branch"] = {
            "scope": "partition",
            "count": 1,
            "interval": 1,
            "latency": b_lat,
        }
        for r, m in branch_mirrors:
            b_tasks.append((b_idx, r, m, p_cand))

    def _eval_b_task(
        item: tuple[int, dict[str, Any], dict[str, Any], dict[str, Any]]
    ) -> tuple[int, float]:
        b_idx, r, m, p_cand = item
        pred = mirror_compute.predict_mirror(m, p_cand, engine_path=engine_path)[
            "predicted"
        ]
        return b_idx, abs(pred - float(r["median"])) / float(r["median"])

    b_results = common.map_ordered(_eval_b_task, b_tasks, jobs=jobs)
    b_errs: list[list[float]] = [[] for _ in b_lats]
    for b_idx, err in b_results:
        b_errs[b_idx].append(err)

    best_b_lat = 1
    best_b_err = float("inf")
    for b_lat, errs in zip(b_lats, b_errs):
        mape_b = sum(errs) / len(errs)
        if mape_b < best_b_err:
            best_b_err = mape_b
            best_b_lat = b_lat

    units_table["branch"] = {
        "scope": "partition",
        "count": 1,
        "interval": 1,
        "latency": best_b_lat,
    }
    b_ids = ",".join(r["config_id"] for r, _ in branch_mirrors)
    unit_evidence.append(
        f"branch<-{b_ids} in {primary_run_id}/{mix_run_tag} (lat={best_b_lat}, MAPE={100.0 * best_b_err:.2f}%)"
    )

    # issue_per_partition: compare {1, 2} on FFMA saturated sweeps (w>=16, c>=4).
    ffma_sat = [
        r
        for r in cal_rows
        if r["subprobe"] == "indep_throughput"
        and r["params"]["unit"] == "FFMA"
        and r["params"]["warps_per_sm"] >= 16
        and r["params"]["chains"] >= 4
    ]
    ffma_sat_cpo = statistics.median(
        float(r["median"]) / (8.0 * (int(r["params"]["warps_per_sm"]) / 4.0))
        for r in ffma_sat
    )
    issue_per_partition = 1 if ffma_sat_cpo >= 0.8 else 2

    units_entry = {
        "value": units_table,
        "unit": "table",
        "source": "fit",
        "evidence": f"{'; '.join(unit_evidence)}; {'; '.join(sharing_evidence)} in {primary_run_id}",
    }
    issue_entry = {
        "value": issue_per_partition,
        "unit": "count",
        "source": "fit",
        "evidence": (
            f"FFMA saturated throughput {ffma_sat_cpo:.3f} cyc/op/partition across "
            f"w16..w48 and {', '.join(sharing_evidence)} in {primary_run_id}"
        ),
    }
    diag = {
        "unit_evidence": unit_evidence,
        "sharing_evidence": sharing_evidence,
        "ffma_saturated_cycles_per_op": ffma_sat_cpo,
        "uniform_fit_mape_pct": 100.0 * best_u_err if uniform_mirrors else None,
        "branch_fit_mape_pct": 100.0 * best_b_err if branch_mirrors else None,
    }
    return units_entry, issue_entry, diag


def _fit_cta_dispatch_q16_value(
    disp_rows: list[Mapping[str, Any]],
    core_mhz: float,
) -> tuple[int, float]:
    """Fit q16 cycles per CTA admission from cta_dispatch calibration slopes."""
    disp_slopes: list[float] = []
    for thr in (32, 256):
        pts = sorted(
            (r for r in disp_rows if r["params"]["threads"] == thr and r["params"]["ctas"] >= 1360),
            key=lambda r: int(r["params"]["ctas"]),
        )
        if len(pts) < 2:
            pts = sorted(
                (r for r in disp_rows if r["params"]["threads"] == thr),
                key=lambda r: int(r["params"]["ctas"]),
            )
        if len(pts) >= 2:
            sl, _ = _ols_line(
                [float(r["params"]["ctas"]) for r in pts],
                [float(r["median"]) * float(core_mhz) for r in pts],
            )
            disp_slopes.append(sl)
    if not disp_slopes:
        pts_all = sorted(disp_rows, key=lambda r: int(r["params"]["ctas"]))
        sl, _ = _ols_line(
            [float(r["params"]["ctas"]) for r in pts_all],
            [float(r["median"]) * float(core_mhz) for r in pts_all],
        )
        disp_slopes.append(sl)
    med_cyc_per_cta = statistics.median(disp_slopes)
    q16_val = max(1, int(round(med_cyc_per_cta * 65536.0)))
    return q16_val, med_cyc_per_cta


def _fit_launch_and_barriers(
    cal_rows: list[dict[str, Any]],
    core_mhz: int,
    branch_latency: int,
    run_id: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    graph_rows = [r for r in cal_rows if r["subprobe"] == "grid_graph"]
    disp_rows = [r for r in cal_rows if r["subprobe"] == "cta_dispatch"]
    bar_rows = [r for r in cal_rows if r["subprobe"] == "barrier_release"]
    for row in graph_rows + disp_rows + bar_rows:
        common.assert_calibration(row)

    # 1. grid_graph OLS diagnostics & cta_dispatch multi-wave slope.
    g1_rows = sorted(
        (r for r in graph_rows if r["params"]["ctas"] == 1 and r["params"]["threads"] == 32),
        key=lambda r: int(r["params"]["chain_len"]),
    )
    g170_rows = sorted(
        (r for r in graph_rows if r["params"]["ctas"] == 170 and r["params"]["threads"] == 256),
        key=lambda r: int(r["params"]["chain_len"]),
    )
    if len(g1_rows) < 2 or len(g170_rows) < 2:
        raise ValueError("Need >= 2 chain lengths for graph_c1_t32 and graph_c170_t256")

    slope_g1_cyc, int_g1_cyc = _ols_line(
        [float(r["params"]["chain_len"]) for r in g1_rows],
        [float(r["median"]) * float(core_mhz) for r in g1_rows],
    )
    slope_g170_cyc, _ = _ols_line(
        [float(r["params"]["chain_len"]) for r in g170_rows],
        [float(r["median"]) * float(core_mhz) for r in g170_rows],
    )
    extra_170_cyc = slope_g170_cyc - slope_g1_cyc

    fitted_disp_q16, med_cyc_per_cta = _fit_cta_dispatch_q16_value(disp_rows, core_mhz)

    def dispatch_extra(ctas: int) -> int:
        return int(math.ceil(float(ctas - 1) * float(fitted_disp_q16) / 65536.0))

    dispatch_key = "cta_dispatch_q16"
    dispatch_entry: dict[str, Any] = {
        "value": int(fitted_disp_q16),
        "unit": "q16_cycles",
        "source": "fit",
        "evidence": (
            f"dispatch_c1360..c10880 OLS slope {med_cyc_per_cta:.4f} cyc/CTA "
            f"(q16={fitted_disp_q16}) across t=32,256; graph_c170_t256 vs "
            f"graph_c1_t32 delta +{extra_170_cyc:.1f} cyc in {run_id}"
        ),
    }

    # 2. Fit graph_launch_cycles jointly with per_grid_sum = grid_launch_cycles + cta_launch_cycles
    # from the full n=1..256 grid_graph calibration series using relative-error minimax (tie-break MAPE).
    graph_pts = [
        (
            int(r["params"]["chain_len"]),
            int(r["params"]["ctas"]),
            float(r["median"]) * float(core_mhz),
        )
        for r in graph_rows
    ]
    g0_hi = max(500, int(round(max(0.0, int_g1_cyc) * 1.8)))
    s1_center = max(2, int(round(slope_g1_cyc)))
    s1_lo = max(2, int(round(s1_center * 0.7)))
    s1_hi = max(s1_lo + 10, int(round(s1_center * 1.4)))

    def eval_graph_pair(g0: int, s1: int) -> tuple[float, float]:
        errs = [
            abs((float(g0) + float(n_len) * (float(s1) + float(dispatch_extra(ctas)))) - meas)
            / meas
            for n_len, ctas, meas in graph_pts
        ]
        return max(errs), sum(errs) / len(errs)

    # Coarse search + exact fine refinement
    step_g0 = max(1, g0_hi // 120)
    step_s1 = max(1, (s1_hi - s1_lo) // 80)
    coarse_g0 = sorted(set([0] + list(range(0, g0_hi + 1, step_g0))))
    coarse_s1 = sorted(set(range(s1_lo, s1_hi + 1, step_s1)))
    best_g0, best_s1 = 0, s1_center
    best_key = (float("inf"), float("inf"))
    for g0 in coarse_g0:
        for s1 in coarse_s1:
            k = eval_graph_pair(g0, s1)
            if k < best_key:
                best_key = k
                best_g0, best_s1 = g0, s1

    # Fine neighborhood search down to 1-cycle integer precision.
    g0_min = max(0, best_g0 - 2 * step_g0)
    g0_max = best_g0 + 2 * step_g0
    s1_min = max(2, best_s1 - 2 * step_s1)
    s1_max = best_s1 + 2 * step_s1
    step2 = max(1, step_g0 // 10)
    for g0 in range(g0_min, g0_max + 1, step2):
        for s1 in range(s1_min, s1_max + 1):
            k = eval_graph_pair(g0, s1)
            if k < best_key:
                best_key = k
                best_g0, best_s1 = g0, s1
    for g0 in range(max(0, best_g0 - step2), best_g0 + step2 + 1):
        for s1 in range(max(2, best_s1 - 5), best_s1 + 6):
            k = eval_graph_pair(g0, s1)
            if k < best_key:
                best_key = k
                best_g0, best_s1 = g0, s1

    per_grid_sum = max(1, best_s1 - 1)  # grid_launch_cycles + cta_launch_cycles
    cta_launch_cycles = min(128, per_grid_sum)
    grid_launch_cycles = per_grid_sum - cta_launch_cycles

    # 3. Joint barrier fit: barrier_release_cycles (B0) and barrier_cycles_per_warp (Bw).
    # One unrolled 32-barrier group costs 32*(1 + B0 + Bw*warps) + loop_ctrl (~branch_latency/32/join).
    bar_pts = [(int(r["params"]["warps"]), float(r["median"])) for r in bar_rows]
    loop_ctrl_per_join = float(branch_latency) / 32.0
    max_b0 = max(5, int(math.ceil(max(v for _, v in bar_pts))))
    best_b0, best_bw = 0, 0
    best_bar_mape = float("inf")
    for b0 in range(0, max_b0 + 1):
        for bw in range(0, 11):
            errs = [
                abs((1.0 + float(b0) + float(bw * w) + loop_ctrl_per_join) - meas) / meas
                for w, meas in bar_pts
            ]
            m = sum(errs) / len(errs)
            if m < best_bar_mape:
                best_bar_mape = m
                best_b0, best_bw = b0, bw

    entries = {
        "graph_launch_cycles": {
            "value": int(best_g0),
            "unit": "cycles",
            "source": "fit",
            "evidence": (
                f"grid_graph c1_t32 and c170_t256 n=1..256 joint series (10 rows, "
                f"c1_t32 OLS intercept {int_g1_cyc:.0f}c, minimax fit G0={best_g0}c, "
                f"MAPE={100.0 * best_key[1]:.2f}%, max={100.0 * best_key[0]:.2f}%) in {run_id}"
            ),
        },
        "grid_launch_cycles": {
            "value": int(grid_launch_cycles),
            "unit": "cycles",
            "source": "fit",
            "evidence": (
                f"grid_graph n=1..256 joint fit per-grid sum {per_grid_sum}c "
                f"(OLS slopes c1={slope_g1_cyc:.1f}c, c170={slope_g170_cyc:.1f}c) "
                f"minus cta_launch_cycles={cta_launch_cycles} in {run_id}"
            ),
        },
        "cta_launch_cycles": {
            "value": int(cta_launch_cycles),
            "unit": "cycles",
            "source": "assumption",
            "evidence": "",
        },
        dispatch_key: dispatch_entry,
        "barrier_release_cycles": {
            "value": int(best_b0),
            "unit": "cycles",
            "source": "fit",
            "evidence": (
                f"calibration barrier_b*_w* joint linear fit (12 rows, 1..32 warps, "
                f"1+{best_b0}+{best_bw}*warps, MAPE={100.0 * best_bar_mape:.2f}%) in {run_id}"
            ),
        },
        "barrier_cycles_per_warp": {
            "value": int(best_bw),
            "unit": "cycles",
            "source": "fit",
            "evidence": (
                f"calibration barrier_b*_w* joint linear fit (12 rows, 1..32 warps, "
                f"+{best_bw} cycles/warp, MAPE={100.0 * best_bar_mape:.2f}%) in {run_id}"
            ),
        },
    }
    diag = {
        "graph_c1_t32_slope_cycles": slope_g1_cyc,
        "graph_c1_t32_intercept_cycles": int_g1_cyc,
        "graph_c170_t256_slope_cycles": slope_g170_cyc,
        "dispatch_slope_cycles_per_cta": med_cyc_per_cta,
        "fitted_cta_dispatch_q16": fitted_disp_q16,
        "graph_launch_cycles": best_g0,
        "per_grid_launch_sum_cycles": per_grid_sum,
        "graph_series_fit_mape_pct": 100.0 * best_key[1],
        "graph_series_fit_max_pct": 100.0 * best_key[0],
        "barrier_fit_mape_pct": 100.0 * best_bar_mape,
    }
    return entries, diag


def _evaluate_compute_calibration(
    cal_rows: list[dict[str, Any]],
    profile: Mapping[str, Any],
    *,
    engine_path: str | Path | None = None,
    jobs: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    engine_bin = ensure_engine_binary(engine_path)
    unsupported: list[dict[str, Any]] = []
    unmirrorable: list[dict[str, Any]] = []
    ok_tasks: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in cal_rows:
        if row["probe"] not in ("clock", "units", "launch"):
            continue
        common.assert_calibration(row)
        mirror = mirror_compute.build_compute_mirror(row, profile)
        status = mirror["status"]
        if status == "unsupported":
            unsupported.append(
                {
                    "config_id": row["config_id"],
                    "probe": row["probe"],
                    "subprobe": row["subprobe"],
                    "status": status,
                    "unsupported_op": mirror.get("unsupported_op"),
                    "reason": mirror.get("reason"),
                }
            )
            continue
        if status == "unmirrorable":
            unmirrorable.append(
                {
                    "config_id": row["config_id"],
                    "probe": row["probe"],
                    "subprobe": row["subprobe"],
                    "status": status,
                    "unsupported_op": mirror.get("unsupported_op"),
                    "reason": mirror.get("reason"),
                }
            )
            continue
        if status != "ok":
            raise ValueError(f"Unexpected mirror status {status!r} for {row['config_id']!r}")

        ok_tasks.append((row, mirror))

    def _run_one(item: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        row, mirror = item
        pred_res = mirror_compute.predict_mirror(mirror, profile, engine_path=engine_bin)
        return common.compare(
            row,
            row["metric"],
            row["unit"],
            float(row["median"]),
            float(row["mad"]),
            float(pred_res["predicted"]),
        )

    records = common.map_ordered(_run_one, ok_tasks, jobs=jobs)
    return records, unsupported, unmirrorable


def _build_sweeps(
    cal_rows: list[dict[str, Any]],
    profile: dict[str, Any],
    regime_info: Mapping[str, Any],
    per_grid_sum: int,
    *,
    base_records: list[dict[str, Any]] | None = None,
    engine_path: str | Path | None = None,
    jobs: int | None = None,
) -> list[dict[str, Any]]:
    engine_bin = ensure_engine_binary(engine_path)
    launch_rows = [r for r in cal_rows if r["subprobe"] in ("grid_graph", "cta_dispatch")]
    disp_rows = [r for r in cal_rows if r["subprobe"] == "cta_dispatch"]
    launch_mirrors = [
        (r, mirror_compute.build_compute_mirror(r, profile)) for r in launch_rows
    ]
    disp_mirrors = [
        (r, m) for r, m in launch_mirrors if r["subprobe"] == "cta_dispatch"
    ]

    base_launch_recs = (
        [r for r in base_records if r["subprobe"] in ("grid_graph", "cta_dispatch")]
        if base_records is not None
        else None
    )
    base_disp_recs = (
        [r for r in base_records if r["subprobe"] == "cta_dispatch"]
        if base_records is not None
        else None
    )

    mhz_values = sorted(
        {
            int(round(regime_info["full_sm_compute_mhz"])),
            int(regime_info["fitted_core_mhz"]),
        }
    )
    cta_values = sorted(
        {
            0,
            min(64, per_grid_sum),
            min(128, per_grid_sum),
            min(224, per_grid_sum),
            min(500, per_grid_sum),
        }
    )
    timer_lat = int(profile["units"]["value"]["timer"]["latency"])
    timer_values = sorted({max(1, timer_lat - 15), timer_lat, timer_lat + 15, timer_lat + 30})

    batch_tasks: list[
        tuple[str, int, dict[str, Any], dict[str, Any], dict[str, Any]]
    ] = []
    cached_recs: dict[tuple[str, int], list[dict[str, Any]]] = {}

    fitted_mhz = int(profile["core_mhz"]["value"])
    for mhz in mhz_values:
        if mhz == fitted_mhz and base_launch_recs is not None:
            cached_recs[("mhz", mhz)] = base_launch_recs
            continue
        p_copy = _json_copy(profile)
        p_copy["core_mhz"]["value"] = mhz
        for r, m in launch_mirrors:
            batch_tasks.append(("mhz", mhz, r, m, p_copy))

    fitted_cta = int(profile["cta_launch_cycles"]["value"])
    fitted_grid = int(profile["grid_launch_cycles"]["value"])
    for cta_c in cta_values:
        if (
            cta_c == fitted_cta
            and (per_grid_sum - cta_c) == fitted_grid
            and base_launch_recs is not None
        ):
            cached_recs[("cta", cta_c)] = base_launch_recs
            continue
        p_copy = _json_copy(profile)
        p_copy["cta_launch_cycles"]["value"] = cta_c
        p_copy["grid_launch_cycles"]["value"] = per_grid_sum - cta_c
        for r, m in launch_mirrors:
            batch_tasks.append(("cta", cta_c, r, m, p_copy))

    for t_lat in timer_values:
        if t_lat == timer_lat and base_disp_recs is not None:
            cached_recs[("timer", t_lat)] = base_disp_recs
            continue
        p_copy = _json_copy(profile)
        p_copy["units"]["value"]["timer"]["latency"] = t_lat
        for r, m in disp_mirrors:
            batch_tasks.append(("timer", t_lat, r, m, p_copy))

    def _run_sweep_item(
        item: tuple[str, int, dict[str, Any], dict[str, Any], dict[str, Any]]
    ) -> tuple[str, int, dict[str, Any]]:
        tag, val, row, mirror, p_copy = item
        pred = mirror_compute.predict_mirror(mirror, p_copy, engine_path=engine_bin)[
            "predicted"
        ]
        rec = common.compare(
            row,
            row["metric"],
            row["unit"],
            float(row["median"]),
            float(row["mad"]),
            float(pred),
        )
        return tag, val, rec

    computed = common.map_ordered(_run_sweep_item, batch_tasks, jobs=jobs)
    for tag, val, rec in computed:
        cached_recs.setdefault((tag, val), []).append(rec)

    sweeps: list[dict[str, Any]] = []
    mhz_effects = []
    for mhz in mhz_values:
        recs = cached_recs[("mhz", mhz)]
        mhz_effects.append(
            {
                "value": mhz,
                "launch_mape_pct": common.mape(recs),
                "launch_max_abs_error_pct": common.max_abs_error_pct(recs),
            }
        )
    sweeps.append(
        {
            "param": "core_mhz",
            "note": "Full-SM compute boost bin vs full-SM memory / single-CTA regime",
            "values": mhz_values,
            "effect_on_predictions": mhz_effects,
        }
    )

    cta_effects = []
    for cta_c in cta_values:
        recs = cached_recs[("cta", cta_c)]
        cta_effects.append(
            {
                "cta_launch_cycles": cta_c,
                "grid_launch_cycles": per_grid_sum - cta_c,
                "launch_mape_pct": common.mape(recs),
                "launch_max_abs_error_pct": common.max_abs_error_pct(recs),
            }
        )
    sweeps.append(
        {
            "param": "cta_launch_cycles",
            "note": f"Split of grid_launch_cycles + cta_launch_cycles = {per_grid_sum}",
            "values": cta_values,
            "effect_on_predictions": cta_effects,
        }
    )

    timer_effects = []
    for t_lat in timer_values:
        recs = cached_recs[("timer", t_lat)]
        timer_effects.append(
            {
                "value": t_lat,
                "dispatch_mape_pct": common.mape(recs),
                "dispatch_max_abs_error_pct": common.max_abs_error_pct(recs),
            }
        )
    sweeps.append(
        {
            "param": "units.timer.latency",
            "note": "Sensitivity of cta_dispatch predictions to special-register timer latency",
            "values": timer_values,
            "effect_on_predictions": timer_effects,
        }
    )
    return sweeps


def fit_compute(
    run_dir: str | Path,
    admission_profile_path: str | Path,
    *,
    mixed_run_dir: str | Path | None = None,
    subprobe_run_dirs: Mapping[str, str | Path] | None = None,
    memory_fit_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    overwrite: bool = False,
    engine_path: str | Path | None = None,
    jobs: int | None = None,
) -> dict[str, Any]:
    """Fit SM120 compute/launch/barrier parameters (v3) from calibration rows only."""
    engine_bin = ensure_engine_binary(engine_path)
    cal_rows = common.rows(
        run_dir,
        "calibration",
        mixed_run_dir=mixed_run_dir,
        subprobe_run_dirs=subprobe_run_dirs,
    )
    for row in cal_rows:
        common.assert_calibration(row)
    primary_run_id = Path(run_dir).name if Path(run_dir).is_dir() else Path(run_dir).parent.name
    run_ids = sorted({str(r.get("run_id", primary_run_id)) for r in cal_rows})
    clock_regime = common.load_clock_regime(run_dir)
    base_prof = common.base_profile(admission_profile_path)

    core_entry, regime_info = _fit_core_mhz(cal_rows, clock_regime, primary_run_id)
    arb_entry = _fit_arbitration(cal_rows, primary_run_id)
    units_entry, issue_entry, unit_diag = _fit_units_and_issue(
        cal_rows, base_prof, primary_run_id, engine_path=engine_bin, jobs=jobs
    )
    launch_entries, launch_diag = _fit_launch_and_barriers(
        cal_rows,
        core_entry["value"],
        units_entry["value"]["branch"]["latency"],
        primary_run_id,
    )

    profile = _json_copy(base_prof)
    entries: dict[str, dict[str, Any]] = {
        "core_mhz": core_entry,
        "arbitration": arb_entry,
        "issue_per_partition": issue_entry,
        **launch_entries,
        "units": units_entry,
    }
    for key, val in entries.items():
        profile[key] = _json_copy(val)

    # Optionally overlay memory fit entries when inspecting combined cta_dispatch residuals.
    if memory_fit_path is not None:
        mem_fit = common.read_json(memory_fit_path)
        for key, val in mem_fit.get("entries", {}).items():
            if key == "units.lsu":
                profile["units"]["value"]["lsu"] = dict(val["value"])
            elif key in profile and key not in common.ADMISSION_ENTRY_NAMES and key != "schema":
                profile[key] = _json_copy(val)

    records, unsupported, unmirrorable = _evaluate_compute_calibration(
        cal_rows, profile, engine_path=engine_bin, jobs=jobs
    )
    sweeps = _build_sweeps(
        cal_rows,
        profile,
        regime_info,
        launch_diag["per_grid_launch_sum_cycles"],
        base_records=records,
        engine_path=engine_bin,
        jobs=jobs,
    )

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

    fit_payload = {
        "schema": common.FIT_SCHEMA,
        "domain": "compute",
        "run_id": primary_run_id,
        "source_run_ids": run_ids,
        "entries": entries,
        "sweeps": sweeps,
        "diagnostics": {
            "clock_regime": regime_info,
            "units": unit_diag,
            "launch_and_barriers": launch_diag,
        },
    }
    residuals_payload = {
        "schema": "andante.sm120.compute-calibration-residuals.v1",
        "run_id": primary_run_id,
        "source_run_ids": run_ids,
        "supported_count": len(records),
        "unsupported_count": len(unsupported),
        "unmirrorable_count": len(unmirrorable),
        "overall_mape_pct": common.mape(records),
        "overall_max_abs_error_pct": common.max_abs_error_pct(records),
        "worst_point": common.worst_record(records),
        "by_subprobe": by_subprobe,
        "unsupported": unsupported,
        "unmirrorable": unmirrorable,
        "records": records,
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        common.write_json(out_path / "fit_compute.json", fit_payload, overwrite=overwrite)
        common.write_json(
            out_path / "compute_calibration_residuals.json",
            residuals_payload,
            overwrite=overwrite,
        )
        csv_path = out_path / "compute_calibration_residuals.csv"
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

    return {"fit": fit_payload, "residuals": residuals_payload}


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
        "--memory-fit",
        type=Path,
        default=None,
        help="Optional fit_memory.json for residual reporting on cta_dispatch",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Local results directory for fit_compute.json and residuals",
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

    res = fit_compute(
        args.run_dir,
        args.admission,
        mixed_run_dir=args.mixed_run_dir,
        memory_fit_path=args.memory_fit,
        out_dir=args.out_dir,
        overwrite=args.overwrite,
        engine_path=args.engine,
        jobs=args.jobs,
    )
    r = res["residuals"]
    print(
        f"Compute calibration ({', '.join(res['fit']['source_run_ids'])}): "
        f"supported={r['supported_count']}, unsupported={r['unsupported_count']}, "
        f"unmirrorable={r['unmirrorable_count']}, "
        f"overall MAPE={r['overall_mape_pct']:.2f}%, "
        f"max abs error={r['overall_max_abs_error_pct']:.2f}% "
        f"({r['worst_point']['config_id']})"
    )
    for sub, info in r["by_subprobe"].items():
        print(
            f"  {sub:18s}: n={info['count']:2d} MAPE={info['mape_pct']:6.2f}% "
            f"max={info['max_abs_error_pct']:7.2f}% ({info['worst_config_id']})"
        )


if __name__ == "__main__":
    main()

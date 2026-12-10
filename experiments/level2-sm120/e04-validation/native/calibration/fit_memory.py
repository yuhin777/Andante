"""Fit and bound SM120 memory subsystem profile parameters from calibration probes only.

Follows PROTOCOL.md and memory.md:
1. L2 geometry & DRAM channel count: records documented facts vs assumptions
   (96 MiB L2 = cudaDevAttrL2CacheSize from occupancy run; 128 partitions x 256 sets
   x 24 ways x 128 B; 16 GDDR7 channels; active mem clock from clock_regime).
2. Hash policy: discriminates ``linear`` vs ``xor7`` on ``l2_partition_conflict``
   affine calibration probes.
3. L2 round-trip and clock: fits ``rop_cycles + return_cycles`` (fixing a 50/50 split
   assumption and sweeping split sensitivity) from unloaded L2-hit pointer-chase
   probes, and fits/checks ``l2_mhz`` and ``sm_sectors_per_cycle`` on L2-warmed
   ``read_stream`` probes.
4. LSU issue spacing: fits ``units.lsu`` interval on L2-resident burst pointer-chase.
5. DRAM service and latency: fits ``dram_service_q16`` on saturated contiguous DRAM
   streams (``read_stream``, ``copy_kernel``, ``dirty_evict_contrast``) and
   ``dram_latency_q16`` on unloaded DRAM pointer-chase probes.
6. Queue/MSHR sensitivity: sweeps ``l2_mshrs``, ``l2_merge_limit``,
   ``l2_lookup_queue``, ``sm_queue_sectors``, ``rop_cycles``/``return_cycles`` split,
   ``l2_mhz``, and ``units.lsu``.
7. Evaluates every mirrorable calibration memory probe on the SM120 C++ engine and
   writes ``fit_memory.json``, residuals (JSON/CSV), and ``memory-RUN-section.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any, Mapping

_CAL_DIR = Path(__file__).resolve().parent
if str(_CAL_DIR) not in sys.path:
    sys.path.insert(0, str(_CAL_DIR))

import common  # noqa: E402
import mirror_memory  # noqa: E402
from model.sm120.ir.profile import _PROFILE_SPEC, validate_profile  # noqa: E402
from model.sm120.predict import ensure_engine_binary  # noqa: E402

Q16 = 65536
USES_SM_PORT_Q16 = "sm_sector_q16" in _PROFILE_SPEC
USES_DRAM_ROW_WINDOW = "dram_row_window" in _PROFILE_SPEC
MAX_L2_MSHRS = int(_PROFILE_SPEC["l2_mshrs"][3] or 255)


def _json_copy(obj: Any) -> Any:
    return json.loads(json.dumps(obj))


def _apply_entries_to_profile(
    profile: dict[str, Any],
    entries: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    out = _json_copy(profile)
    for name, raw_entry in entries.items():
        if name == "units":
            merged = dict(out["units"]["value"])
            for uname, uspec in raw_entry["value"].items():
                merged[uname] = dict(uspec)
            out["units"] = {
                "value": merged,
                "unit": "table",
                "source": str(raw_entry["source"]),
                "evidence": str(raw_entry["evidence"]),
            }
        elif name.startswith("units."):
            uname = name.split(".", 1)[1]
            merged = dict(out["units"]["value"])
            merged[uname] = dict(raw_entry["value"])
            out["units"]["value"] = merged
        elif name in out and name != "schema":
            out[name] = _json_copy(raw_entry)
    return out


def _run_mirror_batch(
    tasks: list[tuple[Any, Mapping[str, Any], Mapping[str, Any]]],
    *,
    engine_path: Path,
    jobs: int,
    mirror_cache: dict[str, dict[str, Any]],
) -> list[tuple[Any, Mapping[str, Any], dict[str, Any]]]:
    """Run ``mirror_memory.predict_mirror`` over ``(tag, row, profile)`` deterministically.

    ``engine_path`` must already be built before invoking workers so concurrent
    subprocesses never race on ``runtime/build``.
    """
    if not tasks:
        return []

    prepared: list[tuple[Any, Mapping[str, Any], dict[str, Any], Mapping[str, Any]]] = []
    for tag, row, prof in tasks:
        common.assert_calibration(row)
        cid = str(row["config_id"])
        if cid not in mirror_cache:
            mirror_cache[cid] = mirror_memory.build_memory_mirror(row, prof)
        prepared.append((tag, row, mirror_cache[cid], prof))

    def _run_one(
        item: tuple[Any, Mapping[str, Any], dict[str, Any], Mapping[str, Any]],
    ) -> tuple[Any, Mapping[str, Any], dict[str, Any]]:
        tag, row, mirror, prof = item
        pred_res = mirror_memory.predict_mirror(mirror, prof, engine_path=engine_path)
        return tag, row, pred_res

    return common.map_ordered(_run_one, prepared, jobs=jobs)


def _eval_rows(
    row_list: list[Mapping[str, Any]],
    profile: Mapping[str, Any],
    *,
    engine_path: Path,
    mirror_cache: dict[str, dict[str, Any]],
    jobs: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    unmirrorable: list[dict[str, Any]] = []
    unsupported: list[dict[str, Any]] = []
    tasks: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []

    for idx, row in enumerate(row_list):
        common.assert_calibration(row)
        cid = str(row["config_id"])
        if cid not in mirror_cache:
            mirror_cache[cid] = mirror_memory.build_memory_mirror(row, profile)
        mirror = mirror_cache[cid]
        status = mirror["status"]
        if status == "unmirrorable":
            unmirrorable.append(
                {
                    "config_id": cid,
                    "subprobe": row.get("subprobe"),
                    "reason": mirror.get("reason"),
                }
            )
            continue
        if status == "unsupported":
            unsupported.append(
                {
                    "config_id": cid,
                    "subprobe": row.get("subprobe"),
                    "unsupported_op": mirror.get("unsupported_op"),
                    "reason": mirror.get("reason"),
                }
            )
            continue
        tasks.append((idx, row, profile))

    batch_out = _run_mirror_batch(
        tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache
    )
    records: list[dict[str, Any]] = []
    runtimes_s: dict[str, float] = {}
    for _, row, pred_res in batch_out:
        cid = str(row["config_id"])
        mirror = mirror_cache[cid]
        runtimes_s[cid] = float(pred_res["runtime_s"])
        rec = common.compare(
            row,
            row["metric"],
            row["unit"],
            float(row["median"]),
            float(row["mad"]),
            float(pred_res["predicted"]),
        )
        rec["runtime_s"] = float(pred_res["runtime_s"])
        rec["scale_note"] = mirror.get("scale_note")
        records.append(rec)

    records.sort(key=lambda r: str(r["config_id"]))
    unmirrorable.sort(key=lambda r: str(r["config_id"]))
    unsupported.sort(key=lambda r: str(r["config_id"]))
    return records, unmirrorable, unsupported, runtimes_s


def _records_from_batch(
    batch_out: list[tuple[Any, Mapping[str, Any], dict[str, Any]]],
    mirror_cache: Mapping[str, Mapping[str, Any]],
) -> dict[Any, list[dict[str, Any]]]:
    grouped: dict[Any, list[dict[str, Any]]] = {}
    for tag, row, pred_res in batch_out:
        cid = str(row["config_id"])
        rec = common.compare(
            row,
            row["metric"],
            row["unit"],
            float(row["median"]),
            float(row["mad"]),
            float(pred_res["predicted"]),
        )
        rec["runtime_s"] = float(pred_res["runtime_s"])
        rec["scale_note"] = mirror_cache[cid].get("scale_note")
        grouped.setdefault(tag, []).append(rec)
    return grouped


def _detect_l2_and_mem_attrs(
    admission_profile_path: Path,
    occupancy_probe_path: Path | None,
    clock_regime: Mapping[str, Any],
) -> tuple[int, str, int, str, str]:
    """Return (l2_bytes, l2_evidence, dram_mhz, dram_mhz_src, dram_mhz_ev)."""
    probe_p = occupancy_probe_path
    if probe_p is None:
        cand = admission_profile_path.parent / "probe.json"
        if cand.is_file():
            probe_p = cand

    l2_bytes = 96 * 1024 * 1024
    l2_ev = f"{l2_bytes // (1024 * 1024)} MiB default L2 capacity assumption (no l2CacheSize attribute provided)"
    attr_mem_mhz: int | None = None
    if probe_p is not None and probe_p.is_file():
        occ_doc = common.read_json(probe_p)
        attrs = occ_doc.get("device_attributes", {})
        if "l2CacheSize" in attrs and "value" in attrs["l2CacheSize"]:
            l2_bytes = int(attrs["l2CacheSize"]["value"])
            l2_ev = f"cudaDevAttrL2CacheSize={l2_bytes} B in {probe_p.parent.name}"
        if "memoryClockRate" in attrs and "value" in attrs["memoryClockRate"]:
            attr_mem_mhz = int(round(float(attrs["memoryClockRate"]["value"]) / 1000.0))

    nvsmi_mem = (
        clock_regime.get("nvsmi", {})
        .get("active_samples_summary", {})
        .get("mem_mhz", {})
        .get("median")
    )
    if nvsmi_mem is not None:
        return (
            l2_bytes,
            l2_ev,
            int(round(float(nvsmi_mem))),
            "probe",
            f"clock_nvsmi active clocks.mem median ({float(nvsmi_mem):.1f} MHz)",
        )
    if attr_mem_mhz is not None:
        return (
            l2_bytes,
            l2_ev,
            attr_mem_mhz,
            "device_attribute",
            "cudaDevAttrMemoryClockRate",
        )
    return l2_bytes, l2_ev, 14000, "assumption", ""


def _fit_l2_hash(
    mem_rows: list[Mapping[str, Any]],
    work_prof: dict[str, Any],
    run_id: str,
    engine_path: Path,
    mirror_cache: dict[str, dict[str, Any]],
    jobs: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    conflict_rows = [
        r
        for r in mem_rows
        if r["subprobe"] == "l2_partition_conflict"
        and mirror_cache[r["config_id"]]["status"] == "ok"
    ]
    if not conflict_rows:
        return (
            {
                "value": "xor7",
                "unit": "policy",
                "source": "assumption",
                "evidence": "",
            },
            {"skipped": "no mirrorable l2_partition_conflict rows"},
        )

    tasks: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
    for policy in ("xor7", "linear"):
        p_cand = _json_copy(work_prof)
        p_cand["l2_hash"]["value"] = policy
        for row in conflict_rows:
            tasks.append((policy, row, p_cand))

    grouped = _records_from_batch(
        _run_mirror_batch(tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
        mirror_cache,
    )
    scores: dict[str, dict[str, Any]] = {}
    for policy in ("xor7", "linear"):
        recs = grouped[policy]
        scores[policy] = {
            "mape_pct": common.mape(recs),
            "by_config": {r["config_id"]: r["predicted"] for r in recs},
        }

    best_policy = min(("xor7", "linear"), key=lambda pol: scores[pol]["mape_pct"])
    cids = ", ".join(r["config_id"] for r in conflict_rows)
    entry = {
        "value": best_policy,
        "unit": "policy",
        "source": "fit",
        "evidence": (
            f"{cids} in {run_id} (xor7 MAPE={scores['xor7']['mape_pct']:.1f}% vs "
            f"linear MAPE={scores['linear']['mape_pct']:.1f}%)"
        ),
    }
    return entry, scores


def _fit_rop_return_sum(
    mem_rows: list[Mapping[str, Any]],
    work_prof: dict[str, Any],
    run_id: str,
    engine_path: Path,
    mirror_cache: dict[str, dict[str, Any]],
    jobs: int,
) -> tuple[int, dict[str, dict[str, Any]], dict[str, Any]]:
    unloaded_l2 = [
        r
        for r in mem_rows
        if r["subprobe"] == "ptr_chase_unloaded" and int(r["params"]["footprint_kib"]) <= 32768
    ]
    if not unloaded_l2:
        unloaded_l2 = [
            r
            for r in mem_rows
            if r["subprobe"] == "ptr_chase_unloaded" and int(r["params"]["footprint_kib"]) <= 65536
        ]
    if not unloaded_l2:
        unloaded_l2 = [
            r
            for r in mem_rows
            if r["subprobe"] == "ptr_chase_loaded"
            and int(r["params"]["footprint_mib"]) <= 32
            and int(r["params"]["burst"]) == 1
        ]
    if not unloaded_l2:
        s_def = int(work_prof["rop_cycles"]["value"]) + int(work_prof["return_cycles"]["value"])
        return s_def, {
            "rop_cycles": {"value": s_def // 2, "unit": "cycles", "source": "assumption", "evidence": ""},
            "return_cycles": {"value": s_def - s_def // 2, "unit": "cycles", "source": "assumption", "evidence": ""},
        }, {"skipped": "no L2 pointer-chase calibration rows"}

    med_l2 = statistics.median(float(r["median"]) for r in unloaded_l2)
    core_mhz = float(work_prof["core_mhz"]["value"])
    l2_mhz = float(work_prof["l2_mhz"]["value"])
    tick_overhead = math.ceil(2.0 * core_mhz / l2_mhz)
    approx_sum = max(0, int(round(med_l2 - tick_overhead)))

    anchor = sorted(unloaded_l2, key=lambda r: int(r["params"].get("footprint_kib", 0)))[len(unloaded_l2) // 2]
    tasks: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
    for cand_sum in range(max(0, approx_sum - 6), approx_sum + 7):
        p_cand = _json_copy(work_prof)
        p_cand["rop_cycles"]["value"] = cand_sum // 2
        p_cand["return_cycles"]["value"] = cand_sum - cand_sum // 2
        tasks.append((cand_sum, anchor, p_cand))

    grouped = _records_from_batch(
        _run_mirror_batch(tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
        mirror_cache,
    )
    best_sum = approx_sum
    best_err = float("inf")
    for cand_sum, recs in sorted(grouped.items()):
        err = abs(recs[0]["predicted"] - med_l2)
        if err < best_err:
            best_err = err
            best_sum = int(cand_sum)

    rop_val = best_sum // 2
    ret_val = best_sum - rop_val
    ev = (
        f"sum rop_cycles+return_cycles={best_sum} fit to {len(unloaded_l2)} L2 unloaded chase "
        f"rows (median {med_l2:.2f} cyc, anchor {anchor['config_id']}) in {run_id}; "
        f"50/50 split fixed as documented assumption"
    )
    entries = {
        "rop_cycles": {"value": rop_val, "unit": "cycles", "source": "fit", "evidence": ev},
        "return_cycles": {"value": ret_val, "unit": "cycles", "source": "fit", "evidence": ev},
    }
    diag = {
        "l2_chase_median_cycles": med_l2,
        "fitted_sum_cycles": best_sum,
        "rop_cycles": rop_val,
        "return_cycles": ret_val,
        "anchor_config_id": anchor["config_id"],
    }
    return best_sum, entries, diag


def _fit_l2_mhz_and_sm_sectors(
    mem_rows: list[Mapping[str, Any]],
    work_prof: dict[str, Any],
    run_id: str,
    engine_path: Path,
    mirror_cache: dict[str, dict[str, Any]],
    jobs: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    l2_read_rows = [
        r
        for r in mem_rows
        if r["subprobe"] == "read_stream" and int(r["params"]["size_mib"]) <= 96
    ]
    if USES_SM_PORT_Q16:
        by_id = {r["config_id"]: r for r in mem_rows}
        l2_store_rows = [
            r
            for r in mem_rows
            if r["subprobe"] == "store_stream" and int(r["params"]["size_mib"]) <= 96
        ]
        l2_stride_rows = [
            by_id[cid]
            for cid in ("stride_stride_32_mib16", "stride_stride_128_mib16", "stride_stride_4096_mib16")
            if cid in by_id
        ]
        if not l2_read_rows and not l2_stride_rows:
            return (
                {
                    "l2_mhz": {"value": int(work_prof["l2_mhz"]["value"]), "unit": "MHz", "source": "assumption", "evidence": ""},
                    "sm_sector_q16": {"value": Q16, "unit": "q16_cycles", "source": "assumption", "evidence": ""},
                    "sm_line_q16": {"value": 0, "unit": "q16_cycles", "source": "assumption", "evidence": ""},
                },
                {"skipped": "no L2-resident stream or stride calibration rows"},
            )

        coal_anchors = [
            by_id[cid]
            for cid in (
                "read_cg_mib16_c340_w16",
                "read_cg_mib16_c170_w4",
                "store_wb_u4_mib16_c170_w8",
                "copy_u4_mib16_c170_w8",
            )
            if cid in by_id
        ] or l2_read_rows[:2]
        uncoal_anchors = [
            by_id[cid]
            for cid in ("stride_stride_32_mib16", "stride_stride_128_mib16")
            if cid in by_id
        ]
        chase_port_anchors = [
            by_id[cid]
            for cid in ("chase_mib16_b1_w32_d8", "chase_mib16_b170_w16_d8")
            if cid in by_id
        ]
        coarse_anchors = coal_anchors + uncoal_anchors + chase_port_anchors

        core_mhz = int(work_prof["core_mhz"]["value"])
        base_l2_mhz = min(5000, max(100, int(work_prof["l2_mhz"]["value"])))
        line_grid = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0) if uncoal_anchors else (0.0,)
        sec_grid = (0.25, 0.50, 0.75, 1.00, 1.25, 1.50)

        coarse_tasks: list[tuple[tuple[float, float], Mapping[str, Any], Mapping[str, Any]]] = []
        for sec_c in sec_grid:
            for line_c in line_grid:
                p_cand = _json_copy(work_prof)
                p_cand["l2_mhz"]["value"] = base_l2_mhz
                p_cand["sm_sector_q16"]["value"] = max(1, int(round(sec_c * Q16)))
                p_cand["sm_line_q16"]["value"] = max(0, int(round(line_c * Q16)))
                for row in coarse_anchors:
                    coarse_tasks.append(((sec_c, line_c), row, p_cand))

        coarse_grouped = _records_from_batch(
            _run_mirror_batch(coarse_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
            mirror_cache,
        )
        best_sec_c, best_line_c = 1.0, 0.0
        best_mape = float("inf")
        coarse_results: list[dict[str, Any]] = []
        for (sec_c, line_c), recs in sorted(coarse_grouped.items()):
            m = common.mape(recs)
            coarse_results.append({"sm_sector_cyc": sec_c, "sm_line_cyc": line_c, "mape_pct": m})
            if m < best_mape:
                best_mape = m
                best_sec_c, best_line_c = sec_c, line_c

        mhz_grid = sorted({m for m in (1500, 1800, 2000, 2200, 2400, 2600, min(5000, core_mhz)) if 100 <= m <= 5000})
        sec_fine = sorted({round(max(0.10, best_sec_c + d), 3) for d in (-0.125, 0.0, 0.125)})
        line_fine = sorted({round(max(0.0, best_line_c + d), 3) for d in (-0.25, 0.0, 0.25)}) if uncoal_anchors else [0.0]
        rep_l2_reads = [
            by_id[cid]
            for cid in ("read_cg_mib16_c170_w4", "read_cg_mib16_c170_w8", "read_cg_mib16_c340_w16")
            if cid in by_id
        ] or l2_read_rows
        copy_l2_anchor = [by_id["copy_u4_mib16_c170_w8"]] if "copy_u4_mib16_c170_w8" in by_id else []
        fine_anchors = rep_l2_reads + l2_store_rows[:2] + copy_l2_anchor + uncoal_anchors + chase_port_anchors

        fine_tasks: list[tuple[tuple[int, float, float], Mapping[str, Any], Mapping[str, Any]]] = []
        for l2_m in mhz_grid:
            for sec_c in sec_fine:
                for line_c in line_fine:
                    p_cand = _json_copy(work_prof)
                    p_cand["l2_mhz"]["value"] = l2_m
                    p_cand["sm_sector_q16"]["value"] = max(1, int(round(sec_c * Q16)))
                    p_cand["sm_line_q16"]["value"] = max(0, int(round(line_c * Q16)))
                    for row in fine_anchors:
                        fine_tasks.append(((l2_m, sec_c, line_c), row, p_cand))

        fine_grouped = _records_from_batch(
            _run_mirror_batch(fine_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
            mirror_cache,
        )
        fine_best_mhz = base_l2_mhz
        fine_best_sec_q16 = max(1, int(round(best_sec_c * Q16)))
        fine_best_line_q16 = max(0, int(round(best_line_c * Q16)))
        fine_best_mape = float("inf")
        for (l2_m, sec_c, line_c), recs in sorted(fine_grouped.items()):
            m = common.mape(recs)
            if m < fine_best_mape:
                fine_best_mape = m
                fine_best_mhz = int(l2_m)
                fine_best_sec_q16 = max(1, int(round(sec_c * Q16)))
                fine_best_line_q16 = max(0, int(round(line_c * Q16)))

        cids = ", ".join(r["config_id"] for r in fine_anchors)
        entries = {
            "l2_mhz": {
                "value": fine_best_mhz,
                "unit": "MHz",
                "source": "fit",
                "evidence": f"L2 read/store/stride ({cids}) in {run_id} (MAPE={fine_best_mape:.2f}%)",
            },
            "sm_sector_q16": {
                "value": fine_best_sec_q16,
                "unit": "q16_cycles",
                "source": "fit",
                "evidence": f"L2 coalesced + uncoalesced anchors ({cids}) in {run_id} (MAPE={fine_best_mape:.2f}%)",
            },
            "sm_line_q16": {
                "value": fine_best_line_q16,
                "unit": "q16_cycles",
                "source": "fit" if uncoal_anchors else "assumption",
                "evidence": (
                    f"L2 stride_32/128_mib16 vs read_cg/store_mib16 ({cids}) in {run_id}"
                    if uncoal_anchors
                    else ""
                ),
            },
        }
        diag = {
            "fitted_l2_mhz": fine_best_mhz,
            "fitted_sm_sector_q16": fine_best_sec_q16,
            "fitted_sm_line_q16": fine_best_line_q16,
            "l2_port_mape_pct": fine_best_mape,
            "coarse_grid": coarse_results,
        }
        return entries, diag

    if not l2_read_rows:
        return (
            {
                "l2_mhz": {"value": int(work_prof["l2_mhz"]["value"]), "unit": "MHz", "source": "assumption", "evidence": ""},
                "sm_sectors_per_cycle": {"value": 1, "unit": "count", "source": "assumption", "evidence": ""},
            },
            {"skipped": "no L2-resident read_stream calibration rows"},
        )

    ordered = sorted(
        l2_read_rows,
        key=lambda r: (int(r["params"]["ctas"]) * int(r["params"]["warps"]), int(r["params"]["ctas"])),
    )
    anchors = [ordered[0], ordered[-1]] if len(ordered) >= 2 else ordered

    core_mhz = int(work_prof["core_mhz"]["value"])
    mhz_grid = sorted({m for m in (1500, 1800, 2000, 2200, 2400, 2600, min(5000, core_mhz)) if 100 <= m <= 5000})

    coarse_tasks: list[tuple[tuple[int, int], Mapping[str, Any], Mapping[str, Any]]] = []
    for sm_sec in (1, 2, 4):
        for l2_m in mhz_grid:
            p_cand = _json_copy(work_prof)
            p_cand["l2_mhz"]["value"] = l2_m
            p_cand["sm_sectors_per_cycle"]["value"] = sm_sec
            for row in anchors:
                coarse_tasks.append(((l2_m, sm_sec), row, p_cand))

    coarse_grouped = _records_from_batch(
        _run_mirror_batch(coarse_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
        mirror_cache,
    )
    best_pair = (min(5000, max(100, int(work_prof["l2_mhz"]["value"]))), 1)
    best_mape = float("inf")
    coarse_results: list[dict[str, Any]] = []
    for (l2_m, sm_sec), recs in sorted(coarse_grouped.items(), key=lambda item: (item[0][1], item[0][0])):
        m = common.mape(recs)
        coarse_results.append({"l2_mhz": l2_m, "sm_sectors_per_cycle": sm_sec, "mape_pct": m})
        if m < best_mape:
            best_mape = m
            best_pair = (l2_m, sm_sec)

    best_l2_mhz, best_sm_sec = best_pair
    fine_cands = sorted(
        {
            max(100, min(5000, best_l2_mhz + delta))
            for delta in (-100, -50, 0, 50, 100)
        }
        | set(mhz_grid)
    )
    fine_tasks: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
    for l2_m in fine_cands:
        p_cand = _json_copy(work_prof)
        p_cand["l2_mhz"]["value"] = l2_m
        p_cand["sm_sectors_per_cycle"]["value"] = best_sm_sec
        for row in l2_read_rows:
            fine_tasks.append((l2_m, row, p_cand))

    fine_grouped = _records_from_batch(
        _run_mirror_batch(fine_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
        mirror_cache,
    )
    fine_best_mhz = best_l2_mhz
    fine_best_mape = float("inf")
    for l2_m, recs in sorted(fine_grouped.items()):
        m = common.mape(recs)
        if m < fine_best_mape:
            fine_best_mape = m
            fine_best_mhz = int(l2_m)

    cids = ", ".join(r["config_id"] for r in l2_read_rows)
    entries = {
        "l2_mhz": {
            "value": int(fine_best_mhz),
            "unit": "MHz",
            "source": "fit",
            "evidence": f"L2 read_stream ({cids}) in {run_id} (MAPE={fine_best_mape:.2f}%)",
        },
        "sm_sectors_per_cycle": {
            "value": int(best_sm_sec),
            "unit": "count",
            "source": "fit",
            "evidence": f"L2 read_stream ({cids}) in {run_id}",
        },
    }
    diag = {
        "fitted_l2_mhz": fine_best_mhz,
        "fitted_sm_sectors_per_cycle": best_sm_sec,
        "l2_read_mape_pct": fine_best_mape,
        "coarse_grid": coarse_results,
    }
    return entries, diag


def _fit_lsu_interval(
    mem_rows: list[Mapping[str, Any]],
    work_prof: dict[str, Any],
    run_id: str,
    engine_path: Path,
    mirror_cache: dict[str, dict[str, Any]],
    jobs: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    by_id = {r["config_id"]: r for r in mem_rows}
    anchor_ids = [
        "chase_mib16_b1_w1_d1",
        "chase_mib16_b1_w1_d8",
        "chase_mib16_b1_w32_d4",
        "chase_mib16_b1_w32_d8",
        "chase_mib16_b170_w8_d8",
    ]
    anchors = [by_id[cid] for cid in anchor_ids if cid in by_id]
    if not any(int(r["params"]["burst"]) > 1 for r in anchors):
        anchors = [
            r
            for r in mem_rows
            if r["subprobe"] == "ptr_chase_loaded" and int(r["params"]["footprint_mib"]) <= 32
        ]

    if not anchors or not any(int(r["params"]["burst"]) > 1 for r in anchors):
        return (
            {
                "value": {"scope": "partition", "count": 1, "interval": 1, "latency": 4},
                "unit": "table",
                "source": "assumption",
                "evidence": "",
            },
            {"skipped": "no multi-burst L2 loaded pointer-chase calibration rows"},
        )

    tasks: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
    for iv in (1, 2, 4, 5, 6, 8):
        p_cand = _json_copy(work_prof)
        p_cand["units"]["value"]["lsu"] = {
            "scope": "partition",
            "count": 1,
            "interval": iv,
            "latency": max(4, iv),
        }
        for row in anchors:
            tasks.append((iv, row, p_cand))

    grouped = _records_from_batch(
        _run_mirror_batch(tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
        mirror_cache,
    )
    best_iv = 1
    best_mape = float("inf")
    sweep_diag: list[dict[str, Any]] = []
    for iv, recs in sorted(grouped.items()):
        m = common.mape(recs)
        mx = common.max_abs_error_pct(recs)
        sweep_diag.append({"interval": iv, "mape_pct": m, "max_abs_error_pct": mx})
        if m < best_mape:
            best_mape = m
            best_iv = int(iv)

    ev = (
        f"ptr_chase_loaded 16 MiB burst sweep ({', '.join(r['config_id'] for r in anchors)}) "
        f"in {run_id} (anchor MAPE={best_mape:.2f}%)"
    )
    entry = {
        "value": {
            "scope": "partition",
            "count": 1,
            "interval": int(best_iv),
            "latency": max(4, int(best_iv)),
        },
        "unit": "table",
        "source": "fit",
        "evidence": ev,
    }
    return entry, {"fitted_interval": best_iv, "candidates": sweep_diag}


def _fit_dram_service_and_latency(
    mem_rows: list[Mapping[str, Any]],
    work_prof: dict[str, Any],
    run_id: str,
    engine_path: Path,
    mirror_cache: dict[str, dict[str, Any]],
    jobs: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    by_id = {r["config_id"]: r for r in mem_rows}
    core_mhz = float(work_prof["core_mhz"]["value"])
    dram_channels = int(work_prof["dram_channels"]["value"])
    dram_mhz = float(work_prof["dram_mhz"]["value"])

    # Physical GDDR7 pin peak floor: each 32-bit channel is 4 B wide, DDR data rate = 2x clocks.mem.
    pin_peak_gbps = (dram_mhz / 1000.0) * 2.0 * (dram_channels * 4.0)
    pin_floor_cyc = 0.98 * (dram_channels * 32.0 * core_mhz) / max(1e-6, 1000.0 * pin_peak_gbps)
    min_svc_q16 = max(1, int(round(pin_floor_cyc * Q16)))

    unloaded_dram = [
        r
        for r in mem_rows
        if r["subprobe"] == "ptr_chase_unloaded" and int(r["params"]["footprint_kib"]) > 98304
    ]
    unloaded_l2 = [
        r
        for r in mem_rows
        if r["subprobe"] == "ptr_chase_unloaded" and int(r["params"]["footprint_kib"]) <= 32768
    ]
    if unloaded_dram and unloaded_l2:
        med_dram_lat = statistics.median(float(r["median"]) for r in unloaded_dram)
        med_l2_lat = statistics.median(float(r["median"]) for r in unloaded_l2)
        init_lat_cyc = max(1, int(round(med_dram_lat - med_l2_lat - 2)))
    else:
        init_lat_cyc = max(1, int(work_prof["dram_latency_q16"]["value"]) // Q16)

    p_init = _json_copy(work_prof)
    p_init["dram_latency_q16"]["value"] = init_lat_cyc * Q16

    sat_anchor_ids = [
        "read_cg_mib512_c170_w16",
        "read_cg_mib512_c340_w8",
        "read_cg_mib512_c340_w16",
        "copy_u4_mib256_c340_w8",
        "copy_u4_mib256_c170_w32",
        "copy_u4_mib512_c170_w8",
        "store_wb_u4_mib256_c170_w8",
        "store_wb_u4_mib512_c340_w8",
        "writeback_dirty64_read128",
        "writeback_dirty96_read128",
    ]
    sat_anchors = [by_id[cid] for cid in sat_anchor_ids if cid in by_id]
    if not sat_anchors:
        sat_anchors = [
            r
            for r in mem_rows
            if r["subprobe"] in ("read_stream", "copy_kernel", "dirty_evict_contrast", "store_stream")
            and int(r["params"].get("size_mib", r["params"].get("read_mib", 0))) > 96
        ][:4]

    dram_read_peak = [
        float(r["median"])
        for r in mem_rows
        if r["subprobe"] == "read_stream" and int(r["params"]["size_mib"]) > 96
    ]
    if dram_read_peak:
        peak_gbps = max(dram_read_peak)
        svc_est_cyc = max(pin_floor_cyc, (dram_channels * 32.0 * core_mhz) / (1000.0 * peak_gbps))
    else:
        svc_est_cyc = pin_floor_cyc

    best_l2_mshrs = int(p_init["l2_mshrs"]["value"])
    best_sm_queue = int(p_init["sm_queue_sectors"]["value"])
    mshr_constrained = False
    mshr_diag: list[dict[str, Any]] = []
    mshr_anchor_ids = ["read_cg_mib512_c170_w8", "read_cg_mib512_c170_w16", "read_cg_mib512_c340_w16"]
    mshr_anchors = [by_id[cid] for cid in mshr_anchor_ids if cid in by_id]
    if MAX_L2_MSHRS >= 512 and len(mshr_anchors) >= 2:
        mq_cands = [(192, 64), (256, 64), (256, 128), (384, 64), (384, 128), (512, 128), (512, 256)]
        mq_tasks: list[tuple[tuple[int, int], Mapping[str, Any], Mapping[str, Any]]] = []
        for msh, smq in mq_cands:
            p_cand = _json_copy(p_init)
            p_cand["l2_mshrs"]["value"] = msh
            p_cand["sm_queue_sectors"]["value"] = smq
            p_cand["dram_service_q16"]["value"] = max(min_svc_q16, int(round(svc_est_cyc * Q16)))
            if USES_DRAM_ROW_WINDOW:
                p_cand["dram_row_window"]["value"] = 128
            for row in mshr_anchors:
                mq_tasks.append(((msh, smq), row, p_cand))
        mq_grouped = _records_from_batch(
            _run_mirror_batch(mq_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
            mirror_cache,
        )
        base_m = None
        best_mq_m = float("inf")
        for (msh, smq), recs in sorted(mq_grouped.items()):
            m = common.mape(recs)
            mshr_diag.append({"l2_mshrs": msh, "sm_queue_sectors": smq, "mape_pct": m})
            if (msh, smq) == (192, 64):
                base_m = m
            if m < best_mq_m - 0.5:
                best_mq_m = m
                best_l2_mshrs, best_sm_queue = int(msh), int(smq)
        if base_m is not None and (base_m - best_mq_m) >= 0.5:
            mshr_constrained = True
    p_init["l2_mshrs"]["value"] = best_l2_mshrs
    p_init["sm_queue_sectors"]["value"] = best_sm_queue

    # Fit l2_writeback_entries from saturated write-back anchors (store/copy/dirty) at physical DRAM saturation.
    wb_fit_ids = [
        "store_wb_u4_mib256_c170_w8",
        "store_wb_u4_mib512_c340_w8",
        "copy_u4_mib256_c170_w8",
        "copy_u4_mib512_c170_w8",
        "copy_u4_mib768_c170_w8",
        "copy_u4_mib256_c340_w8",
        "writeback_dirty64_read128",
        "writeback_dirty96_read128",
    ]
    wb_anchors = [by_id[cid] for cid in wb_fit_ids if cid in by_id]
    if not wb_anchors:
        wb_anchors = [
            r
            for r in mem_rows
            if (
                (
                    r["subprobe"] in ("store_stream", "copy_kernel", "copy_geometry")
                    and int(r["params"].get("size_mib", 0)) >= 256
                )
                or (r["subprobe"] == "dirty_evict_contrast" and int(r["params"].get("dirty_mib", 0)) > 0)
            )
        ][:4]

    wb_cands = (128, 192, 256, 384)
    best_wb = int(p_init["l2_writeback_entries"]["value"])
    best_wb_mape: float | None = None
    wb_constrained = False
    wb_diag: list[dict[str, Any]] = []
    if wb_anchors:
        wb_tasks: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
        for wb_val in wb_cands:
            p_cand = _json_copy(p_init)
            p_cand["l2_writeback_entries"]["value"] = wb_val
            p_cand["dram_service_q16"]["value"] = max(min_svc_q16, int(round(svc_est_cyc * Q16)))
            if USES_DRAM_ROW_WINDOW:
                p_cand["dram_row_window"]["value"] = 128
            for row in wb_anchors:
                wb_tasks.append((wb_val, row, p_cand))
        wb_grouped = _records_from_batch(
            _run_mirror_batch(wb_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
            mirror_cache,
        )
        scored_wb: list[tuple[float, int]] = []
        for wb_val, recs in sorted(wb_grouped.items()):
            m = common.mape(recs)
            wb_diag.append({"l2_writeback_entries": wb_val, "mape_pct": m})
            scored_wb.append((m, int(wb_val)))
        if scored_wb:
            best_wb_m = min(x[0] for x in scored_wb)
            worst_wb_m = max(x[0] for x in scored_wb)
            near_wb = [x for x in scored_wb if x[0] <= best_wb_m + 0.2]
            chosen_m, best_wb = min(near_wb, key=lambda x: x[1])[0], min(near_wb, key=lambda x: x[1])[1]
            best_wb_mape = chosen_m
            wb_constrained = (worst_wb_m - best_wb_m) >= 0.5
    p_init["l2_writeback_entries"]["value"] = best_wb

    best_svc_q16 = max(min_svc_q16, int(round(svc_est_cyc * Q16)))
    best_svc_mape: float | None = None
    svc_candidates_diag: list[dict[str, Any]] = []
    if sat_anchors:
        fast_ids = [
            "read_cg_mib512_c340_w16",
            "read_cg_mib512_c170_w16",
            "read_cg_mib512_c340_w8",
            "copy_u4_mib256_c170_w8",
            "store_wb_u4_mib256_c170_w8",
            "store_wb_u4_mib512_c340_w8",
            "writeback_dirty64_read128",
            "writeback_dirty96_read128",
        ]
        fast_anchors = [by_id[cid] for cid in fast_ids if cid in by_id] or sat_anchors
        svc_grid = sorted(
            {
                max(min_svc_q16, int(round(c * Q16)))
                for c in (pin_floor_cyc, svc_est_cyc, svc_est_cyc + 0.02, svc_est_cyc + 0.05)
            }
        )
        coarse_tasks: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
        for cand_q16 in svc_grid:
            p_cand = _json_copy(p_init)
            p_cand["dram_service_q16"]["value"] = cand_q16
            if USES_DRAM_ROW_WINDOW:
                p_cand["dram_row_window"]["value"] = 128
            for row in fast_anchors:
                coarse_tasks.append((cand_q16, row, p_cand))

        coarse_grouped = _records_from_batch(
            _run_mirror_batch(coarse_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
            mirror_cache,
        )
        best_coarse_mape = float("inf")
        for cand_q16, recs in sorted(coarse_grouped.items()):
            m = common.mape(recs)
            svc_candidates_diag.append(
                {"dram_service_q16": cand_q16, "cyc_per_sector": cand_q16 / Q16, "fast_mape_pct": m}
            )
            if m < best_coarse_mape:
                best_coarse_mape = m
                best_svc_q16 = int(cand_q16)

    # Fit dram_row_miss_q16 from scattered DRAM pointer-chase probes (fast ~3-10s mirrors).
    scattered_ids = [
        "chase_mib512_b170_w16_d8",
        "chase_mib512_b170_w8_d8",
        "chase_mib512_b170_w16_d4",
        "chase_mib512_b170_w8_d4",
    ]
    scattered_anchors = [by_id[cid] for cid in scattered_ids if cid in by_id]
    if not scattered_anchors:
        scattered_anchors = [
            r
            for r in mem_rows
            if r["subprobe"] == "ptr_chase_loaded"
            and int(r["params"]["footprint_mib"]) > 96
            and int(r["params"]["blocks"]) >= 16
            and int(r["params"]["burst"]) >= 4
        ][:3]

    best_banks = int(p_init["dram_banks"]["value"])
    best_row_bytes = int(p_init["dram_row_bytes"]["value"])
    best_row_window = int(p_init["dram_row_window"]["value"]) if USES_DRAM_ROW_WINDOW else 0
    best_rm_q16 = int(p_init["dram_row_miss_q16"]["value"])
    best_rm_mape: float | None = None
    rm_diag: dict[str, Any] = {}
    if scattered_anchors:
        rm_grid = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
        rm_tasks: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
        for rm_c in rm_grid:
            cand_rm_q16 = int(round(rm_c * Q16))
            p_cand = _json_copy(p_init)
            p_cand["dram_service_q16"]["value"] = best_svc_q16
            p_cand["dram_row_miss_q16"]["value"] = cand_rm_q16
            if USES_DRAM_ROW_WINDOW:
                p_cand["dram_row_window"]["value"] = 128
            for row in scattered_anchors:
                rm_tasks.append((cand_rm_q16, row, p_cand))
        rm_grouped = _records_from_batch(
            _run_mirror_batch(rm_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
            mirror_cache,
        )
        best_rm_mape = float("inf")
        rm_coarse_list: list[dict[str, Any]] = []
        for cand_rm_q16, recs in sorted(rm_grouped.items()):
            m = common.mape(recs)
            rm_coarse_list.append(
                {"dram_row_miss_q16": cand_rm_q16, "cyc": cand_rm_q16 / Q16, "mape_pct": m}
            )
            if m < best_rm_mape:
                best_rm_mape = m
                best_rm_q16 = int(cand_rm_q16)
        rm_diag["coarse"] = rm_coarse_list

    # Fit dram_row_window (FR-FCFS row-hit batching) from contiguous + dirty contrast + scattered chase.
    rw_constrained = False
    rw_diag: list[dict[str, Any]] = []
    rw_anchor_ids = [
        "read_cg_mib512_c170_w16",
        "read_cg_mib512_c340_w16",
        "copy_u4_mib256_c170_w8",
        "writeback_dirty0_read128",
        "writeback_dirty96_read128",
        "chase_mib512_b170_w16_d8",
    ]
    rw_anchors = [by_id[cid] for cid in rw_anchor_ids if cid in by_id]
    if USES_DRAM_ROW_WINDOW and len(rw_anchors) >= 3:
        rw_tasks: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
        for rw_val in (0, 32, 64, 128, 256, 512):
            p_cand = _json_copy(p_init)
            p_cand["dram_service_q16"]["value"] = best_svc_q16
            p_cand["dram_row_miss_q16"]["value"] = best_rm_q16
            p_cand["dram_row_window"]["value"] = rw_val
            for row in rw_anchors:
                rw_tasks.append((rw_val, row, p_cand))
        rw_grouped = _records_from_batch(
            _run_mirror_batch(rw_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
            mirror_cache,
        )
        scored_rw: list[tuple[float, int]] = []
        for rw_val, recs in sorted(rw_grouped.items()):
            m = common.mape(recs)
            rw_diag.append({"dram_row_window": rw_val, "mape_pct": m})
            scored_rw.append((m, int(rw_val)))
        if scored_rw:
            best_rw_m = min(x[0] for x in scored_rw)
            worst_rw_m = max(x[0] for x in scored_rw)
            near_rw = [x for x in scored_rw if x[0] <= best_rw_m + 0.3]
            best_row_window = min(near_rw, key=lambda x: x[1])[1]
            rw_constrained = (worst_rw_m - best_rw_m) >= 0.5

    # Select (dram_banks, dram_row_bytes) across documented GDDR7 physical bank/page candidates.
    geom_anchor_ids = [
        "stride_stride_256_mib128",
        "stride_stride_4096_mib128",
        "chase_mib512_b170_w16_d8",
        "read_cg_mib512_c170_w16",
        "writeback_dirty0_read128",
    ]
    row_geom_anchors = [by_id[cid] for cid in geom_anchor_ids if cid in by_id]
    has_stride_geom = "stride_stride_256_mib128" in by_id
    geom_constrained = False
    banks_constrained = False
    geom_diag: list[dict[str, Any]] = []
    if has_stride_geom and row_geom_anchors:
        geom_candidates = [
            (16, 1024),
            (16, 2048),
            (16, 4096),
            (32, 1024),
            (32, 2048),
            (32, 4096),
        ]
        geom_tasks: list[tuple[tuple[int, int], Mapping[str, Any], Mapping[str, Any]]] = []
        for cand_b, cand_rb in geom_candidates:
            p_cand = _json_copy(p_init)
            p_cand["dram_service_q16"]["value"] = best_svc_q16
            p_cand["dram_row_miss_q16"]["value"] = best_rm_q16
            p_cand["dram_banks"]["value"] = cand_b
            p_cand["dram_row_bytes"]["value"] = cand_rb
            if USES_DRAM_ROW_WINDOW:
                p_cand["dram_row_window"]["value"] = best_row_window
            for row in row_geom_anchors:
                geom_tasks.append(((cand_b, cand_rb), row, p_cand))
        geom_grouped = _records_from_batch(
            _run_mirror_batch(geom_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
            mirror_cache,
        )
        scored_geom: list[tuple[float, int, int]] = []
        for (cand_b, cand_rb), recs in sorted(geom_grouped.items()):
            m = common.mape(recs)
            geom_diag.append({"dram_banks": cand_b, "dram_row_bytes": cand_rb, "mape_pct": m})
            scored_geom.append((m, cand_b, cand_rb))
        if scored_geom:
            best_m = min(x[0] for x in scored_geom)
            worst_m = max(x[0] for x in scored_geom)
            # Prefer JEDEC GDDR7 16 banks when candidates tie within 0.5 percentage points.
            near_best = [x for x in scored_geom if x[0] <= best_m + 0.5]
            j_pref = [x for x in near_best if x[1] == 16]
            chosen = min(j_pref or near_best, key=lambda x: (x[0], abs(x[2] - 2048)))
            best_banks, best_row_bytes = int(chosen[1]), int(chosen[2])
            geom_constrained = (worst_m - best_m) >= 0.5
            best_16_m = min((x[0] for x in scored_geom if x[1] == 16), default=float("inf"))
            best_non16_m = min((x[0] for x in scored_geom if x[1] != 16), default=float("inf"))
            banks_constrained = abs(best_non16_m - best_16_m) >= 0.5

    # Jointly refine dram_service_q16 (respecting >= min_svc_q16 pin floor) and dram_row_miss_q16.
    joint_anchors = fast_anchors if sat_anchors else []
    if joint_anchors:
        svc_joint_grid = sorted(
            {
                max(min_svc_q16, best_svc_q16 + int(round(d * Q16)))
                for d in (-0.04, -0.02, 0.0, 0.02, 0.04, 0.06)
            }
        )
        svc_joint_tasks: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
        for cand_q16 in svc_joint_grid:
            p_cand = _json_copy(p_init)
            p_cand["dram_service_q16"]["value"] = cand_q16
            p_cand["dram_banks"]["value"] = best_banks
            p_cand["dram_row_bytes"]["value"] = best_row_bytes
            p_cand["dram_row_miss_q16"]["value"] = best_rm_q16
            if USES_DRAM_ROW_WINDOW:
                p_cand["dram_row_window"]["value"] = best_row_window
            for row in joint_anchors:
                svc_joint_tasks.append((cand_q16, row, p_cand))
        svc_joint_grouped = _records_from_batch(
            _run_mirror_batch(svc_joint_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
            mirror_cache,
        )
        best_joint_mape = float("inf")
        joint_diag: list[dict[str, Any]] = []
        for cand_q16, recs in sorted(svc_joint_grouped.items()):
            m = common.mape(recs)
            joint_diag.append({"dram_service_q16": cand_q16, "cyc_per_sector": cand_q16 / Q16, "anchor_mape_pct": m})
            if m < best_joint_mape:
                best_joint_mape = m
                best_svc_q16 = int(cand_q16)
        best_svc_mape = best_joint_mape
        svc_candidates_diag = joint_diag

    # Re-check l2_writeback_entries once final dram_service_q16, bank/row geometry, and row window are known.
    if wb_anchors and joint_anchors:
        wb_refine_tasks: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
        for wb_val in wb_cands:
            p_cand = _json_copy(p_init)
            p_cand["l2_writeback_entries"]["value"] = wb_val
            p_cand["dram_service_q16"]["value"] = best_svc_q16
            p_cand["dram_banks"]["value"] = best_banks
            p_cand["dram_row_bytes"]["value"] = best_row_bytes
            p_cand["dram_row_miss_q16"]["value"] = best_rm_q16
            if USES_DRAM_ROW_WINDOW:
                p_cand["dram_row_window"]["value"] = best_row_window
            for row in wb_anchors:
                wb_refine_tasks.append((wb_val, row, p_cand))
        wb_ref_grouped = _records_from_batch(
            _run_mirror_batch(wb_refine_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
            mirror_cache,
        )
        wb_diag = []
        scored_wb_ref: list[tuple[float, int]] = []
        for wb_val, recs in sorted(wb_ref_grouped.items()):
            m = common.mape(recs)
            wb_diag.append({"l2_writeback_entries": wb_val, "mape_pct": m})
            scored_wb_ref.append((m, int(wb_val)))
        if scored_wb_ref:
            best_wb_m = min(x[0] for x in scored_wb_ref)
            worst_wb_m = max(x[0] for x in scored_wb_ref)
            near_wb = [x for x in scored_wb_ref if x[0] <= best_wb_m + 0.2]
            chosen_wb = min(near_wb, key=lambda x: x[1])
            best_wb_mape, best_wb = float(chosen_wb[0]), int(chosen_wb[1])
            wb_constrained = (worst_wb_m - best_wb_m) >= 0.5
        p_init["l2_writeback_entries"]["value"] = best_wb

    if scattered_anchors:
        rm_fine_tasks: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
        for d_q16 in (-26214, -13107, 0, 13107, 26214):
            cand_rm_q16 = max(0, best_rm_q16 + d_q16)
            p_cand = _json_copy(p_init)
            p_cand["dram_service_q16"]["value"] = best_svc_q16
            p_cand["dram_banks"]["value"] = best_banks
            p_cand["dram_row_bytes"]["value"] = best_row_bytes
            p_cand["dram_row_miss_q16"]["value"] = cand_rm_q16
            if USES_DRAM_ROW_WINDOW:
                p_cand["dram_row_window"]["value"] = best_row_window
            for row in scattered_anchors:
                rm_fine_tasks.append((cand_rm_q16, row, p_cand))
        rm_fine_grouped = _records_from_batch(
            _run_mirror_batch(rm_fine_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
            mirror_cache,
        )
        best_rm_fine_mape = float("inf")
        for cand_rm_q16, recs in sorted(rm_fine_grouped.items()):
            m = common.mape(recs)
            if m < best_rm_fine_mape:
                best_rm_fine_mape = m
                best_rm_q16 = int(cand_rm_q16)
        best_rm_mape = best_rm_fine_mape
        rm_diag["fine_best_q16"] = best_rm_q16
        rm_diag["fine_mape_pct"] = best_rm_mape

    best_lat_q16 = init_lat_cyc * Q16
    lat_diag: dict[str, Any] = {"initial_lat_cyc": init_lat_cyc}
    if unloaded_dram:
        med_dram_lat = statistics.median(float(r["median"]) for r in unloaded_dram)
        base_l2_lat = (
            statistics.median(float(r["median"]) for r in unloaded_l2)
            if unloaded_l2
            else float(work_prof["rop_cycles"]["value"] + work_prof["return_cycles"]["value"])
        )
        est_lat_cyc = max(
            0,
            int(round(med_dram_lat - base_l2_lat - best_svc_q16 / Q16 - best_rm_q16 / Q16 - 2.0)),
        )
        anchor_dram = sorted(unloaded_dram, key=lambda r: int(r["params"]["footprint_kib"]))[len(unloaded_dram) // 2]
        lat_tasks: list[tuple[int, Mapping[str, Any], Mapping[str, Any]]] = []
        for dcyc in range(-6, 7):
            cand_lat_q16 = max(0, (est_lat_cyc + dcyc) * Q16)
            p_cand = _json_copy(p_init)
            p_cand["dram_service_q16"]["value"] = best_svc_q16
            p_cand["dram_banks"]["value"] = best_banks
            p_cand["dram_row_bytes"]["value"] = best_row_bytes
            p_cand["dram_row_miss_q16"]["value"] = best_rm_q16
            if USES_DRAM_ROW_WINDOW:
                p_cand["dram_row_window"]["value"] = best_row_window
            p_cand["dram_latency_q16"]["value"] = cand_lat_q16
            lat_tasks.append((cand_lat_q16, anchor_dram, p_cand))

        lat_grouped = _records_from_batch(
            _run_mirror_batch(lat_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
            mirror_cache,
        )
        best_lat_err = float("inf")
        for cand_lat_q16, recs in sorted(lat_grouped.items()):
            err = abs(recs[0]["predicted"] - med_dram_lat)
            if err < best_lat_err:
                best_lat_err = err
                best_lat_q16 = int(cand_lat_q16)
        lat_diag.update(
            {
                "dram_chase_median_cycles": med_dram_lat,
                "fitted_dram_latency_q16": best_lat_q16,
                "anchor_config_id": anchor_dram["config_id"],
            }
        )

    lat_src = "fit" if unloaded_dram else "assumption"
    lat_ev = (
        f"unloaded DRAM chase ({', '.join(r['config_id'] for r in unloaded_dram)}) in {run_id}"
        if unloaded_dram
        else ""
    )
    svc_src = "fit" if joint_anchors else "assumption"
    svc_ev = (
        f"saturated contiguous DRAM anchors ({', '.join(r['config_id'] for r in joint_anchors)}) in {run_id} "
        f"(floor >= {pin_floor_cyc:.3f} cyc/sector, anchor MAPE={best_svc_mape:.2f}%)"
        if (joint_anchors and best_svc_mape is not None)
        else ""
    )
    rm_src = "fit" if (scattered_anchors and best_rm_mape is not None) else "assumption"
    rm_ev = (
        f"scattered DRAM chase ({', '.join(r['config_id'] for r in scattered_anchors)}) in {run_id} "
        f"(anchor MAPE={best_rm_mape:.2f}%)"
        if (scattered_anchors and best_rm_mape is not None)
        else ""
    )
    if geom_constrained and row_geom_anchors:
        banks_src = "fit" if (best_banks != 16 or banks_constrained) else "assumption"
        banks_ev = (
            f"JEDEC JESD239 GDDR7 16 banks/channel verified on {', '.join(r['config_id'] for r in row_geom_anchors)} in {run_id}"
            if best_banks == 16 and banks_constrained
            else (
                "JEDEC JESD239 GDDR7 16 banks/channel (tied within 0.5% with 32 banks)"
                if best_banks == 16
                else f"selected over {', '.join(r['config_id'] for r in row_geom_anchors)} in {run_id}"
            )
        )
        rb_src = "fit"
        rb_ev = f"stride/scattered DRAM row-miss anchors ({', '.join(r['config_id'] for r in row_geom_anchors)}) in {run_id}"
    else:
        banks_src = "assumption"
        banks_ev = "JEDEC JESD239 GDDR7 16 banks per channel (swept 8..32)"
        rb_src = "assumption"
        rb_ev = "JEDEC JESD239 GDDR7 2 KiB row/page size (swept 1024..8192 B)"

    entries: dict[str, dict[str, Any]] = {
        "dram_latency_q16": {
            "value": int(best_lat_q16),
            "unit": "q16_cycles",
            "source": lat_src,
            "evidence": lat_ev,
        },
        "dram_service_q16": {
            "value": int(best_svc_q16),
            "unit": "q16_cycles",
            "source": svc_src,
            "evidence": svc_ev,
        },
        "dram_banks": {
            "value": int(best_banks),
            "unit": "count",
            "source": banks_src,
            "evidence": banks_ev,
        },
        "dram_row_bytes": {
            "value": int(best_row_bytes),
            "unit": "bytes",
            "source": rb_src,
            "evidence": rb_ev,
        },
        "dram_row_miss_q16": {
            "value": int(best_rm_q16),
            "unit": "q16_cycles",
            "source": rm_src,
            "evidence": rm_ev,
        },
        "l2_mshrs": {
            "value": int(best_l2_mshrs),
            "unit": "count",
            "source": "fit" if mshr_constrained else "assumption",
            "evidence": (
                f"read_cg_mib512 w8/w16 queue sweep ({', '.join(r['config_id'] for r in mshr_anchors)}) in {run_id}"
                if mshr_constrained
                else f"Architectural MSHR budget per partition (swept across 64..{MAX_L2_MSHRS})"
            ),
        },
        "sm_queue_sectors": {
            "value": int(best_sm_queue),
            "unit": "count",
            "source": "fit" if mshr_constrained else "assumption",
            "evidence": (
                f"read_cg_mib512 w8/w16 queue sweep ({', '.join(r['config_id'] for r in mshr_anchors)}) in {run_id}"
                if mshr_constrained
                else "SM request port queue capacity >= 32 (swept across 32..256)"
            ),
        },
        "l2_writeback_entries": {
            "value": int(best_wb),
            "unit": "count",
            "source": "fit" if wb_constrained else "assumption",
            "evidence": (
                f"saturated store/copy/dirty write-back anchors ({', '.join(r['config_id'] for r in wb_anchors)}) in {run_id} (anchor MAPE={best_wb_mape:.2f}%)"
                if (wb_constrained and best_wb_mape is not None)
                else "Per-partition dirty write-back buffer capacity (swept across 16..512)"
            ),
        },
    }
    if USES_DRAM_ROW_WINDOW:
        entries["dram_row_window"] = {
            "value": int(best_row_window),
            "unit": "count",
            "source": "fit" if rw_constrained else "assumption",
            "evidence": (
                f"FR-FCFS row-hit window fit over {', '.join(r['config_id'] for r in rw_anchors)} in {run_id}"
                if rw_constrained
                else "Per-channel FR-FCFS row-hit batching window (swept 0..512)"
            ),
        }

    diag = {
        "pin_floor_cyc_per_sector": pin_floor_cyc,
        "latency": lat_diag,
        "service": {
            "initial_est_cyc_per_sector": svc_est_cyc,
            "fitted_dram_service_q16": best_svc_q16,
            "fitted_cyc_per_sector": best_svc_q16 / Q16,
            "anchor_mape_pct": best_svc_mape,
            "coarse_candidates": svc_candidates_diag,
        },
        "row_miss": rm_diag,
        "row_window": {"chosen": best_row_window, "constrained": rw_constrained, "candidates": rw_diag},
        "writeback": {"chosen": best_wb, "constrained": wb_constrained, "candidates": wb_diag},
        "mshr_queue": {"chosen_l2_mshrs": best_l2_mshrs, "chosen_sm_queue_sectors": best_sm_queue, "constrained": mshr_constrained, "candidates": mshr_diag},
        "bank_row_geometry": {
            "chosen_banks": best_banks,
            "chosen_row_bytes": best_row_bytes,
            "constrained": geom_constrained,
            "candidates": geom_diag,
        },
    }
    return entries, diag


def _build_sweeps(
    mem_rows: list[Mapping[str, Any]],
    profile: dict[str, Any],
    rop_ret_sum: int,
    engine_path: Path,
    mirror_cache: dict[str, dict[str, Any]],
    jobs: int,
) -> list[dict[str, Any]]:
    by_id = {r["config_id"]: r for r in mem_rows}

    rep_ids = [
        "chase_kib16384_b1_w1_d1",
        "chase_kib262144_b1_w1_d1",
        "chase_mib16_b1_w1_d1",
        "chase_mib16_b1_w1_d8",
        "chase_mib16_b1_w32_d8",
        "chase_mib512_b1_w1_d1",
        "read_cg_mib16_c170_w4",
        "copy_u4_mib16_c170_w8",
        "l2hash_spread_all",
        "l2hash_linear_p0",
        "merge_same_sector_w32",
        "merge_distinct_sectors_w32",
    ]
    rep_rows = [by_id[cid] for cid in rep_ids if cid in by_id]
    if not rep_rows:
        rep_rows = [r for r in mem_rows if mirror_cache[r["config_id"]]["status"] == "ok"][:10]

    heavy_l2_ids = ["read_cg_mib16_c170_w4", "read_cg_mib16_c170_w16", "read_cg_mib16_c340_w16"]
    l2_read_sub = [by_id[cid] for cid in heavy_l2_ids if cid in by_id] or [
        r for r in rep_rows if r["subprobe"] == "read_stream" and int(r["params"]["size_mib"]) <= 96
    ]
    mshr_sub = [r for r in mem_rows if r["subprobe"] == "l2_mshr_merge"] or rep_rows
    same_sec_sub = [
        r for r in mem_rows if r["subprobe"] == "l2_mshr_merge" and r["params"]["mode"] == "same_sector"
    ] or rep_rows
    chase16_sub = [
        r for r in rep_rows if r["subprobe"] == "ptr_chase_loaded" and int(r["params"]["footprint_mib"]) <= 32
    ] or rep_rows
    wb_ids = ["store_wb_u4_mib256_c170_w8", "copy_u4_mib256_c170_w8", "writeback_dirty96_read128"]
    wb_sub = [by_id[cid] for cid in wb_ids if cid in by_id] or rep_rows
    scattered_ids = ["chase_mib512_b170_w16_d8", "chase_mib512_b170_w8_d8", "read_cg_mib512_c170_w16", "writeback_dirty0_read128"]
    dram_row_sub = [by_id[cid] for cid in scattered_ids if cid in by_id] or rep_rows

    # Plan all sweep evaluations into one deterministic parallel batch.
    # Task tag: (sweep_name, value_key, subset_name)
    all_tasks: list[tuple[tuple[str, Any, str], Mapping[str, Any], Mapping[str, Any]]] = []
    sweep_specs: list[dict[str, Any]] = []

    def add_point_tasks(
        sw_name: str,
        val_key: Any,
        p_cand: dict[str, Any],
        extra_subset_name: str | None = None,
        extra_rows: list[Mapping[str, Any]] | None = None,
    ) -> None:
        # Note: for l2_lookup_queue=8, skip l2hash_linear_p0 if huge, or run cleanly in parallel (takes <5s on 44 cores).
        for row in rep_rows:
            all_tasks.append(((sw_name, val_key, "rep"), row, p_cand))
        if extra_subset_name and extra_rows:
            seen = {r["config_id"] for r in rep_rows}
            for row in extra_rows:
                if row["config_id"] not in seen:
                    all_tasks.append(((sw_name, val_key, extra_subset_name), row, p_cand))

    # 1. rop_cycles vs return_cycles split
    split_fracs = [0.25, 0.5, 0.75]
    split_meta: dict[float, tuple[int, int]] = {}
    for frac in split_fracs:
        rop_c = int(round(rop_ret_sum * frac))
        ret_c = rop_ret_sum - rop_c
        split_meta[frac] = (rop_c, ret_c)
        p_cand = _json_copy(profile)
        p_cand["rop_cycles"]["value"] = rop_c
        p_cand["return_cycles"]["value"] = ret_c
        add_point_tasks("rop_cycles_return_split", frac, p_cand)
    sweep_specs.append(
        {
            "param": "rop_cycles_return_split",
            "note": f"Fraction rop_cycles / (rop_cycles + return_cycles) at fixed sum={rop_ret_sum}",
            "values": split_fracs,
        }
    )

    # 2. l2_mhz sweep
    l2_vals = sorted(
        {
            1500,
            1800,
            2000,
            2200,
            2400,
            2600,
            int(profile["l2_mhz"]["value"]),
            int(profile["core_mhz"]["value"]),
        }
    )
    for val in l2_vals:
        p_cand = _json_copy(profile)
        p_cand["l2_mhz"]["value"] = val
        add_point_tasks("l2_mhz", val, p_cand, "l2_read", l2_read_sub)
    sweep_specs.append(
        {
            "param": "l2_mhz",
            "note": "L2 clock domain sensitivity across L2 bandwidth and representative calibration anchors",
            "values": l2_vals,
            "extra": ("l2_read", l2_read_sub, "l2_read_mape_pct"),
        }
    )

    # 3. l2_mshrs sweep
    mshr_vals = sorted({64, 128, 192, int(profile["l2_mshrs"]["value"]), MAX_L2_MSHRS})
    for val in mshr_vals:
        p_cand = _json_copy(profile)
        p_cand["l2_mshrs"]["value"] = val
        add_point_tasks("l2_mshrs", val, p_cand, "mshr", mshr_sub)
    sweep_specs.append(
        {
            "param": "l2_mshrs",
            "note": f"Per-partition outstanding miss entries (1..{MAX_L2_MSHRS})",
            "values": mshr_vals,
            "extra": ("mshr", mshr_sub, "l2_mshr_merge_mape_pct"),
        }
    )

    # 4. l2_merge_limit sweep
    merge_vals = sorted({8, 16, 32, 64, int(profile["l2_merge_limit"]["value"])})
    for val in merge_vals:
        p_cand = _json_copy(profile)
        p_cand["l2_merge_limit"]["value"] = val
        add_point_tasks("l2_merge_limit", val, p_cand, "same_sec", same_sec_sub)
    sweep_specs.append(
        {
            "param": "l2_merge_limit",
            "note": "Readers served per MSHR; swept across plausible range (8..96)",
            "values": merge_vals,
            "extra": ("same_sec", same_sec_sub, "same_sector_merge_mape_pct"),
        }
    )

    # 5. l2_lookup_queue sweep
    lq_vals = sorted({8, 16, int(profile["l2_lookup_queue"]["value"]), 64, 128})
    for val in lq_vals:
        p_cand = _json_copy(profile)
        p_cand["l2_lookup_queue"]["value"] = val
        add_point_tasks("l2_lookup_queue", val, p_cand, "l2_read", l2_read_sub)
    sweep_specs.append(
        {
            "param": "l2_lookup_queue",
            "note": "Per-partition L2 lookup queue capacity",
            "values": lq_vals,
            "extra": ("l2_read", l2_read_sub, "l2_read_mape_pct"),
        }
    )

    # 6. sm_queue_sectors sweep
    sq_vals = sorted({32, int(profile["sm_queue_sectors"]["value"]), 128, 256})
    for val in sq_vals:
        p_cand = _json_copy(profile)
        p_cand["sm_queue_sectors"]["value"] = val
        add_point_tasks("sm_queue_sectors", val, p_cand)
    sweep_specs.append(
        {
            "param": "sm_queue_sectors",
            "note": "SM request port sector queue depth (>= 32)",
            "values": sq_vals,
        }
    )

    # 7. units.lsu interval sweep
    lsu_vals = sorted({1, 2, 4, int(profile["units"]["value"]["lsu"]["interval"]), 6, 8})
    for val in lsu_vals:
        p_cand = _json_copy(profile)
        p_cand["units"]["value"]["lsu"] = {
            "scope": "partition",
            "count": 1,
            "interval": val,
            "latency": max(4, val),
        }
        add_point_tasks("units.lsu", val, p_cand, "chase16", chase16_sub)
    sweep_specs.append(
        {
            "param": "units.lsu",
            "note": "Partition-scoped LSU issue interval (cycles) across burst pointer-chase and streams",
            "values": lsu_vals,
            "extra": ("chase16", chase16_sub, "chase_l2_burst_mape_pct"),
        }
    )

    # 8. l2_writeback_entries sweep
    wb_vals = sorted({16, 32, 64, 96, 128, 192, 256, 384, 512, int(profile["l2_writeback_entries"]["value"])})
    for val in wb_vals:
        p_cand = _json_copy(profile)
        p_cand["l2_writeback_entries"]["value"] = val
        add_point_tasks("l2_writeback_entries", val, p_cand, "wb_sub", wb_sub)
    sweep_specs.append(
        {
            "param": "l2_writeback_entries",
            "note": "Per-partition dirty write-back buffer capacity (bounded by store/copy/dirty writebacks)",
            "values": wb_vals,
            "extra": ("wb_sub", wb_sub, "store_writeback_mape_pct"),
        }
    )

    # 9. dram_banks sweep
    bank_vals = sorted({8, 16, 32, 64, int(profile["dram_banks"]["value"])})
    for val in bank_vals:
        p_cand = _json_copy(profile)
        p_cand["dram_banks"]["value"] = val
        add_point_tasks("dram_banks", val, p_cand, "dram_row", dram_row_sub)
    sweep_specs.append(
        {
            "param": "dram_banks",
            "note": "Per-channel open-row DRAM bank count (JEDEC GDDR7 16 banks/channel)",
            "values": bank_vals,
            "extra": ("dram_row", dram_row_sub, "dram_row_anchors_mape_pct"),
        }
    )

    # 10. dram_row_bytes sweep
    rb_vals = sorted({1024, 2048, 4096, 8192, int(profile["dram_row_bytes"]["value"])})
    for val in rb_vals:
        p_cand = _json_copy(profile)
        p_cand["dram_row_bytes"]["value"] = val
        add_point_tasks("dram_row_bytes", val, p_cand, "dram_row", dram_row_sub)
    sweep_specs.append(
        {
            "param": "dram_row_bytes",
            "note": "DRAM open-row page size in bytes (power of two >= 128)",
            "values": rb_vals,
            "extra": ("dram_row", dram_row_sub, "dram_row_anchors_mape_pct"),
        }
    )

    if USES_SM_PORT_Q16:
        sm_port_sub = [
            r for r in rep_rows if r["subprobe"] in ("read_stream", "store_stream", "stride_perm")
        ] or rep_rows
        sec_vals = sorted({max(1, int(round(c * Q16))) for c in (0.25, 0.50, 0.75, 1.00, 1.25, 1.50)} | {int(profile["sm_sector_q16"]["value"])})
        for val in sec_vals:
            p_cand = _json_copy(profile)
            p_cand["sm_sector_q16"]["value"] = val
            add_point_tasks("sm_sector_q16", val, p_cand, "sm_port", sm_port_sub)
        sweep_specs.append(
            {
                "param": "sm_sector_q16",
                "note": "SM request port per-sector submission interval (q16 core cycles)",
                "values": sec_vals,
                "extra": ("sm_port", sm_port_sub, "sm_port_mape_pct"),
            }
        )

        line_vals = sorted({int(round(c * Q16)) for c in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)} | {int(profile["sm_line_q16"]["value"])})
        for val in line_vals:
            p_cand = _json_copy(profile)
            p_cand["sm_line_q16"]["value"] = val
            add_point_tasks("sm_line_q16", val, p_cand, "sm_port", sm_port_sub)
        sweep_specs.append(
            {
                "param": "sm_line_q16",
                "note": "Extra SM request port interval per distinct 128-byte line in a memory op",
                "values": line_vals,
                "extra": ("sm_port", sm_port_sub, "sm_port_mape_pct"),
            }
        )

    if USES_DRAM_ROW_WINDOW:
        rw_vals = sorted({0, 16, 32, 64, 128, 256, 512, int(profile["dram_row_window"]["value"])})
        for val in rw_vals:
            p_cand = _json_copy(profile)
            p_cand["dram_row_window"]["value"] = val
            add_point_tasks("dram_row_window", val, p_cand, "dram_row", dram_row_sub)
        sweep_specs.append(
            {
                "param": "dram_row_window",
                "note": "Per-channel FR-FCFS row-hit batching window (0..1024)",
                "values": rw_vals,
                "extra": ("dram_row", dram_row_sub, "dram_row_anchors_mape_pct"),
            }
        )

    grouped = _records_from_batch(
        _run_mirror_batch(all_tasks, engine_path=engine_path, jobs=jobs, mirror_cache=mirror_cache),
        mirror_cache,
    )

    sweeps: list[dict[str, Any]] = []
    for spec in sweep_specs:
        sw_name = spec["param"]
        effects: list[dict[str, Any]] = []
        extra = spec.get("extra")
        for val in spec["values"]:
            rep_recs = grouped.get((sw_name, val, "rep"), [])
            rec_by_id = {r["config_id"]: r for r in rep_recs}
            eff: dict[str, Any] = {
                "value": val,
                "calibration_mape_pct": common.mape(rep_recs) if rep_recs else 0.0,
                "max_abs_error_pct": common.max_abs_error_pct(rep_recs) if rep_recs else 0.0,
            }
            if sw_name == "rop_cycles_return_split":
                rop_c, ret_c = split_meta[float(val)]
                eff["rop_cycles"] = rop_c
                eff["return_cycles"] = ret_c
            if extra is not None:
                ex_name, ex_rows, ex_metric = extra
                ex_recs = list(grouped.get((sw_name, val, ex_name), []))
                for r in ex_rows:
                    if r["config_id"] in rec_by_id:
                        ex_recs.append(rec_by_id[r["config_id"]])
                if ex_recs:
                    eff[ex_metric] = common.mape(ex_recs)
                    if sw_name == "l2_merge_limit":
                        eff["same_sector_merge_max_pct"] = common.max_abs_error_pct(ex_recs)
                    if sw_name == "units.lsu":
                        eff["chase_l2_burst_max_pct"] = common.max_abs_error_pct(ex_recs)
            effects.append(eff)

        sweeps.append(
            {
                "param": sw_name,
                "note": spec["note"],
                "values": spec["values"],
                "effect_on_predictions": effects,
            }
        )
    return sweeps


def _render_run_section(
    *,
    run_id: str,
    fit_payload: Mapping[str, Any],
    residuals_payload: Mapping[str, Any],
) -> str:
    entries = fit_payload["entries"]
    diag = fit_payload["diagnostics"]
    l2_mib = int(diag["l2_bytes"]) // (1024 * 1024)
    lines = [
        f"## Memory Calibration Summary ({run_id})",
        "",
        "### 1. Execution Context & Fitted Values vs Facts vs Assumptions",
        "",
        f"- **Host**: `{diag.get('host', 'unknown')}` (`jobs={diag.get('jobs', 1)}`, wall time `{diag.get('total_fit_runtime_s', 0.0):.1f}s`)",
        f"- **Command**: `{diag.get('command', '')}`",
        f"- **L2 capacity device attribute**: `{diag['l2_evidence']}` (`{l2_mib} MiB = {entries['l2_partitions']['value']} * {entries['l2_sets']['value']} * {entries['l2_ways']['value']} * 128 B`).",
        "",
        "| Parameter | Value | Unit | Source | Evidence / Notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    order = [
        "l2_partitions",
        "l2_sets",
        "l2_ways",
        "l2_hash",
        "l2_mhz",
        "dram_channels",
        "dram_banks",
        "dram_row_bytes",
        "dram_row_window",
        "dram_mhz",
        "rop_cycles",
        "return_cycles",
        "dram_latency_q16",
        "dram_service_q16",
        "dram_row_miss_q16",
        "sm_sectors_per_cycle",
        "sm_sector_q16",
        "sm_line_q16",
        "sm_queue_sectors",
        "l2_lookup_queue",
        "l2_writeback_entries",
        "l2_mshrs",
        "l2_merge_limit",
        "units.lsu",
    ]
    for name in order:
        if name not in entries:
            continue
        e = entries[name]
        val_str = json.dumps(e["value"]) if isinstance(e["value"], dict) else str(e["value"])
        ev = e["evidence"] or "documented assumption"
        lines.append(f"| `{name}` | `{val_str}` | `{e['unit']}` | `{e['source']}` | {ev} |")

    lines.extend(
        [
            "",
            "### 2. Mirror Coverage & Calibration Residuals",
            "",
            f"- **Supported (`ok`) calibration rows**: `{residuals_payload['supported_count']}`",
            f"- **Unmirrorable calibration rows**: `{residuals_payload['unmirrorable_count']}` (`memcpy_d2d`, `stride_perm` `perm`, `l2_partition_conflict` `xor7_*`)",
            f"- **Unsupported calibration rows**: `{residuals_payload['unsupported_count']}`",
            f"- **Overall calibration memory MAPE**: `{residuals_payload['overall_mape_pct']:.2f}%`, max abs error: `{residuals_payload['overall_max_abs_error_pct']:.2f}%` (`{residuals_payload['worst_point']['config_id']}`)",
            "",
            "| Subprobe | Supported | MAPE (%) | Max Abs Error (%) | Worst Config | Mean Runtime (s) | Max Runtime (s) |",
            "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
        ]
    )
    for sub, info in residuals_payload["by_subprobe"].items():
        lines.append(
            f"| `{sub}` | `{info['count']}` | `{info['mape_pct']:.2f}` | `{info['max_abs_error_pct']:.2f}` | "
            f"`{info['worst_config_id']}` | `{info['mean_runtime_s']:.2f}` | `{info['max_runtime_s']:.2f}` |"
        )

    lines.extend(
        [
            "",
            "### 3. `memory.md` Mechanisms & Mirror Faithfulness",
            "",
            "1. **SM request port sector/line pacing (`sm_sector_q16`, `sm_line_q16`), `l2_mhz`, and queue bounds (`l2_mshrs`, `sm_queue_sectors`)**: fractional sector and per-line dispatch intervals separate coalesced `read_cg`/`store` L2 traffic from uncoalesced strided accesses (`stride_32/128_mib16`), while MSHR counts up to `1,024` prevent artificial retry cliffs across high-occupancy DRAM streams.",
            "2. **Physical GDDR7 pin-peak floor, FR-FCFS `dram_row_window`, and open-row DRAM banks (`dram_banks`, `dram_row_bytes`, `dram_row_miss_q16`)**: `dram_service_q16` is lower-bounded by RTX 5090 pin peak (`2 * dram_mhz * 64 B/cyc`), while `dram_row_window` batches interleaved contiguous DRAM streams as open-row hits and `dram_row_miss_q16` accounts for page misses in scattered `chase_mib512` and `stride_256/4096_mib128`.",
            "3. **L2 write-back buffer (`l2_writeback_entries`)**: dirty evictions allocate in-flight write-back slots backed by `dram_service_q16` on `channels_[ch]`, bounding saturated DRAM `store_stream` write-back throughput.",
            "4. **SASS and `cudaEventRecord` interval mirrors**: streaming mirrors include compiled SASS loop ALU/branch instructions (`read_stream`, `copy_*`, `store_stream`, `stride_perm`, `l2_partition_conflict`, `corun`); single-pass `cudaEventRecord` kernels (`store_*_mib16`, `copy_* <= 64 MiB`, `stride_perm <= 96 MiB`, `dirty_evict_contrast`, `read_stream <= 96 MiB`) include standalone launch overhead; `l2_conflict_kernel` models `LDG.E.CONSTANT word_offsets[idx]` as a constant/L1-RO `lsu` issue (0 L2 traffic).",
            "5. **Remaining model boundaries**: non-affine index arrays (`memcpy_d2d`, `perm`, `xor7_*`) remain `unmirrorable` without a trace-conditioned gather mechanism, and uniform affine stride mirrors do not reproduce random-ring 24-way set-conflict hotspots (`chase_kib65536_b1_w1_d1`).",
            "",
            "### 4. Sensitivity Sweeps",
            "",
        ]
    )
    for sw in fit_payload["sweeps"]:
        lines.append(f"- **`{sw['param']}`** ({sw['note']}): values `{sw['values']}`")
        for eff in sw["effect_on_predictions"]:
            lines.append(f"  - `{json.dumps(eff)}`")
    lines.append("")
    return "\n".join(lines)


def fit_memory(
    run_dir: str | Path,
    admission_profile_path: str | Path,
    *,
    compute_fit_path: str | Path | None = None,
    occupancy_probe_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    overwrite: bool = False,
    engine_path: str | Path | None = None,
    jobs: int | None = None,
) -> dict[str, Any]:
    """Fit and bound memory parameters from calibration rows only."""
    t_start = time.monotonic()
    n_jobs = common.resolve_jobs(jobs)
    cal_rows = common.rows(run_dir, "calibration")
    for row in cal_rows:
        common.assert_calibration(row)
    run_id = cal_rows[0]["run_id"]
    mem_rows = sorted(
        (r for r in cal_rows if r["probe"] == "memory"),
        key=lambda r: str(r["config_id"]),
    )
    if not mem_rows:
        raise ValueError(f"No memory calibration rows found in {run_dir}")

    adm_p = Path(admission_profile_path)
    profile = common.base_profile(adm_p)
    if compute_fit_path is not None:
        comp_fit = common.read_json(compute_fit_path)
        profile = _apply_entries_to_profile(profile, comp_fit["entries"])
    validate_profile(profile)
    # Build the C++ engine once on the main thread before spawning worker threads.
    engine_bin = ensure_engine_binary(engine_path)

    clock_regime = common.load_clock_regime(run_dir)
    l2_bytes, l2_ev, dram_mhz, dram_mhz_src, dram_mhz_ev = _detect_l2_and_mem_attrs(
        adm_p, occupancy_probe_path, clock_regime
    )

    l2_partitions = 128
    l2_sets = 256
    l2_ways = max(1, min(31, l2_bytes // (l2_partitions * l2_sets * 128)))
    static_entries: dict[str, dict[str, Any]] = {
        "l2_partitions": {
            "value": l2_partitions,
            "unit": "count",
            "source": "assumption",
            "evidence": f"Power-of-two partition count required by xor7; consistent with {l2_ev} = 128*256*{l2_ways}*128 B",
        },
        "l2_sets": {
            "value": l2_sets,
            "unit": "count",
            "source": "assumption",
            "evidence": "Power-of-two set count required by xor7 (rtx5090_sm120 / memory.md)",
        },
        "l2_ways": {
            "value": l2_ways,
            "unit": "count",
            "source": "assumption",
            "evidence": f"Derived from {l2_ev} / (128 * 256 * 128 B) = {l2_ways} ways",
        },
        "dram_channels": {
            "value": 16,
            "unit": "count",
            "source": "assumption",
            "evidence": "RTX 5090 512-bit GDDR7 board specification (16 x 32-bit channels)",
        },
        "dram_mhz": {
            "value": dram_mhz,
            "unit": "MHz",
            "source": dram_mhz_src,
            "evidence": dram_mhz_ev,
        },
        "l2_mshrs": {
            "value": 192,
            "unit": "count",
            "source": "assumption",
            "evidence": f"Architectural MSHR budget per partition (swept across 64..{MAX_L2_MSHRS})",
        },
        "l2_merge_limit": {
            "value": 96,
            "unit": "count",
            "source": "assumption",
            "evidence": "Per-partition MSHR reader merge limit (swept across plausible range 8..96)",
        },
        "l2_lookup_queue": {
            "value": 32,
            "unit": "count",
            "source": "assumption",
            "evidence": "Per-partition L2 lookup queue depth (swept across 8..128)",
        },
        "sm_queue_sectors": {
            "value": 64,
            "unit": "count",
            "source": "assumption",
            "evidence": "SM request port queue capacity >= 32 (swept across 32..256)",
        },
        "l2_writeback_entries": {
            "value": 128,
            "unit": "count",
            "source": "assumption",
            "evidence": "Per-partition dirty write-back buffer capacity (swept across plausible range 16..512)",
        },
    }
    work_prof = _apply_entries_to_profile(profile, static_entries)
    work_prof["l2_mhz"]["value"] = 2000
    if USES_SM_PORT_Q16:
        work_prof["sm_sector_q16"]["value"] = Q16
        work_prof["sm_line_q16"]["value"] = 0
    else:
        work_prof["sm_sectors_per_cycle"]["value"] = 1
    work_prof["rop_cycles"]["value"] = 10
    work_prof["return_cycles"]["value"] = 10
    work_prof["dram_latency_q16"]["value"] = 200 * Q16
    work_prof["dram_service_q16"]["value"] = 2 * Q16
    work_prof["dram_banks"]["value"] = 16
    work_prof["dram_row_bytes"]["value"] = 2048
    work_prof["dram_row_miss_q16"]["value"] = 0
    if USES_DRAM_ROW_WINDOW:
        work_prof["dram_row_window"]["value"] = 128

    mirror_cache: dict[str, dict[str, Any]] = {
        str(r["config_id"]): mirror_memory.build_memory_mirror(r, work_prof)
        for r in mem_rows
    }

    print(f"[fit_memory] host={platform.node()} jobs={n_jobs} step 1: l2_hash", file=sys.stderr, flush=True)
    hash_entry, hash_diag = _fit_l2_hash(
        mem_rows, work_prof, run_id, engine_bin, mirror_cache, n_jobs
    )
    work_prof = _apply_entries_to_profile(work_prof, {"l2_hash": hash_entry})

    port_desc = "sm_sector_q16 & sm_line_q16" if USES_SM_PORT_Q16 else "sm_sectors_per_cycle"
    print(f"[fit_memory] step 2: rop+return & l2_mhz & {port_desc}", file=sys.stderr, flush=True)
    _, rop_ret_init, _ = _fit_rop_return_sum(
        mem_rows, work_prof, run_id, engine_bin, mirror_cache, n_jobs
    )
    work_prof = _apply_entries_to_profile(work_prof, rop_ret_init)

    l2_clk_entries, l2_clk_diag = _fit_l2_mhz_and_sm_sectors(
        mem_rows, work_prof, run_id, engine_bin, mirror_cache, n_jobs
    )
    work_prof = _apply_entries_to_profile(work_prof, l2_clk_entries)

    rop_ret_sum, rop_ret_entries, rop_ret_diag = _fit_rop_return_sum(
        mem_rows, work_prof, run_id, engine_bin, mirror_cache, n_jobs
    )
    work_prof = _apply_entries_to_profile(work_prof, rop_ret_entries)

    print("[fit_memory] step 3: units.lsu", file=sys.stderr, flush=True)
    lsu_entry, lsu_diag = _fit_lsu_interval(
        mem_rows, work_prof, run_id, engine_bin, mirror_cache, n_jobs
    )
    work_prof = _apply_entries_to_profile(work_prof, {"units.lsu": lsu_entry})

    print("[fit_memory] step 4: dram_service_q16 & dram_latency_q16", file=sys.stderr, flush=True)
    dram_entries, dram_diag = _fit_dram_service_and_latency(
        mem_rows, work_prof, run_id, engine_bin, mirror_cache, n_jobs
    )
    work_prof = _apply_entries_to_profile(work_prof, dram_entries)

    validate_profile(work_prof)

    entries: dict[str, dict[str, Any]] = {
        **static_entries,
        "l2_hash": hash_entry,
        **l2_clk_entries,
        **rop_ret_entries,
        **dram_entries,
        "units.lsu": lsu_entry,
    }

    print(f"[fit_memory] step 5: evaluating {len(mem_rows)} memory calibration rows (jobs={n_jobs})", file=sys.stderr, flush=True)
    records, unmirrorable, unsupported, _ = _eval_rows(
        mem_rows, work_prof, engine_path=engine_bin, mirror_cache=mirror_cache, jobs=n_jobs
    )
    if not records:
        raise common.CalibrationError("No mirrorable memory calibration records were evaluated")

    print(f"[fit_memory] step 6: sensitivity sweeps (jobs={n_jobs})", file=sys.stderr, flush=True)
    sweeps = _build_sweeps(
        mem_rows, work_prof, rop_ret_sum, engine_bin, mirror_cache, n_jobs
    )

    by_subprobe: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        grouped.setdefault(str(rec["subprobe"]), []).append(rec)
    for sub, recs in sorted(grouped.items()):
        sub_rts = [float(r["runtime_s"]) for r in recs]
        by_subprobe[sub] = {
            "count": len(recs),
            "mape_pct": common.mape(recs),
            "max_abs_error_pct": common.max_abs_error_pct(recs),
            "worst_config_id": common.worst_record(recs)["config_id"],
            "mean_runtime_s": statistics.mean(sub_rts),
            "max_runtime_s": max(sub_rts),
        }

    total_wall_s = time.monotonic() - t_start
    cmd_str = " ".join(sys.argv) if sys.argv else "fit_memory"

    fit_payload = {
        "schema": common.FIT_SCHEMA,
        "domain": "memory",
        "run_id": run_id,
        "entries": entries,
        "sweeps": sweeps,
        "diagnostics": {
            "host": platform.node(),
            "jobs": n_jobs,
            "command": cmd_str,
            "l2_bytes": l2_bytes,
            "l2_evidence": l2_ev,
            "l2_hash": hash_diag,
            "l2_clock": l2_clk_diag,
            "rop_return": rop_ret_diag,
            "lsu_unit": lsu_diag,
            "dram": dram_diag,
            "total_fit_runtime_s": total_wall_s,
        },
    }
    residuals_payload = {
        "schema": "andante.sm120.memory-calibration-residuals.v1",
        "run_id": run_id,
        "host": platform.node(),
        "jobs": n_jobs,
        "total_wall_s": total_wall_s,
        "supported_count": len(records),
        "unmirrorable_count": len(unmirrorable),
        "unsupported_count": len(unsupported),
        "overall_mape_pct": common.mape(records),
        "overall_max_abs_error_pct": common.max_abs_error_pct(records),
        "worst_point": common.worst_record(records),
        "by_subprobe": by_subprobe,
        "unmirrorable": unmirrorable,
        "unsupported": unsupported,
        "records": records,
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        common.write_json(out_path / "fit_memory.json", fit_payload, overwrite=overwrite)
        common.write_json(
            out_path / "memory_calibration_residuals.json",
            residuals_payload,
            overwrite=overwrite,
        )
        csv_path = out_path / "memory_calibration_residuals.csv"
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
                    "runtime_s",
                    "scale_note",
                ],
            )
            writer.writeheader()
            for rec in records:
                writer.writerow({k: rec.get(k) for k in writer.fieldnames})

        run_section = _render_run_section(
            run_id=run_id, fit_payload=fit_payload, residuals_payload=residuals_payload
        )
        sec_path = out_path / "memory-RUN-section.md"
        sec_mode = "w" if overwrite else "x"
        with sec_path.open(sec_mode, encoding="utf-8") as handle:
            handle.write(run_section)

    print(f"[fit_memory] done in {total_wall_s:.2f}s", file=sys.stderr, flush=True)
    return {"fit": fit_payload, "residuals": residuals_payload}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Probe results run directory")
    parser.add_argument(
        "--admission",
        type=Path,
        required=True,
        help="Path to admission profile JSON",
    )
    parser.add_argument(
        "--compute-fit",
        type=Path,
        default=None,
        help="Optional path to fit_compute.json (supplies fitted core_mhz and launch cycles)",
    )
    parser.add_argument(
        "--occupancy-probe",
        type=Path,
        default=None,
        help="Optional path to occupancy probe.json for l2CacheSize device attribute",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Local results directory for fit_memory.json, residuals, and memory-RUN-section.md",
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
        help="Worker threads for engine predictions (0 = auto up to 48)",
    )
    args = parser.parse_args(argv)

    res = fit_memory(
        args.run_dir,
        args.admission,
        compute_fit_path=args.compute_fit,
        occupancy_probe_path=args.occupancy_probe,
        out_dir=args.out_dir,
        overwrite=args.overwrite,
        engine_path=args.engine,
        jobs=args.jobs,
    )
    r = res["residuals"]
    print(
        f"Memory calibration ({res['fit']['run_id']}): "
        f"supported={r['supported_count']}, unmirrorable={r['unmirrorable_count']}, "
        f"unsupported={r['unsupported_count']}, "
        f"overall MAPE={r['overall_mape_pct']:.2f}%, "
        f"max abs error={r['overall_max_abs_error_pct']:.2f}% "
        f"({r['worst_point']['config_id']}), wall_s={r['total_wall_s']:.2f}"
    )
    for sub, info in r["by_subprobe"].items():
        print(
            f"  {sub:22s}: n={info['count']:2d} MAPE={info['mape_pct']:6.2f}% "
            f"max={info['max_abs_error_pct']:7.2f}% ({info['worst_config_id']}) "
            f"mean_t={info['mean_runtime_s']:.2f}s max_t={info['max_runtime_s']:.2f}s"
        )


if __name__ == "__main__":
    main()

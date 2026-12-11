"""Validate Stage 1 RTX 5090 probe outputs against roster.json and emit fitting summaries.

Uses only the Python standard library. Computes median, MAD (median absolute
deviation), min/max, and sample count n per (config_id, metric, unit), checks
100% coverage of the frozen calibration/held-out roster, summarizes concurrent
nvidia-smi clock samples, and writes a draft probe -> profile entry mapping table.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any


def _write_text(path: Path, content: str, *, overwrite: bool) -> None:
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as handle:
        handle.write(content)


def _median_mad(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("Cannot summarize empty sample list")
    ordered = sorted(values)
    n = len(ordered)
    med = statistics.median(ordered)
    abs_devs = sorted(abs(v - med) for v in ordered)
    mad = statistics.median(abs_devs)
    return {
        "n": n,
        "median": float(med),
        "mad": float(mad),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
    }


def _load_probe_csv(path: Path, source_name: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing probe CSV: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for line_no, raw in enumerate(reader, start=2):
            val = float(raw["value"])
            aux_mhz = float(raw["aux_mhz"])
            if not math.isfinite(val) or not math.isfinite(aux_mhz):
                raise ValueError(f"Non-finite value at {path}:{line_no}")
            validated = int(raw["validated"])
            if validated != 1:
                raise ValueError(f"Unvalidated sample at {path}:{line_no}: {raw}")
            rows.append(
                {
                    "source": source_name,
                    "config_id": raw["config_id"],
                    "subprobe": raw["subprobe"],
                    "rep": int(raw["rep"]),
                    "metric": raw["metric"],
                    "unit": raw["unit"],
                    "value": val,
                    "aux_mhz": aux_mhz,
                    "registers": int(raw["registers"]),
                    "local_bytes": int(raw["local_bytes"]),
                    "distinct_sms": int(raw["distinct_sms"]),
                    "validated": validated,
                }
            )
    return rows


def _summarize_clock_nvsmi(nvsmi_csv: Path, clock_log: Path) -> dict[str, Any]:
    if not nvsmi_csv.is_file():
        return {"present": False}
    windows: dict[str, tuple[float, float]] = {}
    if clock_log.is_file():
        begins: dict[str, float] = {}
        for line in clock_log.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 3 and parts[0] == "CLOCK_WINDOW_BEGIN":
                begins[parts[1]] = float(parts[2])
            elif len(parts) >= 3 and parts[0] == "CLOCK_WINDOW_END" and parts[1] in begins:
                windows[parts[1]] = (begins[parts[1]], float(parts[2]))

    samples: list[dict[str, Any]] = []
    with nvsmi_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            ts_key = "monotonic_s" if "monotonic_s" in row else "epoch_s"
            samples.append(
                {
                    "monotonic_s": float(row[ts_key]),
                    "pstate": row["pstate"],
                    "sm_mhz": int(float(row["clocks_sm_mhz"])),
                    "mem_mhz": int(float(row["clocks_mem_mhz"])),
                    "util_pct": int(float(row["util_pct"])),
                    "power_w": float(row["power_w"]),
                    "temp_c": float(row["temp_c"]),
                    "reasons": row["clocks_event_reasons"],
                }
            )

    active_rows = [s for s in samples if s["util_pct"] > 0 and s["pstate"] != "P8"]
    active_summary: dict[str, Any] = {}
    if active_rows:
        active_summary = {
            "sample_count": len(active_rows),
            "sm_mhz": _median_mad([float(s["sm_mhz"]) for s in active_rows]),
            "mem_mhz": _median_mad([float(s["mem_mhz"]) for s in active_rows]),
            "power_w": _median_mad([s["power_w"] for s in active_rows]),
            "temp_c": _median_mad([s["temp_c"] for s in active_rows]),
            "pstates": sorted({s["pstate"] for s in active_rows}),
            "clocks_event_reasons": sorted({s["reasons"] for s in active_rows}),
        }

    by_window: dict[str, Any] = {}
    if samples and any("monotonic_s" in s for s in samples):
        # Only align when monotonic_s matches std::chrono::steady_clock in clock_probe.log.
        pass
    has_monotonic = False
    with nvsmi_csv.open("r", encoding="utf-8", newline="") as handle:
        header = handle.readline()
        has_monotonic = "monotonic_s" in header
    if has_monotonic:
        for wname, (t0, t1) in windows.items():
            # Drop the first/last 0.4 s edge of each window to sample steady-state clocks.
            win_rows = [s for s in samples if (t0 + 0.4) <= s["monotonic_s"] <= (t1 - 0.4)]
            if not win_rows:
                win_rows = [s for s in samples if t0 <= s["monotonic_s"] <= t1]
            if not win_rows:
                continue
            by_window[wname] = {
                "sample_count": len(win_rows),
                "sm_mhz": _median_mad([float(s["sm_mhz"]) for s in win_rows]),
                "mem_mhz": _median_mad([float(s["mem_mhz"]) for s in win_rows]),
                "power_w": _median_mad([s["power_w"] for s in win_rows]),
                "temp_c": _median_mad([s["temp_c"] for s in win_rows]),
                "pstates": sorted({s["pstate"] for s in win_rows}),
                "clocks_event_reasons": sorted({s["reasons"] for s in win_rows}),
            }
    return {
        "present": True,
        "total_nvsmi_samples": len(samples),
        "timestamp_domain": "monotonic_s" if has_monotonic else "epoch_s",
        "active_samples_summary": active_summary,
        "by_window": by_window,
    }


DRAFT_MAPPING: list[dict[str, Any]] = [
    {
        "profile_entry": "core_mhz",
        "spec": "engine.md",
        "unit": "MHz",
        "constraining_probes": ["clock_single_cta_compute", "clock_full_sm_compute", "clock_full_sm_memory"],
        "calibration_rule": "Select sustained SM clock (median/modal clock64/globaltimer MHz paired with nvidia-smi P0 steady-state clock and per-probe aux_mhz).",
    },
    {
        "profile_entry": "issue_per_partition",
        "spec": "engine.md",
        "unit": "count",
        "constraining_probes": ["tput_FFMA_w*_c*", "tput_IMAD_w*_c*", "tput_MUFU_SIN_w*_c*", "mix_FFMA_*"],
        "calibration_rule": "Compare single-warp vs multi-warp-per-partition cycles/round across 1..12 warps/partition and interleaved mixed-pipe execution.",
    },
    {
        "profile_entry": "units.<unit>.{scope,count,interval,latency}",
        "spec": "engine.md",
        "unit": "table",
        "constraining_probes": ["lat_*", "tput_*_w*_c*", "mix_*"],
        "calibration_rule": "Dependent chain sets latency; scaling across 1, 2, 4 partitions and 1..12 warps/partition sets scope, count, and interval; mixed pairs constrain shared vs independent issue.",
    },
    {
        "profile_entry": "grid_launch_cycles",
        "spec": "engine.md",
        "unit": "cycles",
        "constraining_probes": ["graph_c*_t*_n*"],
        "calibration_rule": "Linear slope of CUDA graph elapsed time vs chain length N converted to core cycles via core_mhz.",
    },
    {
        "profile_entry": "cta_launch_cycles",
        "spec": "engine.md",
        "unit": "cycles",
        "constraining_probes": ["dispatch_c*_t*"],
        "calibration_rule": "Single-wave empty-CTA graph duration minus grid_launch_cycles and stamped CTA body cycles.",
    },
    {
        "profile_entry": "cta_dispatch_per_cycle",
        "spec": "engine.md",
        "unit": "count",
        "constraining_probes": ["dispatch_c*_t*"],
        "calibration_rule": "Slope of total duration and %globaltimer wave1_stagger_ns / all_start_span_ns across multi-wave CTA counts (1..10,880 CTAs).",
    },
    {
        "profile_entry": "barrier_release_cycles",
        "spec": "engine.md",
        "unit": "cycles",
        "constraining_probes": ["barrier_b*_w*"],
        "calibration_rule": "Fit cycles_per_join across warps 1..32 per CTA (noting engine.md release delay t + 1 + barrier_release_cycles).",
    },
    {
        "profile_entry": "arbitration",
        "spec": "engine.md",
        "unit": "policy",
        "constraining_probes": ["arb_intra_*", "arb_multi_*"],
        "calibration_rule": "Compare slow_to_fast_warp_ratio on same partition (~1.0 indicates round_robin; ~2.0 indicates oldest).",
    },
    {
        "profile_entry": "rop_cycles + return_cycles",
        "spec": "memory.md",
        "unit": "cycles",
        "constraining_probes": ["chase_kib{64..65536}_b1_w1_d1", "store_*_mib16_*"],
        "calibration_rule": "Unloaded L2-hit pointer-chase latency minus L2 lookup/tick conversion constrains rop_cycles + return_cycles; L2 store bandwidth vs load bandwidth cross-checks store ack path.",
    },
    {
        "profile_entry": "l2_mhz, l2_partitions, l2_sets, l2_ways",
        "spec": "memory.md",
        "unit": "MHz / count",
        "constraining_probes": ["read_cg_mib16_*", "l2hash_xor7_p0_s0_*ways", "chase_kib*_b1_w1_d1"],
        "calibration_rule": "L2 read bandwidth constrains l2_mhz * l2_partitions; pointer-chase cliff between 64-80 MiB and 128 MiB + xor7_p0_s0 16/24/32-way conflict probes check 96 MiB = 128 * 256 * 24 * 128 B.",
    },
    {
        "profile_entry": "l2_hash",
        "spec": "memory.md",
        "unit": "policy",
        "constraining_probes": ["l2hash_spread_all", "l2hash_linear_p0", "l2hash_xor7_p0", "l2hash_xor7_p3"],
        "calibration_rule": "Discriminate linear vs xor7 by comparing slowdown when targeting constant linear partition vs constant xor7 partition at equal line count.",
    },
    {
        "profile_entry": "l2_mshrs, l2_merge_limit, l2_lookup_queue",
        "spec": "memory.md",
        "unit": "count",
        "constraining_probes": ["chase_mib*_b*_w*_d*", "l2hash_xor7_p0", "merge_same_sector_w*", "merge_distinct_sectors_w*"],
        "calibration_rule": "Same-sector vs distinct-sector miss scaling across 1..32 warps constrains l2_merge_limit and l2_mshrs; single-partition L2 conflict + burst depth constrain l2_lookup_queue.",
    },
    {
        "profile_entry": "dram_channels, dram_latency_q16, dram_service_q16",
        "spec": "memory.md",
        "unit": "count / q16_cycles",
        "constraining_probes": ["chase_kib{131072..524288}_b1_w1_d1", "copy_*_mib{256..768}_*", "read_cg_mib512_*", "store_*_mib{256..512}_*", "writeback_dirty*_read128"],
        "calibration_rule": "Unloaded DRAM chase minus L2 round-trip constrains dram_latency_q16; saturated DRAM copy/read/store/writeback bandwidth constrains dram_service_q16 (converted via core_mhz).",
    },
    {
        "profile_entry": "sm_sectors_per_cycle, sm_queue_sectors",
        "spec": "memory.md",
        "unit": "count",
        "constraining_probes": ["stride_stride_*_mib16", "stride_perm_mib16", "chase_mib16_b*_w*_d*", "copy_u*_mib*"],
        "calibration_rule": "L2-resident stride sweep (4..4096 B) and permutation at fixed useful bytes constrain sm_sectors_per_cycle; single-SM burst depth (1..8) constrains sm_queue_sectors.",
    },
    {
        "profile_entry": "held_out_validation_gates",
        "spec": "rtx5090-model-plan.md",
        "unit": "MAPE <= 10%",
        "constraining_probes": ["tput_*_w{3,12,20,40}_c4", "lat/tput_MUFU_EX2", "mix_FFMA_IMAD_*", "graph/dispatch/barrier held-out", "chase_kib{2048,49152,81920,196608,393216}", "copy/stride/store held-out", "corun_*"],
        "calibration_rule": "Held-out controls evaluated blind after profile freeze; never used during fitting.",
    },
]


def _render_mapping_markdown(mapping: list[dict[str, Any]], clock_summary: dict[str, Any]) -> str:
    lines = [
        "# Draft Probe-to-Profile Mapping Table",
        "",
        "Generated from frozen `roster.json` and collected probe outputs. No fitting is performed here.",
        "",
        "## Sustained Clock Regime Summary",
        "",
    ]
    for cid, stats in clock_summary.get("device_clock_mhz", {}).items():
        lines.append(
            f"- `{cid}`: median `{stats['median']:.3f}` MHz, MAD `{stats['mad']:.3f}` MHz, "
            f"range `[{stats['min']:.3f}, {stats['max']:.3f}]`, `n={stats['n']}`"
        )
    if clock_summary.get("nvsmi", {}).get("present"):
        nvsmi = clock_summary["nvsmi"]
        lines.append("")
        active = nvsmi.get("active_samples_summary")
        if active:
            lines.append(
                f"- `nvidia-smi` active samples (`n={active['sample_count']}`, pstates `{active['pstates']}`): "
                f"SM median `{active['sm_mhz']['median']:.1f}` MHz (MAD `{active['sm_mhz']['mad']:.1f}`), "
                f"mem median `{active['mem_mhz']['median']:.1f}` MHz, "
                f"power median `{active['power_w']['median']:.1f}` W, "
                f"temp median `{active['temp_c']['median']:.1f}` C, reasons `{active['clocks_event_reasons']}`"
            )
        for wname, ws in nvsmi.get("by_window", {}).items():
            lines.append(
                f"- `nvidia-smi` window `{wname}` (`n={ws['sample_count']}`, pstates `{ws['pstates']}`): "
                f"SM median `{ws['sm_mhz']['median']:.1f}` MHz (MAD `{ws['sm_mhz']['mad']:.1f}`), "
                f"mem median `{ws['mem_mhz']['median']:.1f}` MHz, "
                f"power median `{ws['power_w']['median']:.1f}` W, "
                f"temp median `{ws['temp_c']['median']:.1f}` C, reasons `{ws['clocks_event_reasons']}`"
            )
    lines.extend(
        [
            "",
            "## Probe to Profile Entry Mapping",
            "",
            "| Profile Entry | Spec | Unit | Constraining Probes | Fitting Role / Rule |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in mapping:
        probes_str = ", ".join(f"`{p}`" for p in row["constraining_probes"])
        lines.append(
            f"| `{row['profile_entry']}` | `{row['spec']}` | `{row['unit']}` | "
            f"{probes_str} | {row['calibration_rule']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster_json", type=Path, help="Frozen probes/roster.json")
    parser.add_argument("raw_dir", type=Path, help="Directory containing collected probe CSV/logs")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for summary/mapping files (defaults to raw_dir)",
    )
    parser.add_argument(
        "--subprobe",
        default=None,
        help="Optional single subprobe filter (e.g. mixed_pairs) for partial re-collection runs",
    )
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting summary outputs")
    args = parser.parse_args(argv)
    out_dir = args.out_dir if args.out_dir is not None else args.raw_dir

    roster_bytes = args.roster_json.read_bytes()
    roster_sha256 = hashlib.sha256(roster_bytes).hexdigest()
    roster = json.loads(roster_bytes.decode("utf-8"))
    roster_entries = roster["entries"]
    if args.subprobe is not None:
        roster_entries = [e for e in roster_entries if e["subprobe"] == args.subprobe]
        if not roster_entries:
            raise ValueError(f"No roster entries matched --subprobe {args.subprobe!r}")

    csv_files = {
        "clock": args.raw_dir / "clock_probe.csv",
        "units": args.raw_dir / "units_probe.csv",
        "launch": args.raw_dir / "launch_probe.csv",
        "memory": args.raw_dir / "memory_probe.csv",
    }
    if args.subprobe is not None:
        needed_probes = {e["probe"] for e in roster_entries}
        csv_files = {k: v for k, v in csv_files.items() if k in needed_probes}
    all_rows: list[dict[str, Any]] = []
    for src, path in csv_files.items():
        all_rows.extend(_load_probe_csv(path, src))

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in all_rows:
        key = (row["config_id"], row["metric"], row["unit"])
        grouped.setdefault(key, []).append(row)

    missing: list[str] = []
    primary_summaries: list[dict[str, Any]] = []
    used_keys: set[tuple[str, str, str]] = set()
    for r_entry in roster_entries:
        key = (r_entry["config_id"], r_entry["metric"], r_entry["unit"])
        if key not in grouped:
            missing.append(f"{key}")
            continue
        used_keys.add(key)
        samples = grouped[key]
        val_stats = _median_mad([s["value"] for s in samples])
        mhz_stats = _median_mad([s["aux_mhz"] for s in samples])
        regs = sorted({s["registers"] for s in samples})
        local_bytes = sorted({s["local_bytes"] for s in samples})
        distinct_sms = sorted({s["distinct_sms"] for s in samples})
        primary_summaries.append(
            {
                "config_id": r_entry["config_id"],
                "probe": r_entry["probe"],
                "subprobe": r_entry["subprobe"],
                "role": r_entry["role"],
                "params": r_entry["params"],
                "target_parameters": r_entry["target_parameters"],
                "metric": r_entry["metric"],
                "unit": r_entry["unit"],
                **val_stats,
                "aux_mhz_median": mhz_stats["median"],
                "aux_mhz_mad": mhz_stats["mad"],
                "registers": regs[0] if len(regs) == 1 else regs,
                "local_bytes": local_bytes[0] if len(local_bytes) == 1 else local_bytes,
                "distinct_sms": distinct_sms[-1],
            }
        )

    if missing:
        raise RuntimeError(f"Missing {len(missing)} roster configurations in probe outputs: {missing[:10]}")

    auxiliary_summaries: list[dict[str, Any]] = []
    for key, samples in sorted(grouped.items()):
        if key in used_keys:
            continue
        val_stats = _median_mad([s["value"] for s in samples])
        mhz_stats = _median_mad([s["aux_mhz"] for s in samples])
        auxiliary_summaries.append(
            {
                "config_id": key[0],
                "subprobe": samples[0]["subprobe"],
                "metric": key[1],
                "unit": key[2],
                **val_stats,
                "aux_mhz_median": mhz_stats["median"],
                "distinct_sms": max(s["distinct_sms"] for s in samples),
            }
        )

    clock_device_mhz = {
        e["config_id"]: {
            "n": e["n"],
            "median": e["median"],
            "mad": e["mad"],
            "min": e["min"],
            "max": e["max"],
        }
        for e in primary_summaries
        if e["probe"] == "clock"
    }
    clock_summary = {
        "device_clock_mhz": clock_device_mhz,
        "nvsmi": _summarize_clock_nvsmi(
            args.raw_dir / "clock_nvsmi.csv", args.raw_dir / "clock_probe.log"
        ),
    }

    summary_doc = {
        "schema": "andante.sm120.service-probe-summary.v1",
        "roster_sha256": roster_sha256,
        "coverage": {
            "expected": len(roster_entries),
            "matched": len(primary_summaries),
            "missing": len(missing),
            "calibration": sum(1 for e in primary_summaries if e["role"] == "calibration"),
            "held_out": sum(1 for e in primary_summaries if e["role"] == "held_out"),
            "auxiliary_series": len(auxiliary_summaries),
        },
        "clock_regime": clock_summary,
        "entries": primary_summaries,
        "auxiliary_metrics": auxiliary_summaries,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_summary_json = out_dir / "summary.json"
    out_summary_csv = out_dir / "summary.csv"
    out_mapping_json = out_dir / "mapping_draft.json"
    out_mapping_md = out_dir / "mapping_draft.md"

    targets = [out_summary_json, out_summary_csv, out_mapping_json, out_mapping_md]
    if not args.overwrite:
        for t in targets:
            if t.exists():
                raise FileExistsError(f"Refusing to overwrite existing file without --overwrite: {t}")

    _write_text(out_summary_json, json.dumps(summary_doc, indent=2) + "\n", overwrite=args.overwrite)

    # Render summary.csv
    csv_lines = [
        "config_id,probe,subprobe,role,metric,unit,median,mad,n,min,max,aux_mhz_median,registers,local_bytes,distinct_sms,target_parameters"
    ]
    for e in primary_summaries:
        targets_str = "|".join(e["target_parameters"])
        csv_lines.append(
            f"{e['config_id']},{e['probe']},{e['subprobe']},{e['role']},"
            f"{e['metric']},{e['unit']},{e['median']:.12g},{e['mad']:.12g},{e['n']},"
            f"{e['min']:.12g},{e['max']:.12g},{e['aux_mhz_median']:.6f},"
            f"{e['registers']},{e['local_bytes']},{e['distinct_sms']},{targets_str}"
        )
    _write_text(out_summary_csv, "\n".join(csv_lines) + "\n", overwrite=args.overwrite)

    _write_text(
        out_mapping_json,
        json.dumps({"schema": "andante.sm120.profile-mapping-draft.v1", "mappings": DRAFT_MAPPING}, indent=2)
        + "\n",
        overwrite=args.overwrite,
    )
    _write_text(
        out_mapping_md,
        _render_mapping_markdown(DRAFT_MAPPING, clock_summary),
        overwrite=args.overwrite,
    )

    print(
        f"Summarized {len(primary_summaries)}/{len(roster_entries)} roster entries "
        f"(calibration={summary_doc['coverage']['calibration']}, "
        f"held_out={summary_doc['coverage']['held_out']}, "
        f"aux_series={len(auxiliary_summaries)}), roster_sha256={roster_sha256}"
    )


if __name__ == "__main__":
    main()

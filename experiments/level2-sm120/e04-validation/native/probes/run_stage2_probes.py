#!/usr/bin/env python3
"""Compile, SASS-audit, execute, and summarize Stage 2b RTX 5090 probes.

Uses only the Python standard library (Python 3.10+ compatible).
Writes:
  - <out_dir>/probe_stage2.csv (raw per-rep samples)
  - <out_dir>/probe_stage2.log (clock window markers + ptxas info)
  - <out_dir>/clock_log.csv (concurrent nvidia-smi telemetry)
  - <out_dir>/sass_audit.txt (cuobjdump --dump-sass + opcode/barrier audit)
  - <out_dir>/env.json (toolchain, driver, GPU attributes)
  - <out_dir>/summary.json (median/MAD/min/max/n + coverage + clock regime)
  - <out_dir>/summary.csv (flat summary table)
  - <out_dir>/roster_stage2.json (copy of frozen roster)

Held-out values are written only to the output summary files and are never
printed to stdout during automated collection runs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import time
from typing import Any


QUERY_FIELDS = (
    "uuid,pstate,clocks.sm,clocks.mem,utilization.gpu,power.draw,"
    "temperature.gpu,clocks_event_reasons.active"
)

SASS_PATTERNS: list[tuple[str, str]] = [
    ("LDS_32", r"\bLDS(?:\.U)?(?!\.64|\.128)\b"),
    ("LDS_64", r"\bLDS(?:\.U)?\.64\b"),
    ("LDS_128", r"\bLDS(?:\.U)?\.128\b"),
    ("LDSM", r"\bLDSM\b"),
    ("STS", r"\bSTS\b"),
    ("ATOMS", r"\bATOMS\b"),
    ("SHFL", r"\bSHFL\b"),
    ("MUFU_EX2", r"\bMUFU\.EX2\b"),
    ("MUFU_RCP", r"\bMUFU\.RCP\b"),
    ("MUFU_LG2", r"\bMUFU\.LG2\b"),
    ("HADD2", r"\bHADD2\b"),
    ("HFMA2", r"\bHFMA2\b"),
    ("F2FP", r"\bF2FP\b"),
    ("PRMT", r"\bPRMT\b"),
    ("IADD3", r"\bIADD3\b"),
    ("LOP3", r"\bLOP3\b"),
    ("LDG_E", r"\bLDG\.E\b"),
    ("UBLKCP", r"\bUBLKCP\b"),
]


def _write_text(path: Path, content: str, *, overwrite: bool) -> None:
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as handle:
        handle.write(content)


def _median_mad(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("Cannot summarize empty sample list")
    ordered = sorted(values)
    med = statistics.median(ordered)
    abs_devs = sorted(abs(v - med) for v in ordered)
    mad = statistics.median(abs_devs)
    return {
        "n": len(ordered),
        "median": float(med),
        "mad": float(mad),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
    }


def _find_cuda_tool(cuda_home: Path, name: str) -> str:
    cand = cuda_home / "bin" / name
    if cand.is_file() and os.access(cand, os.X_OK):
        return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(
        "CUDA tool '{}' not found under {} or PATH".format(name, cuda_home / "bin")
    )


def _audit_sass(sass_text: str) -> tuple[dict[str, Any], str]:
    blocks = re.split(r"(?=^\s*Function\s*:)", sass_text, flags=re.MULTILINE)
    global_counts: dict[str, int] = {k: 0 for k, _ in SASS_PATTERNS}
    compiled_pats = {k: re.compile(pat) for k, pat in SASS_PATTERNS}

    kernel_reports: list[dict[str, Any]] = []
    defer_between_hits: list[str] = []
    b2r_missing_hits: list[str] = []
    dce_failures: list[str] = []

    multiwarp_prefixes = (
        "clock_compute",
        "clock_memory",
        "smem_tput",
        "smem_atomic",
        "alu_tput",
        "mixed2",
        "l1d_tput",
        "l1d_rope",
        "tma_tput",
    )

    for blk in blocks:
        m = re.search(r"^\s*Function\s*:\s*(\S+)", blk, flags=re.MULTILINE)
        if not m:
            continue
        fname = m.group(1)
        lines = blk.splitlines()
        counts: dict[str, int] = {}
        for k, pat in compiled_pats.items():
            c = sum(1 for ln in lines if pat.search(ln))
            if c > 0:
                counts[k] = c
                global_counts[k] += c
        cs_idxs = [
            i for i, ln in enumerate(lines)
            if ("CS2R" in ln or "CS2UR" in ln) and "SR_CLOCK" in ln
        ]
        between = lines[cs_idxs[0] : cs_idxs[-1] + 1] if len(cs_idxs) >= 2 else []
        defers_between = sum(1 for ln in between if "BAR.SYNC.DEFER_BLOCKING" in ln)
        b2r_total = sum(1 for ln in lines[: cs_idxs[-1] + 1] if "B2R.RESULT" in ln) if cs_idxs else 0
        if defers_between > 0:
            defer_between_hits.append(f"{fname} (count={defers_between})")
        if any(p in fname for p in multiwarp_prefixes) and b2r_total < 2:
            b2r_missing_hits.append(f"{fname} (b2r={b2r_total})")
        if "smem_lat_kernelILi4E" in fname and (counts.get("STS", 0) < 32 or counts.get("LDS_32", 0) < 32):
            dce_failures.append(f"{fname}: STS={counts.get('STS', 0)} LDS_32={counts.get('LDS_32', 0)}")
        if "alu_lat_kernelILi2E" in fname and counts.get("MUFU_RCP", 0) < 32:
            dce_failures.append(f"{fname}: MUFU_RCP={counts.get('MUFU_RCP', 0)}")
        if "alu_tput_kernelILi2E" in fname and counts.get("MUFU_RCP", 0) < 32:
            dce_failures.append(f"{fname}: MUFU_RCP={counts.get('MUFU_RCP', 0)}")
        if ("smem_tput_1ctaILi1E" in fname or "smem_tput_2ctaILi1E" in fname) and counts.get("LDS_128", 0) < 8:
            dce_failures.append(f"{fname}: LDS_128={counts.get('LDS_128', 0)}")
        if "l1d_tput_kernel" in fname or "l1d_rope_reuse_kernel" in fname:
            ldg_pat = compiled_pats["LDG_E"]
            ldg_btwn = sum(1 for ln in between if ldg_pat.search(ln))
            if ldg_btwn < 32:
                dce_failures.append(f"{fname}: between_CS2R LDG_E={ldg_btwn} (<32)")
        kernel_reports.append(
            {
                "function": fname,
                "defers_between_cs2r": defers_between,
                "b2r_result": b2r_total,
                "opcodes": counts,
            }
        )

    missing_ops = [k for k, v in global_counts.items() if v == 0]
    summary = {
        "total_functions": len(kernel_reports),
        "global_opcode_counts": global_counts,
        "missing_expected_opcodes": missing_ops,
        "timed_region_defer_blocking_hits": defer_between_hits,
        "timed_multiwarp_missing_b2r_hits": b2r_missing_hits,
        "dce_failures": dce_failures,
    }
    header_lines = [
        "# Stage 2b SM120 SASS Audit Summary",
        json.dumps(summary, indent=2),
        "",
        "## Per-Kernel Opcode Summary",
    ]
    for kr in kernel_reports:
        ops_str = ", ".join(f"{k}={v}" for k, v in sorted(kr["opcodes"].items()))
        header_lines.append(
            f"- {kr['function']}: B2R.RESULT={kr['b2r_result']}, "
            f"DEFER_BETWEEN_CS2R={kr['defers_between_cs2r']} | {ops_str}"
        )
    header_lines.extend(["", "## Full cuobjdump --dump-sass Output", "", sass_text])
    return summary, "\n".join(header_lines)


def _collect_env(cuda_home: Path, nvcc_bin: str, ptxas_log: str) -> dict[str, Any]:
    nvcc_ver = subprocess.check_output([nvcc_bin, "--version"], text=True).strip()
    smi_out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=name,uuid,driver_version,vbios_version,pcie.link.gen.max,pcie.link.width.max,clocks.max.sm,clocks.max.mem,power.limit",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    return {
        "schema": "andante.sm120.probe-env.v1",
        "collected_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cuda_home": str(cuda_home),
        "nvcc_version": nvcc_ver,
        "nvidia_smi_gpu0": smi_out,
        "ptxas_compile_log": ptxas_log,
    }


def _load_probe_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing probe CSV: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for line_no, raw in enumerate(reader, start=2):
            val = float(raw["value"])
            aux_mhz = float(raw["aux_mhz"])
            if not math.isfinite(val) or not math.isfinite(aux_mhz):
                raise ValueError(f"Non-finite sample at {path}:{line_no}")
            validated = int(raw["validated"])
            if validated != 1:
                raise ValueError(f"Unvalidated sample at {path}:{line_no}: {raw}")
            rows.append(
                {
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


def _summarize_clock_log(clock_csv: Path, probe_log: Path) -> dict[str, Any]:
    if not clock_csv.is_file():
        return {"present": False}
    windows: dict[str, tuple[float, float]] = {}
    if probe_log.is_file():
        begins: dict[str, float] = {}
        for line in probe_log.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 3 and parts[0] == "CLOCK_WINDOW_BEGIN":
                begins[parts[1]] = float(parts[2])
            elif len(parts) >= 3 and parts[0] == "CLOCK_WINDOW_END" and parts[1] in begins:
                windows[parts[1]] = (begins[parts[1]], float(parts[2]))

    samples: list[dict[str, Any]] = []
    with clock_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            samples.append(
                {
                    "wall_epoch_s": float(row["wall_epoch_s"]),
                    "pstate": row["pstate"],
                    "sm_mhz": int(float(row["clocks_sm_mhz"])),
                    "mem_mhz": int(float(row["clocks_mem_mhz"])),
                    "util_pct": int(float(row["util_pct"])),
                    "power_w": float(row["power_w"]),
                    "temp_c": float(row["temp_c"]),
                    "reasons": row["clocks_event_reasons"],
                }
            )
    active = [s for s in samples if s["util_pct"] > 0 and s["pstate"] != "P8"]
    active_summary = (
        {
            "sample_count": len(active),
            "sm_mhz": _median_mad([float(s["sm_mhz"]) for s in active]),
            "mem_mhz": _median_mad([float(s["mem_mhz"]) for s in active]),
            "power_w": _median_mad([s["power_w"] for s in active]),
            "temp_c": _median_mad([s["temp_c"] for s in active]),
            "pstates": sorted({s["pstate"] for s in active}),
            "clocks_event_reasons": sorted({s["reasons"] for s in active}),
        }
        if active
        else {}
    )
    return {
        "present": True,
        "total_nvsmi_samples": len(samples),
        "window_markers": len(windows),
        "active_samples_summary": active_summary,
    }


def _summarize_results(
    roster_path: Path,
    probe_csv: Path,
    clock_csv: Path,
    probe_log: Path,
    out_dir: Path,
    *,
    partial_only: str,
    sass_summary: dict[str, Any] | None,
    overwrite: bool,
) -> dict[str, Any]:
    roster_bytes = roster_path.read_bytes()
    roster_sha256 = hashlib.sha256(roster_bytes).hexdigest()
    roster_doc = json.loads(roster_bytes.decode("utf-8"))
    roster_entries = roster_doc["entries"]
    if partial_only != "all":
        probe_filter = {
            "clock": {"clock"},
            "smem": {"smem"},
            "shuffle": {"shuffle_latency", "shuffle_throughput"},
            "alu": {"alu_latency", "alu_throughput"},
            "mixed": {"mixed_pairs_s2"},
            "l1d": {"l1d_chase", "l1d_throughput", "l1d_reuse"},
            "tma": {"tma_latency", "tma_throughput"},
        }[partial_only]
        if partial_only in ("clock", "smem"):
            roster_entries = [e for e in roster_entries if e["probe"] in probe_filter]
        else:
            roster_entries = [e for e in roster_entries if e["subprobe"] in probe_filter]

    rows = _load_probe_csv(probe_csv)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["config_id"], row["metric"], row["unit"]), []).append(row)

    missing: list[str] = []
    entries_out: list[dict[str, Any]] = []
    for re_entry in roster_entries:
        key = (re_entry["config_id"], re_entry["metric"], re_entry["unit"])
        if key not in grouped:
            missing.append(str(key))
            continue
        samples = grouped[key]
        val_stats = _median_mad([s["value"] for s in samples])
        mhz_stats = _median_mad([s["aux_mhz"] for s in samples])
        regs = sorted({s["registers"] for s in samples})
        local_bytes = sorted({s["local_bytes"] for s in samples})
        distinct_sms = sorted({s["distinct_sms"] for s in samples})
        entries_out.append(
            {
                "config_id": re_entry["config_id"],
                "probe": re_entry["probe"],
                "subprobe": re_entry["subprobe"],
                "role": re_entry["role"],
                "params": re_entry["params"],
                "target_parameters": re_entry["target_parameters"],
                "metric": re_entry["metric"],
                "unit": re_entry["unit"],
                **val_stats,
                "aux_mhz_median": mhz_stats["median"],
                "aux_mhz_mad": mhz_stats["mad"],
                "registers": regs[0] if len(regs) == 1 else regs,
                "local_bytes": local_bytes[0] if len(local_bytes) == 1 else local_bytes,
                "distinct_sms": distinct_sms[-1],
            }
        )

    if missing:
        raise RuntimeError(
            "Missing {} roster configurations in probe outputs: {}".format(len(missing), missing[:10])
        )

    clock_device = {
        e["config_id"]: {"n": e["n"], "median": e["median"], "mad": e["mad"], "min": e["min"], "max": e["max"]}
        for e in entries_out
        if e["probe"] == "clock"
    }
    clock_regime = {
        "device_clock_mhz": clock_device,
        "nvsmi": _summarize_clock_log(clock_csv, probe_log),
    }

    summary_doc = {
        "schema": "andante.sm120.service-probe-summary.v1",
        "stage": "stage2b",
        "roster_sha256": roster_sha256,
        "coverage": {
            "expected": len(roster_entries),
            "matched": len(entries_out),
            "missing": len(missing),
            "calibration": sum(1 for e in entries_out if e["role"] == "calibration"),
            "held_out": sum(1 for e in entries_out if e["role"] == "held_out"),
        },
        "sass_audit": sass_summary,
        "clock_regime": clock_regime,
        "entries": entries_out,
    }

    out_summary_json = out_dir / "summary.json"
    out_summary_csv = out_dir / "summary.csv"
    out_roster_copy = out_dir / "roster_stage2.json"
    if not overwrite:
        for p in (out_summary_json, out_summary_csv, out_roster_copy):
            if p.exists():
                raise FileExistsError(f"Refusing to overwrite {p} without --overwrite")

    _write_text(out_summary_json, json.dumps(summary_doc, indent=2) + "\n", overwrite=overwrite)
    _write_text(out_roster_copy, roster_bytes.decode("utf-8"), overwrite=overwrite)

    csv_lines = [
        "config_id,probe,subprobe,role,metric,unit,median,mad,n,min,max,aux_mhz_median,registers,local_bytes,distinct_sms,target_parameters"
    ]
    for e in entries_out:
        targets_str = "|".join(e["target_parameters"])
        csv_lines.append(
            f"{e['config_id']},{e['probe']},{e['subprobe']},{e['role']},"
            f"{e['metric']},{e['unit']},{e['median']:.12g},{e['mad']:.12g},{e['n']},"
            f"{e['min']:.12g},{e['max']:.12g},{e['aux_mhz_median']:.6f},"
            f"{e['registers']},{e['local_bytes']},{e['distinct_sms']},{targets_str}"
        )
    _write_text(out_summary_csv, "\n".join(csv_lines) + "\n", overwrite=overwrite)
    return summary_doc


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = Path(__file__).resolve().parent
    parser.add_argument("--probes-dir", type=Path, default=default_dir, help="Directory with probe_stage2.cu & common.cuh")
    parser.add_argument("--roster", type=Path, default=default_dir / "roster_stage2.json", help="Frozen Stage 2b roster JSON")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for raw logs, SASS audit, and summaries")
    parser.add_argument("--build-dir", type=Path, default=None, help="Directory for compiled binary (defaults to <out-dir>/build)")
    parser.add_argument("--cuda-home", type=Path, default=Path("/usr/local/cuda"), help="CUDA toolkit root")
    parser.add_argument(
        "--only",
        choices=("all", "clock", "smem", "shuffle", "alu", "mixed", "l1d", "tma"),
        default="all",
        help="Run only one probe subset",
    )
    parser.add_argument("--poll-interval-s", type=float, default=0.05, help="nvidia-smi clock polling interval")
    parser.add_argument("--skip-build", action="store_true", help="Reuse existing compiled binary")
    parser.add_argument("--build-only", action="store_true", help="Compile and audit SASS only without running")
    parser.add_argument("--skip-run", action="store_true", help="Only summarize existing CSV/logs")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing outputs")
    args = parser.parse_args(argv)
    if args.build_only and (args.skip_build or args.skip_run):
        parser.error("--build-only requires a fresh build without --skip-build or --skip-run")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    build_dir = args.build_dir if args.build_dir is not None else (args.out_dir / "build")
    build_dir.mkdir(parents=True, exist_ok=True)

    probe_bin = build_dir / "probe_stage2"
    probe_src = args.probes_dir / "probe_stage2.cu"
    sass_path = args.out_dir / "sass_audit.txt"
    env_path = args.out_dir / "env.json"
    probe_csv = args.out_dir / "probe_stage2.csv"
    probe_log = args.out_dir / "probe_stage2.log"
    clock_csv = args.out_dir / "clock_log.csv"

    sass_summary: dict[str, Any] | None = None
    ptxas_log = ""

    if not args.skip_build and not args.skip_run:
        nvcc_bin = _find_cuda_tool(args.cuda_home, "nvcc")
        cuobjdump_bin = _find_cuda_tool(args.cuda_home, "cuobjdump")
        cmd = [
            nvcc_bin,
            "-std=c++17",
            "-O3",
            "-arch=sm_120a",
            f"-I{args.probes_dir}",
            "-Xcompiler",
            "-Wall",
            "-Xptxas=-v",
            str(probe_src),
            "-o",
            str(probe_bin),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        ptxas_log = (comp.stdout + "\n" + comp.stderr).strip()
        if comp.returncode != 0:
            raise RuntimeError(f"nvcc compile failed:\n{ptxas_log}")
        ptx_lines = ptxas_log.splitlines()
        for idx, ln in enumerate(ptx_lines):
            if re.search(r"[1-9]\d*\s+bytes\s+(?:stack frame|spill\s+(?:stores|loads)|lmem)", ln):
                ctx = ptx_lines[idx - 1] if idx > 0 else ""
                raise RuntimeError(f"Unexpected ptxas spill/stack: {ctx} | {ln}")

        # cuobjdump runs nvdisasm as a separate process even with an absolute path.
        tool_env = os.environ.copy()
        tool_env["PATH"] = str(Path(cuobjdump_bin).parent) + os.pathsep + tool_env.get("PATH", "")
        sass_raw = subprocess.check_output(
            [cuobjdump_bin, "--dump-sass", str(probe_bin)], text=True, env=tool_env
        )
        sass_summary, sass_doc = _audit_sass(sass_raw)
        if sass_summary["missing_expected_opcodes"]:
            raise RuntimeError(
                f"Missing expected SASS opcodes: {sass_summary['missing_expected_opcodes']}"
            )
        if sass_summary["timed_region_defer_blocking_hits"]:
            raise RuntimeError(
                f"BAR.SYNC.DEFER_BLOCKING detected inside timed CS2R region: "
                f"{sass_summary['timed_region_defer_blocking_hits']}"
            )
        if sass_summary["timed_multiwarp_missing_b2r_hits"]:
            raise RuntimeError(
                f"Missing B2R.RESULT dependency in multi-warp timed kernels: "
                f"{sass_summary['timed_multiwarp_missing_b2r_hits']}"
            )
        if sass_summary["dce_failures"]:
            raise RuntimeError(f"SASS DCE / folding detected: {sass_summary['dce_failures']}")
        if not args.overwrite and sass_path.exists():
            raise FileExistsError(f"Refusing to overwrite {sass_path} without --overwrite")
        _write_text(sass_path, sass_doc + "\n", overwrite=args.overwrite)

        env_doc = _collect_env(args.cuda_home, nvcc_bin, ptxas_log)
        # Keep the compiled inputs even when the originating worktree was dirty.
        source_dir = args.out_dir / "sources"
        source_dir.mkdir(exist_ok=True)
        hashes = {}
        for source in (Path(__file__), probe_src, args.probes_dir / "common.cuh"):
            data = source.read_bytes()
            with (source_dir / source.name).open("wb" if args.overwrite else "xb") as handle:
                handle.write(data)
            hashes[source.name] = hashlib.sha256(data).hexdigest()
        env_doc["source_sha256"] = hashes
        env_doc["probe_sha256"] = hashlib.sha256(probe_bin.read_bytes()).hexdigest()
        if not args.overwrite and env_path.exists():
            raise FileExistsError(f"Refusing to overwrite {env_path} without --overwrite")
        _write_text(env_path, json.dumps(env_doc, indent=2) + "\n", overwrite=args.overwrite)

    if args.build_only:
        print(f"Built and SASS-audited {probe_bin} cleanly (0 spills, all opcodes present)")
        return

    if args.skip_build and not args.skip_run:
        # An explicit binary reuse must refer to the previously audited build.
        archived = json.loads(env_path.read_bytes())
        if archived.get("probe_sha256") != hashlib.sha256(probe_bin.read_bytes()).hexdigest():
            raise ValueError("Probe binary does not match the recorded build. Rebuild before measuring.")

    if sass_summary is None and sass_path.is_file():
        # Restore the original audit when summarizing an existing run offline.
        with sass_path.open(encoding="utf-8") as source:
            if source.readline().strip() != "# Stage 2b SM120 SASS Audit Summary":
                raise ValueError("Unrecognized Stage 2b SASS report")
            sass_summary = json.JSONDecoder().raw_decode(source.read())[0]

    if not args.skip_run:
        if not args.overwrite:
            for p in (probe_csv, probe_log, clock_csv):
                if p.exists():
                    raise FileExistsError(f"Refusing to overwrite {p} without --overwrite")
        cmd_smi = [
            "nvidia-smi",
            "-i",
            "0",
            f"--query-gpu={QUERY_FIELDS}",
            "--format=csv,noheader,nounits",
        ]
        t_start = time.monotonic()
        with (
            probe_csv.open("w" if args.overwrite else "x", encoding="utf-8") as f_csv,
            probe_log.open("w" if args.overwrite else "x", encoding="utf-8") as f_log,
            clock_csv.open("w" if args.overwrite else "x", encoding="utf-8", newline="") as f_clk,
        ):
            writer = csv.writer(f_clk)
            writer.writerow(
                [
                    "wall_epoch_s",
                    "uuid",
                    "pstate",
                    "clocks_sm_mhz",
                    "clocks_mem_mhz",
                    "util_pct",
                    "power_w",
                    "temp_c",
                    "clocks_event_reasons",
                ]
            )
            proc = subprocess.Popen(
                [str(probe_bin), "--only", args.only],
                stdout=f_csv,
                stderr=f_log,
                text=True,
            )
            while proc.poll() is None:
                t0 = time.time()
                line = subprocess.check_output(cmd_smi, text=True).strip()
                parts = [p.strip() for p in line.split(",")]
                writer.writerow([f"{t0:.6f}", *parts])
                time.sleep(args.poll_interval_s)
            if proc.returncode != 0:
                log_tail = probe_log.read_text(encoding="utf-8")[-2000:]
                raise SystemExit(
                    f"probe_stage2 failed with exit code {proc.returncode}:\n{log_tail}"
                )
        elapsed_s = time.monotonic() - t_start
        print(f"Executed probe_stage2 (--only {args.only}) cleanly in {elapsed_s:.2f} s")

    summary_doc = _summarize_results(
        args.roster,
        probe_csv,
        clock_csv,
        probe_log,
        args.out_dir,
        partial_only=args.only,
        sass_summary=sass_summary,
        overwrite=args.overwrite,
    )
    cov = summary_doc["coverage"]
    print(
        f"Summarized {cov['matched']}/{cov['expected']} configs "
        f"(calibration={cov['calibration']}, held_out={cov['held_out']}), "
        f"roster_sha256={summary_doc['roster_sha256']}"
    )


if __name__ == "__main__":
    main()

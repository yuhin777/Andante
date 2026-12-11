"""Run probe_clock while concurrently polling nvidia-smi SM/memory clocks, power, and P-state.

Reused polling structure from:
  - experiments/level2-sm120/e04-validation/rtx5090/rtx5090-clock/sample.py (rev c4e36a7)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import time


QUERY_FIELDS = (
    "uuid,pstate,clocks.sm,clocks.mem,utilization.gpu,power.draw,"
    "temperature.gpu,clocks_event_reasons.active"
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe_bin", type=Path, help="Path to compiled probe_clock binary")
    parser.add_argument("out_dir", type=Path, help="Output directory for clock_probe.csv, clock_nvsmi.csv, clock_probe.log")
    parser.add_argument("--duration-s", type=int, default=3, help="Seconds per clock regime")
    parser.add_argument("--interval-s", type=float, default=0.05, help="nvidia-smi polling interval")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_out = args.out_dir / "clock_probe.csv"
    log_out = args.out_dir / "clock_probe.log"
    smi_out = args.out_dir / "clock_nvsmi.csv"

    cmd_smi = [
        "nvidia-smi",
        "-i",
        "0",
        f"--query-gpu={QUERY_FIELDS}",
        "--format=csv,noheader,nounits",
    ]
    with (
        csv_out.open("x", encoding="utf-8") as f_csv,
        log_out.open("x", encoding="utf-8") as f_log,
        smi_out.open("x", encoding="utf-8", newline="") as f_smi,
    ):
        writer = csv.writer(f_smi)
        writer.writerow(
            [
                "monotonic_s",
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
            [str(args.probe_bin), str(args.duration_s)],
            stdout=f_csv,
            stderr=f_log,
            text=True,
        )
        while proc.poll() is None:
            t0 = time.monotonic()
            line = subprocess.check_output(cmd_smi, text=True).strip()
            t1 = time.monotonic()
            parts = [p.strip() for p in line.split(",")]
            writer.writerow([f"{(t0 + t1) / 2:.6f}", *parts])
            time.sleep(args.interval_s)
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()

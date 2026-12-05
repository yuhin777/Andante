"""Extract activity cycles, check prefix outputs and emit input to score-prefix.py."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys


def lse_words(path, rows):
    values = struct.unpack(f"<{rows * 64}f", path.read_bytes())
    if not all(map(math.isfinite, values)):
        raise ValueError(f"Nonfinite LSE in {path}")
    return values


def prediction(sim, native, records, rows, core_mhz):
    case = sim / f"q{rows}"
    log = (case / "result.txt").read_text()
    cycles, = re.findall(r"^gpu_kernel_sim_cycle\[1\] = (\d+)$", log, re.M)
    ctas, = re.findall(r"^gpu_tot_issued_cta = (\d+)$", log, re.M)
    stats, = re.findall(r"^First .*? BF16 elements=(\d+) unequal_bits=(\d+) max_abs=(\S+) "
                        r"relative_rms=(\S+) outside_tolerance=(\d+)$", log, re.M)
    elements, changed, max_abs, rms, outside = stats
    if (int(ctas) != 2 * rows or int(elements) != rows * 64 * 512 or
            int(outside) or not (float(rms) < 0.05) or "PASS all 64 heads" not in log):
        raise ValueError(f"Incorrect launch or BF16 result for {rows} rows")
    native_lse = native / f"block-01-q{rows}" / "lse.bin"
    expected_hash = hashlib.sha256(native_lse.read_bytes()).hexdigest()
    case_records = [r for r in records if r["rows"] == rows]
    if len(case_records) != 21 or any(r["lse"] != expected_hash for r in case_records):
        raise ValueError(f"Native LSE identity differs across blocks for {rows} rows")
    sim_lse = case / "lse.bin"
    checksums = {name: digest for digest, name in
                 (line.split() for line in (case / "outputs.sha256").read_text().splitlines())}
    if hashlib.sha256(sim_lse.read_bytes()).hexdigest() != checksums["lse.bin"]:
        raise ValueError(f"Simulator LSE checksum mismatch for {rows} rows")
    actual = lse_words(sim_lse, rows)
    reference = lse_words(native_lse, rows)
    max_lse_error = max(abs(a - b) for a, b in zip(actual, reference))
    if max_lse_error > 1e-5:
        raise ValueError(f"LSE error {max_lse_error} exceeds 1e-5 for {rows} rows")
    return [rows, ctas, cycles, f"{int(cycles) / core_mhz:.9f}", elements, changed, max_abs,
            rms, outside, len(actual), f"{max_lse_error:.9g}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("simulation", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("--preset", type=Path,
                        required=True,
                        help="Directory containing the expected staged configuration")
    args = parser.parse_args()
    records = [json.loads(line) for line in (args.native / "blocks.jsonl").read_text().splitlines()]
    identity = json.loads((args.native / "identity.json").read_text())
    devices = identity["device"].splitlines()[1:]
    if len(devices) != 1 or devices[0].split(",")[0].strip() != "NVIDIA GeForce RTX 5090":
        raise ValueError("Expected one visible NVIDIA GeForce RTX 5090")
    capture = (args.simulation / "capture.sha256").read_text().strip()
    if identity["captures"] != {f"q{rows}": capture for rows in (1, 85, 86)}:
        raise ValueError("Native and simulator capture manifests differ")
    preset = args.preset / "gpgpusim.config"
    results = []
    for rows in (1, 85, 86):
        config = (args.simulation / f"q{rows}" / "gpgpusim.config").read_text()
        if config != preset.read_text():
            raise ValueError(f"Simulator configuration differs from the RTX 5090 preset for {rows} rows")
        clocks, = re.findall(r"^-gpgpu_clock_domains (\S+)$", config, re.M)
        results.append(prediction(args.simulation, args.native, records, rows, int(clocks.split(":")[0])))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["rows", "ctas", "kernel_cycles", "sim_us", "bf16_elements", "bf16_unequal",
                     "bf16_max_abs", "bf16_relative_rms", "bf16_outside_tolerance",
                     "lse_elements", "lse_max_abs"])
    writer.writerows(results)


if __name__ == "__main__":
    main()

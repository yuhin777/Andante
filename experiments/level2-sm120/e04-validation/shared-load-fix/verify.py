"""Verify matched bandwidth probes and print one-SM throughput in payload B/cycle."""
import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import runpy
from statistics import median
import sys
import tarfile

HERE = Path(__file__).resolve().parent
MATRIX = HERE.parent / "matrix-fix"
RESULTS = HERE / "results"
read_case = runpy.run_path(str(MATRIX / "summarize-bandwidth.py"))["read_case"]
OPS = ("scalar", "vector4", "ldmatrix.x4")
SCALAR_RATE = "-gpgpu_shmem_scalar_load_bytes_per_cycle"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def options(archive, op, loops):
    path = f"micro/bw{op}-128-{loops}/gpgpusim.config"
    return dict(line.split(maxsplit=1) for line in archive.extractfile(path).read().decode().splitlines()
                if line.startswith("-"))


def clock_samples():
    local_clock = timezone(timedelta(hours=8))
    with gzip.open(RESULTS / "native-clocks.csv.gz", "rt") as stream:
        rows = csv.DictReader(stream, skipinitialspace=True)
        return [(datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
                 .replace(tzinfo=local_clock).timestamp(),
                 int(row["clocks.current.sm [MHz]"].split()[0])) for row in rows]


def native(cores, op, loops, text):
    header = rf"access={op} sms=84 blocks=1008 threads=256 loops={loops} payload_bytes=(\d+)"
    events = re.search(header + r"\nevent_ms ([^\n]+)\nmedian_ms ([\d.]+)\n"
                       + rf"PASS 258048 output lanes and all {1 if op == 0 else 4} packed components\n"
                       + rf"stop ([\d.]+) access={op} loops={loops}\n", text)
    require(events, f"hardware access {op} loops {loops}")
    times = [float(ms) for ms in events[2].split()]
    require(len(times) == 10 and abs(median(times) - float(events[3])) < 1e-8, "hardware median")
    end = float(events[4])
    mhz = median(mhz for timestamp, mhz in cores if end - 0.5 <= timestamp <= end)
    return int(events[1]) / 84, float(events[3]) * 1000 * mhz


def row(writer, measurement, name, low, high, before, after):
    delta_bytes = after[0] - before[0]
    delta_cycles = after[1] - before[1]
    writer.writerow([measurement, name, low, high, int(delta_bytes), f"{delta_cycles:.4f}",
                     f"{delta_bytes / delta_cycles:.4f}", f"{after[0] / after[1]:.4f}"])


def main(probe):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["measurement", "access", "loops_low", "loops_high", "delta_bytes_per_SM",
                     "delta_cycles", "slope_B_per_SM_cycle", "absolute_B_per_SM_cycle_at_high"])
    cores = clock_samples()
    events = (RESULTS / "native-events.log").read_text()
    activity = json.loads((HERE.parent / "matrix-load/native/results/summary.json").read_text())
    runtimes = set()
    with (tarfile.open(MATRIX / "results/micro.tar.gz") as old,
          tarfile.open(probe / "preset-loads.tar.gz") as new,
          tarfile.open(probe / "matrix-only.tar.gz") as disabled):
        for op, name in enumerate(OPS):
            binary = RESULTS / f"bw{op}.gz" if op < 2 else HERE.parent / "matrix-load/native/results/bw2.gz"
            sha = hashlib.sha256(gzip.decompress(binary.read_bytes())).hexdigest()
            for low, high in ((4, 16), (128, 256)):
                old_samples, new_samples = [], []
                for loops in (low, high):
                    baseline = read_case(old, op, 128, loops)
                    revised = read_case(new, op, 128, loops)
                    base_opts = options(old, op, loops)
                    revised_opts = options(new, op, loops)
                    require(revised_opts.pop(SCALAR_RATE) == "64" and revised_opts == base_opts,
                            f"changed options at {name}/{loops}")
                    require(baseline[1:4] == revised[1:4] and baseline[4][0] == revised[4][0] == sha,
                            f"changed workload at {name}/{loops}")
                    runtimes.add((baseline[4][1], revised[4][1]))
                    if op == 2:
                        require(baseline[0] == revised[0], f"matrix cycles changed at {loops}")
                    if loops in (4, 16):
                        control = read_case(disabled, op, 128, loops)
                        require(control[:4] == baseline[:4] and options(disabled, op, loops) == base_opts
                                and control[4][:2] == revised[4][:2], f"disabled control {name}/{loops}")
                    old_samples.append((baseline[2], baseline[0]))
                    new_samples.append((revised[2], revised[0]))
                row(writer, "previous", name, low, high, *old_samples)
                row(writer, "revised", name, low, high, *new_samples)
                if op < 2 and high == 256:
                    pair = [native(cores, op, n, events) for n in (low, high)]
                    require([p[0] for p in pair] == [p[0] for p in new_samples], "hardware per-SM work")
                    row(writer, "hardware_events", name, low, high, *pair)
                if op == 2:
                    pair = [activity["kernel_activity"]["lengths"][str(n)] for n in (low, high)]
                    require([p["bytes_per_sm"] for p in pair] == [p[0] for p in new_samples], "x4 per-SM work")
                    row(writer, "hardware_kernel_activity", name, low, high,
                        *((p["bytes_per_sm"], p["median_cycles"]) for p in pair))
    require(len(runtimes) == 1, "inconsistent runtime identities")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS)

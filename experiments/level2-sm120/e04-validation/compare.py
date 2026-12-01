"""Compare a checked first-pass simulation with the L2-swept RTX 5080 event interval."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

from held_out_trace import extract


LAUNCH = re.compile(r"^GPGPU-Sim PTX: pushing kernel '([^']+)' to stream (\d+), "
                    r"gridDim= \((\d+),(\d+),(\d+)\) blockDim = \((\d+),(\d+),(\d+)\)")
TOTAL = re.compile(r"^gpu_tot_sim_cycle = (\d+)$")
CHECK = re.compile(r"^PASS (.+?\.bin) \((\d+) elements\)$")


def compare(native, log, mode, config):
    contents = (native / "manifest.json").read_bytes()
    manifest = json.loads(contents)
    identity = json.loads((log.parent / "capture-check.json").read_text())
    if identity["manifest_sha256"] != hashlib.sha256(contents).hexdigest():
        raise ValueError("The simulator input manifest differs from the native reference")
    timings = json.loads((native / "evicted.json").read_text())
    if timings["shape"] != manifest["shape"] or timings["sweep_bytes"] != 192 * 1024**2:
        raise ValueError("The cold-start reference must use the same shape, seed and 192 MiB sweep")

    launches = extract(native / "nodes.sqlite.gz")["launches"]
    expected = ["counts", "lens", "local", "extra"]
    if mode == "mapping":
        launches = [x for x in launches if x["kernel"] in ("count_ids", "map_batch")]
        if len(launches) != 2:
            raise ValueError("The native count/map pair is missing")
        metric = "count_map"
    else:
        expected = ["ids", *expected, "out"]
        metric = "sparse"

    observed, checks, kernel_cycles = [], {}, []
    event_ms = None
    total = 0
    opener = gzip.open if log.suffix == ".gz" else open
    with opener(log, "rt") as stream:
        for line in stream:
            launch = LAUNCH.match(line)
            if launch:
                if event_ms is not None:
                    break
                name, stream_id, *geometry = launch.groups()
                observed.append((name, stream_id, list(map(int, geometry))))
            elif (active := re.match(r"^gpu_kernel_sim_cycle\[(\d+)\] = (\d+)$", line)):
                if int(active[1]) != len(kernel_cycles) + 1:
                    raise ValueError("Unexpected per-kernel cycle counter order")
                kernel_cycles.append(int(active[2]))
            elif counter := TOTAL.match(line):
                total = int(counter[1])
            elif line.startswith(f"INTERVAL mode={mode} phase=cold "):
                event_ms = float(line.split("device_event_ms=")[1])
            elif event_ms is not None and (check := CHECK.match(line)):
                checks[Path(check[1]).stem] = int(check[2])
    required = [(x["symbol"], "0", [*x["grid"], *x["block"]]) for x in launches]
    elapsed = total
    if observed != required or event_ms is None or elapsed < sum(kernel_cycles) or len(kernel_cycles) != len(launches):
        raise ValueError("First-pass simulated launch sequence, geometry or interval is incomplete")
    for name in expected:
        n = math.prod(manifest["tensors"][name]["shape"])
        if checks.get(name) != n:
            raise ValueError(f"Missing first-pass validation for all {n} elements of {name}")
    clock, = re.findall(r"^-gpgpu_clock_domains\s+([\d.]+):", config.read_text(), re.M)
    median = timings["intervals"][metric]["timing"]["median_us"]
    predicted = elapsed / float(clock)
    spans = json.loads((native / "profile-intervals.json").read_text())
    span_us = spans[metric][metric]["median_ns"] / 1000
    labels = (["count", "map_after_count"] if mode == "mapping" else
              ["rows", "inactive_resident_score", "streamed_score",
               "count_after_selection", "map_after_selection", "attention"])
    per_kernel = [
        dict(kernel=x["kernel"], predicted_active_cycles=cycles,
             native_kernel_us=spans[metric][label]["median_ns"] / 1000)
        for x, cycles, label in zip(launches, kernel_cycles, labels, strict=True)
    ]
    return dict(shape=manifest["shape"], interval=metric, hardware_l2_sweep_bytes=timings["sweep_bytes"],
                native_event_us=median, native_kernel_span_us=span_us, predicted_cycles=elapsed,
                core_mhz=float(clock), predicted_us=predicted, simulator_event_us=event_ms * 1000,
                error_vs_event_pct=100 * (predicted / median - 1),
                error_vs_kernel_span_pct=100 * (predicted / span_us - 1),
                per_kernel=per_kernel, launch_and_drain_cycles=elapsed - sum(kernel_cycles))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("native", type=Path, help="Seed directory with manifest.json and nodes.sqlite.gz")
    p.add_argument("log", type=Path, help="Simulator log, optionally gzipped")
    p.add_argument("mode", choices=("full", "mapping"))
    p.add_argument("config", type=Path, help="gpgpusim.config from this simulation")
    args = p.parse_args()
    print(json.dumps(compare(args.native, args.log, args.mode, args.config), indent=2))

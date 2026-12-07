"""Summarize paired cycle probes and CUDA-event throughput without third-party packages."""
import csv
from collections import defaultdict
from statistics import median
import sys


def report(name, values, unit):
    mid = median(values)
    mad = median(abs(x-mid) for x in values)
    print(f"{name:20} {mid:12.5f}  MAD {mad:10.5f}  {unit}")


def main(path):
    rows = defaultdict(lambda: defaultdict(dict))
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            key, sample, n = row["probe"], int(row["sample"]), int(row["loops"])
            if n in rows[key][sample]:
                raise ValueError(f"Duplicate sample {key} {sample} {n}")
            rows[key][sample][n] = float(row["work"]), float(row["elapsed"])
    expected = {f"{op}_{kind}" for op in ("bf16", "fp8", "mixed", "k64") for kind in ("dep", "ind")}
    expected.update(("sm_clock", "rotary_plain", "rotary_xor", "grid_sync", "cta_sync",
                     "dram_copy", "l2_linear", "l2_scatter"))
    if set(rows) != expected:
        raise ValueError(f"Unexpected or missing probes {set(rows) ^ expected}")
    for name, runs in rows.items():
        if set(runs) != set(range(13)):
            raise ValueError(f"Incomplete samples for {name}")
        values = []
        for rep, sample in runs.items():
            if name == "sm_clock":
                if set(sample) != set(range(170)):
                    raise ValueError("Missing clock readings")
                values.append(median(cycles * 1000 / ns for cycles, ns in sample.values()))
                unit = "MHz"
            elif name.startswith("l2_") or name == "dram_copy":
                (size, ms), = sample.values()
                values.append(size / ms / 1e6)
                unit = "useful GB/s"
            else:
                (w0, t0), (w1, t1) = [sample[k] for k in sorted(sample)]
                if w1 <= w0 or min(t0, t1) <= 0 or (t1 <= t0 and not name.endswith("_sync")):
                    raise ValueError(f"Invalid differential interval for {name}")
                cost = (t1-t0)/(w1-w0)
                if name.endswith("_sync"):
                    unit, value = "ns/barrier", cost*1e6
                    if value <= 0:
                        print(f"Event noise warning: {name} sample {rep} retained {value:+.5f} ns/barrier")
                elif name.startswith("rotary_"):
                    unit, value = "cycles/transpose", cost
                elif name.endswith("_dep"):
                    unit, value = "cycles/warp instruction", cost
                else:
                    unit, value = "warp instructions/SM-cycle", 1/cost
                values.append(value)
        report(name, values, unit)


if __name__ == "__main__":
    main(sys.argv[1])

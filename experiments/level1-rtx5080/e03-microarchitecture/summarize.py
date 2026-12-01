"""Check sample coverage and derive paired steady-state slopes."""
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
cases = [f"{op}_{mode}" for op in ("fp4", "fp8", "bf16", "ffma", "imad")
         for mode in ("dep", "ind")]
cases += ["shared_stride1", "shared_stride2", "shared_stride8", "shared_stride32",
          "shared_v4", "l1_ca_16KiB", "l2_cg_4MiB", "barrier_only", "bulk_448B", "dram_copy"]
groups = defaultdict(lambda: defaultdict(list))
for row in csv.DictReader((root / "samples.csv").open()):
    groups[row["probe"]][int(row["rep"])].append(row)
assert set(groups) == set(cases)
with (root / "calibration.csv").open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["probe", "median", "unit", "min", "max", "samples"])
    for case in cases:
        reps = groups[case]
        assert set(reps) == set(range(13))
        rates = []
        for rows in reps.values():
            if case == "dram_copy":
                assert len(rows) == 1 and rows[0]["unit"] == "ms"
                rate = int(rows[0]["work"]) / float(rows[0]["duration"]) / 1e6
                unit = "GB/s"
            else:
                assert len(rows) == 2 and all(r["unit"] == "cycles" for r in rows)
                short, long = sorted(rows, key=lambda r: int(r["loops"]))
                work = int(long["work"]) - int(short["work"])
                cycles = int(long["duration"]) - int(short["duration"])
                assert cycles > 0 and work > 0
                if case.startswith("shared_") or case.endswith("_ind"):
                    rate = work / cycles
                    unit = "B/SM-cycle" if case.startswith("shared_") else "warp instructions/SM-cycle"
                else:
                    rate = cycles / work
                    unit = ("cycles/load" if case.startswith(("l1", "l2")) else "cycles/group"
                            if case in ("bulk_448B", "barrier_only") else "cycles/warp instruction")
            assert math.isfinite(rate) and rate > 0
            rates.append(rate)
        writer.writerow([case, f"{statistics.median(rates):.7g}", unit, f"{min(rates):.7g}",
                         f"{max(rates):.7g}", len(rates)])

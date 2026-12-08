"""Verify the independent warp contention experiment from PR #35."""
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import re
from statistics import median


SMS, STEPS = 170, 8191
TIERS = {64: "l2", 8192: "dram"}
ARMS = (("solo", 0), ("load", 4), ("load", 8), ("compute", 4), ("compute", 8))
FOREGROUND = (1, 4, 8)
REPS = range(9)
FIELDS = "span fg arm aux steps rep cta sm fg_cycles fg_ns fg_max fg_window overlap registers".split()


def verify(root):
    required = {"corun.cu", "corun.sass.gz", "build.log", "probe.csv", "check.log"}
    seen = set()
    for line in (root/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if (name != Path(name).name or name in seen or
                sha256((root/name).read_bytes()).hexdigest() != digest):
            raise ValueError("invalid co-run manifest")
        seen.add(name)
    if not required <= seen or (root/"corun.cu").read_bytes() != (
            Path(__file__).parent/"corun.cu").read_bytes():
        raise ValueError("missing evidence or mismatched co-run source")
    if (root/"check.log").read_text().strip() != (
            "PASS NVIDIA GeForce RTX 5090 co-run endpoints, all lanes and SM placements"):
        raise ValueError("unverified co-run endpoints")
    if (root/"build.log").read_text().count("0 bytes spill stores, 0 bytes spill loads") != 2:
        raise ValueError("expected two spill-free kernels")
    with gzip.open(root/"corun.sass.gz", "rt") as f:
        bodies = [b for b in re.split(r"Function\s*:\s*", f.read())[1:] if "corun" in b.split()[0]]
    if len(bodies) != 1 or not re.search(r"\bLDG\.", bodies[0]):
        raise ValueError("missing co-run load in disassembly")


def spread(values):
    x = list(values)
    m = median(x)
    return dict(median=m, mad=median(abs(v-m) for v in x), minimum=min(x), maximum=max(x))


def order():
    for span in TIERS:
        for rep in REPS:
            for fg in FOREGROUND:
                for j in range(len(ARMS)):
                    arm, aux = ARMS[(rep+j) % len(ARMS)]
                    yield span, fg, arm, aux, STEPS, rep


def read(root):
    verify(root)
    launches, registers = {}, set()
    with (root/"probe.csv").open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != FIELDS:
            raise ValueError("invalid co-run header")
        for key in order():
            seen, cycles, peaks, clocks, coverage = set(), [], [], [], []
            for cta in range(SMS):
                row = next(reader, None)
                if not row or len(row) != len(FIELDS):
                    raise ValueError(f"missing or malformed CTA in {key}")
                span, fg, aux, steps, rep, b, sm, ticks, ns, peak, window, overlap, regs = map(
                    int, row[:2]+row[3:])
                if (span, fg, row[2], aux, steps, rep, b) != (*key, cta):
                    raise ValueError(f"unexpected co-run order in {key}")
                registers.add(regs)
                if (sm < 0 or sm in seen or min(ns, regs) <= 0 or len(registers) != 1 or
                        not 0 < ticks <= peak <= window or (fg == 1 and ticks != window) or
                        not 0 <= overlap <= window or (not aux and overlap)):
                    raise ValueError(f"invalid interval, placement or register count in {key}")
                seen.add(sm)
                cycles.append(ticks)
                peaks.append(peak)
                clocks.append(1000*ticks/ns)
                coverage.append(overlap/window)
            launches[key] = dict(rep=rep, cycles_per_step=median(cycles)/steps,
                                 slowest_per_step=max(peaks)/steps, clock_mhz=median(clocks),
                                 coverage=spread(coverage) if aux else None, registers=regs)
        if next(reader, None) is not None:
            raise ValueError("unexpected extra co-run samples")
    return launches


def analyze(root):
    """Measure slowdown with paired controls. No case sets the joint model's rates."""
    launches = read(root)
    result = {}
    for span, tier in TIERS.items():
        for fg in FOREGROUND:
            for arm, aux in ARMS[1:]:
                ratios, coverage = [], []
                for r in REPS:
                    ref = launches[span, fg, "solo", 0, STEPS, r]
                    run = launches[span, fg, arm, aux, STEPS, r]
                    ratios.append(run["cycles_per_step"] / ref["cycles_per_step"])
                    coverage.append(run["coverage"]["median"])
                result[f"{tier}_{fg}_{arm}_{aux}"] = dict(slowdown=spread(ratios),
                                                         overlap=spread(coverage))
    return result

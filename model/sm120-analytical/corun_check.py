"""Compare foreground chain slowdowns against two fixed service hypotheses."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean, median

from engine import response
import hardware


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
            Path(__file__).parent/"probes/corun.cu").read_bytes():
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


def predict(h, tier, n):
    delay = h[tier+"_latency"]
    links = ("l2", "fabric") if tier == "l2" else ("l2", "fabric", "dram")
    service = SMS*128/min(h[k+"_bw"] for k in links)
    credits = 4*n*delay/h["mlp"]
    return dict(population=n, delay=delay, service=service, link_load=n*service/delay,
                credit_load=credits/delay, unsaturated=max(n*service, credits) < delay,
                envelope=max(delay, n*service, credits), queue=max(response(n, delay, service), credits))


def compare(root, h):
    if h["sms"] != SMS or h["l2_bytes"] != 96 << 20:
        raise ValueError("wrong hardware for co-run grid")
    launches = read(root)
    cases, scores = [], {}
    for span, tier in TIERS.items():
        for fg in FOREGROUND:
            base = predict(h, tier, fg)
            solo = [launches[span, fg, "solo", 0, STEPS, r]["cycles_per_step"] for r in REPS]
            for arm, aux in ARMS:
                runs = [launches[span, fg, arm, aux, STEPS, r] for r in REPS]
                prediction = predict(h, tier, fg+(aux if arm == "load" else 0))
                ratios = [run["cycles_per_step"]/ref for run, ref in zip(runs, solo)]
                estimates = {k: prediction[k]/base[k] for k in ("envelope", "queue")}
                ape = {k: abs(v/median(ratios)-1) for k, v in estimates.items()}
                case = dict(tier=tier, fg=fg, arm=arm, aux=aux, cycles_per_step=spread(
                    run["cycles_per_step"] for run in runs), observed_ratio=spread(ratios),
                    paired_ratios=ratios, prediction=prediction, predicted_ratio=estimates, ape=ape,
                    overlap=spread(run["coverage"]["median"] for run in runs) if aux else None,
                    launches=runs)
                cases.append(case)
        for arm in ("load", "compute"):
            rows = [c for c in cases if c["tier"] == tier and c["arm"] == arm]
            for subset in ("all", "unsaturated"):
                selected = [c for c in rows if subset == "all" or c["prediction"]["unsaturated"]]
                scores[f"{tier}_{arm}_{subset}"] = dict(count=len(selected), mape={
                    k: mean(c["ape"][k] for c in selected) if selected else None
                    for k in ("envelope", "queue")})
    return dict(unit="foreground warp cycles per dependent coalesced load", steps=STEPS,
                sms=SMS, scores=scores, cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("database", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    report = compare(a.root, hardware.load(a.database))
    report["database_sha256"] = sha256(a.database.read_bytes()).hexdigest()
    report["manifest_sha256"] = sha256((a.root/"SHA256SUMS").read_bytes()).hexdigest()
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for x in report["cases"]:
        print(x["tier"], x["fg"], x["arm"], x["aux"], "observed", x["observed_ratio"]["median"],
              "predicted", x["predicted_ratio"], "coverage", x["overlap"] and x["overlap"]["median"])
    print(json.dumps(report["scores"], indent=2))

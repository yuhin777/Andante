"""Run the registered E4 memory probes with a fixed training-board calibration."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import time


SERIAL = ("IA", "AI")
JOINT = ("joint", "plus", "minus")
MODES = ("I", "A") + SERIAL + JOINT
LAYOUT = "n_i n_a k_mib fan a_mib laps stride".split()
OUTPUT = ("lr_B dr_B ki ka i_ns a_ns elapsed_ns residual joined retries blocked runtime_s").split()
# Cache policy, sample denominator, ways, consumers per pending sector, hash seed.
PRIMARY = ("lru", 32, 16, 32, 0)
VARIANTS = {
    "primary": PRIMARY,
    "half": ("half", *PRIMARY[1:]),
    "private": ("private", *PRIMARY[1:]),
    "fifo": ("fifo", *PRIMARY[1:]),
    "rd": ("rd", *PRIMARY[1:]),
    "no_merge": ("lru", 32, 16, 0, 0),
    "sample8": ("lru", 8, 16, 32, 0),
    "sample128": ("lru", 128, 16, 32, 0),
    "seed13": ("lru", 32, 16, 32, 13),
    "ways8": ("lru", 32, 8, 32, 0),
    "ways32": ("lru", 32, 32, 32, 0),
}
FULL = ("lru", 1, 16, 32, 0)
FULL_KEY = ("train03", "joint")
PORTS = "3c78efa74593f1e8068db5f728786e7ac007174f9ae65fc2d022a0bbd68e85c7"
# Hash of one space-delimited line per design.cases() entry, with final LF.
PANELS = {
    "da9b96597fdce2f1476f958b327d5dcfa5fe295b3d1f95d559d57daaf1fc95ea": "train",
    "1b0584bc6af4aacd923b3d8189db041c2db5707fcc870bf6422044a735b9fdf6": "test",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(data):
    return list(csv.DictReader(io.StringIO(data.decode())))


def write(path, rows):
    fields = dict.fromkeys(k for row in rows for k in row)
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def rates(data):
    check(sha(data) == PORTS, "Expected the frozen training ports.csv")
    probes = {r["probe"]: float(r["gbps"]) for r in read(data) if r["series"] == "time"}
    return tuple(mean(probes[f"{link}_{edge}"] for edge in ("pre", "post"))
                 for link in ("L2", "DRAM"))


def inputs(rows):
    """Only geometry, programmed offsets, and the first process's two solo medians."""
    layout, lag, solo = {}, {}, {}
    for r in rows:
        name, mode = r["case"], r["mode"]
        shape = tuple(int(r[k]) for k in LAYOUT)
        check(shape == layout.setdefault(name, shape), f"Geometry changed for {name}")
        key = name, mode
        check(key not in lag and mode in MODES, f"Invalid mode row {key}")
        lag[key] = int(r["lag_ns"])
        sign = (lag[key] > 0) - (lag[key] < 0)
        check(sign == (mode == "plus") - (mode == "minus"), f"Bad release {key}")
        if mode in ("I", "A"):
            solo[key] = int(r[mode.lower() + "_ns"])
            check(solo[key] > 0, f"Bad solo time {key}")
    design = "".join(" ".join(map(str, (key, *layout[key]))) + "\n" for key in sorted(layout))
    panel = PANELS.get(sha(design.encode()))
    check(panel and len(lag) == len(layout) * len(MODES), "Incomplete or unregistered panel")
    commands = {(name, mode): (*layout[name], lag[name, mode], solo[name, "I"], solo[name, "A"])
                for name in sorted(layout) for mode in MODES}
    return panel, commands


def predict(probe, commands, bandwidth, workers):
    jobs = [(variant, cfg, [(name, mode) for mode in MODES])
            for name in sorted({name for name, _ in commands})
            for variant, cfg in VARIANTS.items()]
    if FULL_KEY in commands:
        jobs.append(("full", FULL, [FULL_KEY]))

    def execute(job):
        variant, cfg, keys = job
        request = "".join(" ".join(map(str, (k[1], *commands[k], *bandwidth, *cfg))) + "\n"
                          for k in keys)
        p = subprocess.run([str(probe)], input=request, text=True, capture_output=True)
        lines = p.stdout.splitlines()
        check(p.returncode == 0 and len(lines) == len(keys),
              f"Probe failed for {variant} {keys[0]} with status {p.returncode} {p.stderr}")
        result = {}
        for key, line in zip(keys, lines):
            values = list(map(float, line.split()))
            check(len(values) == len(OUTPUT) and all(math.isfinite(x) and x >= 0 for x in values),
                  f"Malformed result for {variant} {key}")
            v = dict(zip(OUTPUT, values))
            ni, _, k, _, a, laps, *_ = commands[key]
            left = 0 if key[1] == "A" else ni * k * (1 << 20)
            right = 0 if key[1] == "I" else a * laps * (1 << 20)
            check(v["lr_B"] == left + right and max(v["ki"], v["ka"]) <= 1 and
                  math.isclose(v["dr_B"], left*v["ki"] + right*v["ka"], rel_tol=1e-10),
                  f"Read conservation failed for {variant} {key}")
            v.update(lw_B=0, dw_B=0, overlap_ns=max(0, v["i_ns"] + v["a_ns"] - v["elapsed_ns"]))
            result[(variant,) + key] = v
        return result

    models = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(execute, jobs):
            models.update(batch)
    for key in commands:
        half = models[("half",) + key]
        check(half["ka"] == models[("primary",) + key]["ka"] and
              (key[1] == "A" or half["ki"] == .5), f"Invalid fixed-fraction comparison {key}")
    return models


def pct(x, ref):
    return 100 * (x / ref - 1)


def p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


class Summary:
    def __init__(self):
        self.groups = defaultdict(list)

    def add(self, variant, name, mode, metric, unit, error):
        check(math.isfinite(error), f"Nonfinite score for {name} {mode} {metric}")
        groups = [mode]
        if mode in JOINT:
            groups.append("concurrent")
        elif mode in SERIAL:
            groups.append("serial")
        for group in groups:
            self.groups[variant, group, metric, unit].append((name, mode, error))

    def rows(self):
        for (variant, group, metric, unit), items in self.groups.items():
            errors = [e for _, _, e in items]
            absolute = list(map(abs, errors))
            name, mode, _ = max(items, key=lambda x: abs(x[2]))
            yield dict(variant=variant, group=group, metric=metric, unit=unit,
                       n=len(items), bias=mean(errors), mae=mean(absolute),
                       mape_pct=mean(absolute) if unit == "pct" else "",
                       p95_abs=p95(absolute), max_abs=max(absolute),
                       worst_case=name, worst_mode=mode)


def references(rows):
    table = {}
    for r in rows:
        check((int(r["repeats"]), int(r["profiles"])) == (21, 2), "Unexpected repeat count")
        obs = {k + "_B": float(r[k]) for k in ("lr", "dr", "lw", "dw")}
        for prefix in ("", "repeat_", "ncu_"):
            for field in ("i_ns", "a_ns", "elapsed_ns", "overlap_ns", "actual_lag_ns"):
                obs[prefix + field] = float(r[prefix + field])
        check(all(math.isfinite(v) for v in obs.values()) and obs["lr_B"] > 0
              and obs["dr_B"] > 0 and obs["elapsed_ns"] > 0, "Invalid observations")
        table[r["case"], r["mode"]] = obs
    return table


def compare(variant, name, mode, args, pred, obs, summary):
    row = dict(variant=variant, case=name, mode=mode,
               **dict(zip(LAYOUT + ["lag_ns", "solo_i_ns", "solo_a_ns"], args)))
    for k in ("ki", "ka", "residual", "joined", "retries", "blocked", "runtime_s"):
        row[k] = pred[k]

    def score(metric, estimate, reference, unit):
        e = pct(estimate, reference) if unit == "pct" else estimate - reference
        row.update({f"pred_{metric}": estimate, f"obs_{metric}": reference,
                    f"err_{metric}_{unit}": e})
        summary.add(variant, name, mode, metric, unit, e)

    for metric, unit in (("lr_B", "pct"), ("dr_B", "pct"), ("elapsed_ns", "pct"),
                         ("lw_B", "B"), ("dw_B", "B"), ("overlap_ns", "ns")):
        score(metric, pred[metric], obs[metric], unit)
    for arm, solo in zip(("i", "a"), args[-2:]):
        if mode == ("A" if arm == "i" else "I"):
            continue
        span = arm + "_ns"
        score(span, pred[span], obs[span], "pct")
        if mode in JOINT + SERIAL:
            score(arm + "_slowdown", pred[span]/solo, obs[span]/solo, "pct")
            score(arm + "_extra_pct", 100*(pred[span]/solo - 1), 100*(obs[span]/solo - 1), "pp")
    if mode in ("I", "A"):
        score("k_dram_pct" if mode == "I" else "a_dram_pct",
              100 * pred["dr_B"]/pred["lr_B"], 100 * obs["dr_B"]/obs["lr_B"], "pp")
    return row


def stability(name, mode, lag, obs, summary):
    row = dict(case=name, mode=mode, lag_ns=lag, **obs)
    for prefix in ("repeat", "ncu"):
        for k in ("i_ns", "a_ns", "elapsed_ns", "overlap_ns", "actual_lag_ns"):
            x = obs[prefix + "_" + k]
            if k in ("overlap_ns", "actual_lag_ns"):
                unit, err = "ns", x - obs[k]
            elif obs[k]:
                unit, err = "pct", pct(x, obs[k])
            else:
                continue
            row[f"{prefix}_{k}_shift_{unit}"] = err
            summary.add("measurement", name, mode, prefix + "_" + k, unit, err)
    if mode in JOINT:
        e = obs["actual_lag_ns"] - lag
        row["release_error_ns"] = e
        summary.add("measurement", name, mode, "release", "ns", e)
    return row


def changes(variant, name, mode, models, refs, summary):
    for anchor in SERIAL + ("solo_sum",):
        row = dict(variant=variant, case=name, mode=mode, anchor=anchor)
        base = ("I", "A") if anchor == "solo_sum" else (anchor,)
        for k in ("lr_B", "dr_B", "elapsed_ns"):
            pb = sum(models[variant, name, m][k] for m in base)
            ob = sum(refs[name, m][k] for m in base)
            pj, oj = models[variant, name, mode][k], refs[name, mode][k]
            pd, od = pj - pb, oj - ob
            unit = "ns" if k == "elapsed_ns" else "B"
            err = pd - od
            row.update({f"pred_delta_{k}": pd, f"obs_delta_{k}": od, f"err_delta_{k}": err,
                        f"err_delta_{k}_pp": 100 * err/ob})
            metric = "delta_" + anchor + "_" + k
            summary.add(variant, name, mode, metric, unit, err)
            summary.add(variant, name, mode, metric, "pp", 100 * err/ob)
            if k == "elapsed_ns":
                row.update(pred_speedup=pb/pj, obs_speedup=ob/oj, speedup_error_pct=pct(pb/pj, ob/oj))
                summary.add(variant, name, mode, "speedup_" + anchor, "pct", row["speedup_error_pct"])
        yield row


def evaluate(out, commands, models, refs):
    summary = Summary()
    scores, shifts, deltas, costs, sensitivity, convergence = [], [], [], [], [], []
    for (name, mode), args in commands.items():
        obs = refs[name, mode]
        shifts.append(stability(name, mode, args[-3], obs, summary))
        base = models["primary", name, mode]
        for variant in VARIANTS:
            v = models[variant, name, mode]
            scores.append(compare(variant, name, mode, args, v, obs, summary))
            if mode in JOINT:
                deltas.extend(changes(variant, name, mode, models, refs, summary))
            if variant != "primary":
                sensitivity.append(dict(variant=variant, case=name, mode=mode,
                                        dr_shift_pct=pct(v["dr_B"], base["dr_B"]),
                                        elapsed_shift_pct=pct(v["elapsed_ns"], base["elapsed_ns"]),
                                        ki_shift_pp=100*(v["ki"] - base["ki"]),
                                        ka_shift_pp=100*(v["ka"] - base["ka"])))
    if FULL_KEY in commands:
        full = models[("full",) + FULL_KEY]
        for variant in ("full", "sample8", "primary", "sample128", "seed13"):
            v = models[(variant,) + FULL_KEY]
            denominator = (FULL if variant == "full" else VARIANTS[variant])[1]
            convergence.append(dict(variant=variant, case=FULL_KEY[0], mode=FULL_KEY[1],
                                    sample=denominator, **v, dr_diff_pct=pct(v["dr_B"], full["dr_B"]),
                                    elapsed_diff_pct=pct(v["elapsed_ns"], full["elapsed_ns"]),
                                    ki_diff_pp=100*(v["ki"]-full["ki"]),
                                    ka_diff_pp=100*(v["ka"]-full["ka"])))
        write(out / "convergence.csv", convergence)
    for variant in dict.fromkeys(k[0] for k in models):
        rows = [v for (label, _, _), v in models.items() if label == variant]
        times = [v["runtime_s"] for v in rows]
        residual = [100 * v["residual"] for v in rows]
        costs.append(dict(variant=variant, n=len(rows), total_s=sum(times), mean_s=mean(times),
                          p95_s=p95(times), max_s=max(times), mean_residual_pp=mean(residual),
                          p95_residual_pp=p95(residual), max_residual_pp=max(residual),
                          joined=sum(v["joined"] for v in rows), retries=sum(v["retries"] for v in rows),
                          blocked=sum(v["blocked"] for v in rows)))
    for key, rows in (("cases", scores), ("summary", list(summary.rows())), ("deltas", deltas),
                      ("measurement", shifts), ("sensitivity", sensitivity), ("cost", costs)):
        write(out / (key + ".csv"), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Fixed calibration ports.csv directory")
    parser.add_argument("--panel", type=Path, required=True, help="Reduced train or test directory")
    parser.add_argument("--probe", type=Path, required=True, help="Compiled probe.cpp")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    check(args.workers > 0, "Need at least one worker")
    out, probe = args.out, args.probe.resolve()
    out.mkdir(parents=True, exist_ok=True)
    check(not any(out.iterdir()), f"Output directory is not empty {out}")
    data = (args.panel / "bench.csv").read_bytes()
    bandwidth = rates((args.train / "ports.csv").read_bytes())
    panel, commands = inputs(read(data))
    begin = time.monotonic()
    models = predict(probe, commands, bandwidth, args.workers)
    duration = time.monotonic() - begin
    evaluate(out, commands, models, references(read(data)))
    record = dict(panel=panel, workers=args.workers, modes=len(commands), variants=VARIANTS,
                  ports_sha256=PORTS, bench_sha256=sha(data), l2_B_ns=bandwidth[0],
                  dram_B_ns=bandwidth[1], predictor_wall_s=duration, probe_sha256=sha(probe.read_bytes()),
                  script_sha256=sha(Path(__file__).read_bytes()),
                  results={p.name: sha(p.read_bytes()) for p in sorted(out.glob("*.csv"))})
    with (out / "run.json").open("x") as f:
        json.dump(record, f, sort_keys=True, indent=2)
        f.write("\n")
    print(f"{panel} {len(commands)} modes x {len(VARIANTS)} variants, {duration:.2f}s to predict")


if __name__ == "__main__":
    main()

"""Check two independent builds and bound sensitivity to omitted delay."""
from argparse import ArgumentParser
from collections import defaultdict
from math import isclose
from statistics import geometric_mean, median
from pathlib import Path

from traffic import read, check, write


def compare(reference, candidate, skip):
    a, b = read(reference), read(candidate)
    check(len(a) == len(b) and len(a), reference)
    count = 0
    for r, t in zip(a, b):
        check(r.keys() == t.keys(), reference)
        for k, v in r.items():
            if k in skip:
                continue
            count += 1
            if v != t[k]:
                check(isclose(float(v), float(t[k]), abs_tol=1.e-7, rel_tol=1.e-10),
                      (reference, k, v, t[k]))
    return dict(study=candidate.parent.name, table=reference.name, rows=len(a),
                checked_fields=count, ignored=" ".join(sorted(set(skip) & set(a[0]))))


def job(r, name):
    return r / f"jobs/v11-{name}-1224-a/archive/artifacts/out"


def replicate(e4, e5, again):
    for panel in ["train", "test"]:
        original = e4 / f"scoring/v11-sc-{panel}-1224-a/archive/artifacts/out"
        for name in ["cases.csv", "summary.csv", "deltas.csv"]:
            yield compare(original/name, again/panel/name, {"runtime_s"})
    for panel in ["scan", "scan4"]:
        yield compare(e4/panel/"scored.csv", again/panel/"scored.csv", set())
    for name in ["historical.csv", "calibration.csv"]:
        yield compare(job(e5, "fit")/name, again/"fit"/name, {"seconds"})
    yield compare(e5/"new/holdout.csv", again/"new/holdout.csv", {"seconds"})
    for panel in ["single", "sensitivity", "nominal"]:
        name = panel + "/runs.csv"
        yield compare(job(e5, "projection")/name, again/name, {"seconds"})
    originals = job(e5, "inspect")
    for path in sorted(originals.glob("*.csv")):
        yield compare(path, again/"inspect"/path.name, set())
    for path in sorted((e5/"analysis").glob("*.csv")):
        yield compare(path, again/"analysis"/path.name, {"mean_replay_s"})


def guard(e5):
    # A post hoc budget on the frozen critical path. This does NOT change
    # grants or recompute traffic. A uniform loss d per overlapping cycle
    # pushes completion to T + d*overlap by construction.
    rows = read(job(e5, "projection") / "nominal/runs.csv")
    directory = job(e5, "inspect")
    cases = [r for r in rows if r["arm"] == "async"]
    for panel in ("b8", "same_session"):
        cohort = [r for r in cases if r["batch"] == ("8" if panel == "b8" or
                  r["length"] != "131072" else "4")]
        denom = "native_us" if panel == "b8" else "best_native_us"
        by = defaultdict(list)
        steps = restricted = 0
        for r in cohort:
            case = "-".join(r[f] for f in ("profile", "length", "offset", "batch"))
            by[r["profile"] + "-" + r["length"]].append(
                (float(r[denom]), float(r["v11_us"]), float(r["overlap"])/2730))
            for s in read(directory / (case+".csv")):
                if float(s["full_both_cycles"]) > 1:
                    steps += 1
                    restricted += min(float(s["f"]), float(s["g"])) < 1-1.e-9
        for delta in [0, .05, .10, .20, .30]:
            budget = {k: median((n-a)/o for n, a, o in triplets) for k, triplets in by.items()}
            gains = {k: median(n/(a+delta*o) for n, a, o in triplets) for k, triplets in by.items()}
            losses = [k for k, v in gains.items() if v <= 1]
            yield dict(panel=panel, ref=denom, extra_per_overlap=delta, cases=len(by),
                       full_steps=steps, restricted=restricted, min_extra_break_even=min(budget.values()),
                       most_exposed=min(budget, key=budget.get), lo=min(gains.values()),
                       gmean=geometric_mean(gains.values()), losses=len(losses), affected=" ".join(losses))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for field in ("e4", "e5", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--again", type=Path)
    opts = p.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    if opts.again:
        write(opts.out / "reproduction.csv", replicate(opts.e4, opts.e5, opts.again))
    write(opts.out / "delay-budget.csv", guard(opts.e5))

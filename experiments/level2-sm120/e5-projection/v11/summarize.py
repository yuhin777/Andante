"""Summarize verified runs without fitting any parameters."""
from collections import defaultdict
from math import ceil
from pathlib import Path
from random import Random
from statistics import geometric_mean, mean, median
import argparse

from traffic import read, write, check, FIELDS


def group(rows, *keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def quantile(xs, q):
    return sorted(xs)[ceil(len(xs)*q)-1]


def metric(name, xs):
    a = list(map(abs, xs))
    return dict(metric=name, n=len(a), mean_signed=mean(xs), mean_abs=mean(a),
                p95_abs=quantile(a, .95), worst_abs=max(a))


def score_traffic(rows, name):
    for field in [*FIELDS, "l2", "dram", "reuse_err_pp"]:
        xs = [float(r[field if field.endswith("_pp") else "err_"+field]) for r in rows]
        yield dict(panel=name, **metric(field, xs))


def probe_stats(folder):
    rows = [r for r in read(folder / "cases.csv") if r["mode"] in ("joint", "plus", "minus")]
    costs = {r["variant"]: r for r in read(folder / "cost.csv")}
    for (variant,), points in group(rows, "variant").items():
        for k in ("lr_B", "dr_B", "elapsed_ns", "i_slowdown", "a_slowdown"):
            errors = [float(r["err_" + k + "_pct"]) for r in points]
            row = dict(variant=variant, **metric(k, errors),
                       mean_replay_s=costs[variant]["mean_s"])
            # Resample geometry clusters. Preserve all three releases.
            # Descriptive sensitivity to the finite panel, not a population CI.
            by_shape = list(group(points, "case").values())
            mae = [mean(abs(float(r["err_" + k + "_pct"])) for r in obs) for obs in by_shape]
            rng = Random(731)
            draws = sorted(sum(rng.choices(mae, k=len(mae)))/len(mae) for _ in range(5000))
            yield dict(**row, cluster_low=draws[124], cluster_high=draws[4874])


def pairs(rows):
    for key, two in group(rows, "profile", "length", "offset", "batch").items():
        a, s = sorted(two, key=lambda r: r["arm"])
        check(a["arm"] == "async" and s["arm"] == "serial" and
              a["native_us"] == s["native_us"], key)
        n = float(a["native_us"])
        best = float(a["best_native_us"]) if a["best_native_us"] else None
        result = dict(zip(("profile", "length", "offset", "batch"), key))
        result.update(native_us=n, best_native_us=best)
        for v in ("v10_", "v11_"):
            serial, joint = float(s[v+"us"]), float(a[v+"us"])
            result.update({v+"serial_us": serial, v+"async_us": joint, v+"n_s": n/serial,
                           v+"s_a": serial/joint, v+"n_a": n/joint,
                           v+"best_a": best/joint if best else None})
            for k in ("k_fraction", "scan_dram", "main_l2", "main_dram",
                      "main_joint", "scan_joint", "dram_busy", "l2_busy"):
                result[v+k] = float(a[v+k])
        result.update(change_pct=float(a["change_pct"]), full_us=float(a["full"])/2730,
                      key_l2_B=float(a["k_l2"]), kv_external=float(a["effective_kv_fraction"]))
        yield result


def shapes(paired):
    for _, obs in group(paired, "profile", "length", "batch").items():
        check(len(obs) == 3, "All three offset pairs required")
        yield {k: obs[0][k] if k in ("profile", "length", "batch") or obs[0][k] is None
               else median(r[k] for r in obs) for k in obs[0] if k != "offset"}


def panels(sh):
    for panel in ("b8", "same_session"):
        rows = [r for r in sh if (r["batch"] == "8" if panel == "b8"
                else r["batch"] == ("4" if r["length"] == "131072" else "8"))]
        check(len(rows) == 28, panel)
        for v in ("v10_", "v11_"):
            for k in ("n_s", "s_a", "n_a", "best_a"):
                if k == "best_a" and panel == "b8":
                    continue
                vals = [r[v+k] for r in rows]
                yield dict(panel=panel, version=v[:-1], ratio=k, shapes=len(vals),
                           wins=sum(x > 1 for x in vals), lo=min(vals), hi=max(vals),
                           median=median(vals), gmean=geometric_mean(vals))


def sensitivity(runs, base):
    nominal = {r["profile"]: r for r in base if r["batch"] == "8" and r["arm"] == "async"
               and r["length"] == "524288" and r["offset"] == "200000"}
    for (name,), rows in group(runs, "variant").items():
        def changes(k):
            return [100 * (float(r[k])/float(nominal[r["profile"]][k])-1) for r in rows]

        dt = changes("v11_us")
        largest = max(range(len(rows)), key=lambda j: abs(dt[j]))
        yield dict(variant=name, count=len(dt), min_pct=min(dt), max_pct=max(dt),
                   mean_abs_pct=mean(map(abs, dt)), worst_profile=rows[largest]["profile"],
                   max_abs_main_dram_pct=max(map(abs, changes("v11_main_dram"))),
                   max_abs_scan_dram_pct=max(map(abs, changes("v11_scan_dram"))),
                   max_final_time_change_pct=max(float(r["relative_change"])*100 for r in rows),
                   max_final_bin_delta_pp=max(float(r["max_bin_residual"])*100 for r in rows),
                   min_gain=min(float(r["v11_speedup"]) for r in rows))


def exposures(rows):
    for panel in ("b8", "same_session"):
        chosen = [r for r in rows if (r["batch"] == "8" if panel == "b8"
                  else r["batch"] == ("4" if r["length"] == "131072" else "8"))]
        shapes = group(chosen, "profile", "length")
        check(len(shapes) == 28 and all(len(v) == 3 for v in shapes.values()), panel)
        for label in ("v10", "base", "fixed_half", "k_cold", "main_cold", "cold"):
            for ref in ("native_us", "best_native_us"):
                paired = {k: median(float(r[ref])/float(r[label + "_us"]) for r in obs)
                          for k, obs in shapes.items() if all(r[ref] for r in obs)}
                losses = [f"{k[0]}-{k[1]}" for k, x in paired.items() if x <= 1]
                yield dict(panel=panel, variant=label, ref=ref, count=len(paired),
                           lo=min(paired.values()), hi=max(paired.values()),
                           gmean=geometric_mean(paired.values()), losses=len(losses),
                           cases=" ".join(losses))


def generate(e5, e4, out, replay=False):
    out.mkdir(parents=True, exist_ok=True)
    fit = e5 / "jobs/v11-fit-1224-a/archive/artifacts/out"
    paired = e5 / "jobs/v11-projection-1224-a/archive/artifacts/out"
    inspect = e5 / "jobs/v11-inspect-1224-a/archive/artifacts/out/exposure.csv"
    if replay:
        paired, fit, inspect = e5, e5 / "fit", e5 / "inspect/exposure.csv"
    if inspect.exists():
        write(out / "exposure.csv", exposures(read(inspect)))
    primary = read(paired / "nominal/runs.csv")
    all_pairs = list(pairs(primary))
    model = list(shapes(all_pairs))
    write(out / "paired.csv", all_pairs)
    write(out / "shapes.csv", model)
    write(out / "comparison.csv", panels(model))
    write(out / "sensitivity.csv", sensitivity(read(paired / "sensitivity/runs.csv"), primary))
    for panel in ("train", "test"):
        src = e4 / panel if replay else e4 / ("scoring/v11-sc-"+panel+"-1224-a/archive/artifacts/out")
        write(out / ("probes-"+panel+".csv"), probe_stats(src))
    history = read(fit / "historical.csv")
    records = [entry for (name,), rows in group(history, "panel").items()
               for entry in score_traffic(rows, name)]
    if (e5 / "new/holdout.csv").exists():
        records.extend(score_traffic(read(e5 / "new/holdout.csv"), "new"))
    write(out / "main.csv", records)
    for profile in ("scan", "scan4"):
        if not (e4 / profile / "scored.csv").exists():
            continue
        data = read(e4 / profile / "scored.csv")
        write(out / (profile + ".csv"), (dict(variant=variant, **metric(k, [float(r[k]) for r in rows]))
             for (variant,), rows in group(data, "variant").items()
             for k in ("err_lr", "err_dr", "fraction_error_pp", "half_err_dr")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("e5", "e4", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    generate(**vars(parser.parse_args()))

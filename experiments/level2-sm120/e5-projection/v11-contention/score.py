"""Score frozen timing forecasts and the paired architecture replay. No model imports."""
import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean as gm, mean, median


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def check(cond, why):
    if not cond:
        raise ValueError(why)


def groups(rows, *keys):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def percentile(v, p=.95):
    t = sorted(v)
    return t[math.ceil(len(t)*p)-1]


def architecture(root, out, extra=None):
    trials = read(root / "projection.csv")
    if extra is not None:
        stress = read(extra)
        seen = {(r["scenario"], r["profile"], r["length"], r["offset"]):r for r in trials}
        matched = 0
        for r in stress:
            x = r["scenario"]
            if x in ("base", "adverse"):
                check(r == seen[x, r["profile"], r["length"], r["offset"]], "replay changed")
                matched += 1
            else:
                check(x in ("external20", "external20_half"), "unknown stress")
                trials.append(r)
        check(matched==168 and len(stress)==336, "stress coverage")
    shapes = []
    for key, obs in groups(trials, "scenario", "profile", "length").items():
        scenario, name, length = key
        check(len(obs) == len({r["offset"] for r in obs}) == 3, key)
        for r in obs:
            check(int(r["batch"]) == 8, key)
            if scenario == "base":
                check(abs(float(r["nominal_us"])-float(r["predicted_us"])) < 1e-6, key)
        row = dict(scenario=scenario, profile=name, length=length)
        for label, numerator, denominator in [
            ("native", "native_us", "predicted_us"), ("serial", "serial_us", "predicted_us"),
            ("best", "best_us", "predicted_us"), ("v10", "v10_us", "predicted_us"),
            ("nominal", "nominal_us", "predicted_us"), ("native_serial", "native_us", "serial_us"),
            ("native_v10", "native_us", "v10_us"), ("mixed", "overlap_us", "predicted_us")]:
            values = [float(r[numerator])/float(r[denominator]) for r in obs if r[numerator]]
            check(len(values) == (0 if label == "best" and length == "131072" else 3), key)
            row[label] = median(values) if values else None
        row.update(predicted_us=median(float(r["predicted_us"]) for r in obs),
                   max_residual=max(float(r["residual"]) for r in obs))
        shapes.append(row)
    check(len(shapes) == (392 if extra is not None else 336), "scenario coverage")
    prefix = "extended-" if extra is not None else ""
    write(out / (prefix+"shapes.csv"), shapes)
    summary = []
    for (scenario,), obs in groups(shapes, "scenario").items():
        check(len(obs) == 28, scenario)
        for k in ("native", "serial", "best", "v10", "nominal", "native_serial", "native_v10"):
            src = [r for r in obs if r[k] is not None]
            slowest = min(src, key=lambda r: r[k])
            # Underprediction e relative to truth gives T_actual=T_predicted/(1-e).
            # Only perturb the modeled joint interval. Other clocks stay fixed.
            for e in ((0, .10, .15) if k in ("native", "serial", "best") else (0,)):
                ratios = [r[k]*(1-e) for r in src]
                summary.append(dict(scenario=scenario, baseline=k, underestimate_pct=e*100,
                                    shapes=len(src), geomean=gm(ratios), minimum=min(ratios),
                                    weakest=slowest["profile"]+"-"+slowest["length"],
                                    wins=sum(x > 1+1e-9 for x in ratios),
                                    ties=sum(abs(x-1) <= 1e-9 for x in ratios),
                                    margin_worst_pct=100*(1-1/min(ratios)),
                                    margin_mean_pct=100*(1-1/gm(ratios))))
    write(out / (prefix+"architecture.csv"), summary)


RELEASES = ("joint", "plus25", "minus25")
METHODS = ("independent", "M5", "admit", "sm", "dual", "l2only", "dramonly", "strong")
CLOCKS = ("i", "a", "wall")


def observations(bench):
    measured = {(r["case"], r["mode"]):r for r in bench}
    check(len(bench) == len(measured) == 924, "measurement coverage")
    for (case, label), r in measured.items():
        mode = label.removeprefix("control_")
        if mode not in RELEASES:
            continue
        ctrl = mode != label
        sci = measured[case, "control_I" if ctrl else "I"]
        sca = measured[case, "A"]
        ti, ta, lag = float(sci["i_ns"]), float(sca["a_ns"]), int(float(r["lag_ns"]))
        ideal = max(ti+max(0, -lag), ta+max(0, lag))
        i, a, wall = [float(r[k+"_ns"]) for k in ("i", "a", "elapsed")]
        ov = float(r["active_overlap_ns"])
        short = min(float(r["active_i_ns"]), float(r["active_a_ns"]))
        d = {k:r[k] for k in "case mode profile length n_i n_a policy fan".split()}
        d.update(scan="control" if ctrl else "real", release=mode, lag_ns=lag,
                 i_solo=ti, a_solo=ta, wall_solo=ideal, i_ns=i, a_ns=a, wall_ns=wall,
                 i_extra_pct=100*(i/ti-1), a_extra_pct=100*(a/ta-1),
                 wall_extra_pct=100*(wall/ideal-1),
                 wait_us=float(r["i_wait_proxy_ns"])/1000,
                 wait_extra_us=(float(r["i_wait_proxy_ns"])-float(sci["i_wait_proxy_ns"]))/1000,
                 i_cta_extra_pct=100*(float(r["i_cta_ns"])/float(sci["i_cta_ns"])-1),
                 launch_us=float(r["i_launch_span_ns"])/1000,
                 active_ns=ov, covered_pct=100*ov/short, edge_error_us=(float(r["actual_lag_ns"])-lag)/1000,
                 sm_count=float(r["i_sm_count"]), peak_sms=float(r["rep0_peak_sms"]),
                 mhz=float(r["i_clock_mhz"]), solo_mhz=float(sci["i_clock_mhz"]))
        yield d


def forecasts(root, obs):
    pairs = read(root/"pair.csv")
    table = {(r["case"], r["mode"], r["variant"]):r for r in pairs}
    check(len(table) == len(pairs) == 6468, "model coverage")
    for r in obs:
        lag = r["lag_ns"]
        for m in METHODS:
            if m == "independent":
                pred = [r[k+"_solo"] for k in CLOCKS]
                w = 0
                overlap = max(0, min(pred[0]+max(0, -lag), pred[1]+max(0, lag))-abs(lag))
            else:
                q = table[r["case"], r["mode"], m]
                check(float(q["lag_ns"]) == lag, "release")
                pred = [float(q[k+"_ns"]) for k in ("i", "a", "elapsed")]
                w, overlap = float(q["wait_ns"]), float(q["overlap_ns"])
            row = dict(**r, model=m, predicted_wait_us=w/1000, predicted_overlap_ns=overlap,
                       overlap_error_us=(overlap-r["active_ns"])/1000)
            for arm, expected in zip(CLOCKS, pred):
                actual = r[arm+"_ns"]
                row[arm+"_pred_ns"] = expected
                row[arm+"_err_us"] = (expected-actual)/1000
                row[arm+"_err_pct"] = 100*(expected/actual-1)
                row[arm+"_err_pp"] = 100*(expected-actual)/r[arm+"_solo"]
            yield row


def slices():
    return [(), ("n_i",), ("release",), ("fan",), ("profile",), ("n_i", "release"),
            ("n_i", "fan"), ("n_i", "release", "fan")]


def partitions(rows, index, optional):
    for fields in slices():
        for key, obs in groups(rows, *index, *fields).items():
            labels = dict.fromkeys([*index, *optional], "all")
            labels.update(zip([*index, *fields], key))
            yield labels, obs


def accuracy(points):
    for labels, obs in partitions(points, ["policy", "scan", "model"], ["n_i","release","fan","profile"]):
        for arm in CLOCKS:
            err = [r[arm+"_err_pct"] for r in obs]
            mag = [abs(e) for e in err]
            yield dict(**labels, arm=arm, n=len(err), mape=mean(mag), bias_pct=mean(err),
                       p95=percentile(mag), maximum=max(mag), over15=sum(v>15 for v in mag),
                       mae_us=mean(abs(r[arm+"_err_us"]) for r in obs),
                       mae_pp=mean(abs(r[arm+"_err_pp"]) for r in obs),
                       observed_pct=mean(r[arm+"_extra_pct"] for r in obs),
                       predicted_pct=mean(r[arm+"_extra_pct"]+r[arm+"_err_pp"] for r in obs))


def compare(points):
    """Paired bootstrap by shape, including every release and occupancy cell."""
    for (policy, scan), obs in groups(points, "policy", "scan").items():
        shape = groups(obs, "profile", "model")
        names = sorted(set(r["profile"] for r in obs))
        check(len(names) == 7 and all(len(v) == 18 for v in shape.values()), "balance")
        for arm in CLOCKS:
            mae = {k:mean(abs(r[arm+"_err_pct"]) for r in v) for k,v in shape.items()}
            for m, ref in [("M5","independent"), ("admit","M5"), ("sm","admit"), ("sm","M5"),
                           ("sm","independent"), ("dual","independent"), ("dual","M5"),
                           ("dual","sm"), ("l2only","sm"), ("dramonly","sm"), ("strong","sm")]:
                d = [mae[k,m]-mae[k,ref] for k in names]
                rng = random.Random(1231)
                draws = [sum(rng.choices(d,k=7))/7 for _ in range(5000)]
                yield dict(policy=policy, scan=scan, arm=arm, model=m, reference=ref, delta_pp=mean(d),
                           lower=percentile(draws,.025), upper=percentile(draws,.975),
                           better=sum(v<0 for v in d), shapes=len(names))


def pair_controls(obs):
    """Differences in normalized delays, preserving each arm's own clocks."""
    names = ("i_extra_pct", "a_extra_pct", "wall_extra_pct", "i_cta_extra_pct",
             "wait_extra_us", "launch_us", "covered_pct", "mhz", "edge_error_us", "peak_sms")
    for key, rows in groups(obs, "profile","length","n_i","fan","release").items():
        cell = {(r["policy"], r["scan"]):r for r in rows}
        check(len(cell) == len(rows) == 4, key)
        x = dict(zip(("profile","length","n_i","fan","release"), key))
        for col in names:
            for policy in ("green","shared"):
                hi, lo = (cell[policy,s][col] for s in ("real", "control"))
                x[policy+"_real_"+col] = hi
                x[policy+"_control_"+col] = lo
                x[policy+"_diff_"+col] = hi-lo
            x["interaction_"+col] = x["shared_diff_"+col]-x["green_diff_"+col]
        for policy in ("green", "shared"):
            q, c = (cell[policy,s] for s in ("real", "control"))
            x[policy+"_control_duration_pct"] = 100*(c["i_solo"]/q["i_solo"]-1)
            x[policy+"_clock_change_pct"] = 100*(q["mhz"]/q["solo_mhz"]-1)
        yield x


def mechanism(pairs):
    names = list(pairs[0])[5:]
    for labels, subset in partitions(pairs, [], ["n_i","release","fan","profile"]):
        result = dict(**labels, n=len(subset))
        for key in names:
            result[key] = mean(r[key] for r in subset)
        yield result


def diagnostics(points):
    for labels, obs in partitions(points, ["policy", "scan", "model"], ["n_i","release","fan","profile"]):
        y = [r["overlap_error_us"] for r in obs]
        w = [r["predicted_wait_us"]-r["wait_extra_us"] for r in obs]
        yield dict(**labels, n=len(obs), wait_us=mean(r["wait_extra_us"] for r in obs),
                   wait_bias_us=mean(w), wait_mae_us=mean(map(abs,w)),
                   overlap_us=mean(r["active_ns"] for r in obs)/1000,
                   overlap_bias_us=mean(y), overlap_mae_us=mean(map(abs,y)),
                   active=sum(r["active_ns"] > 0 for r in obs),
                   covered_pct=mean(r["covered_pct"] for r in obs))


def timing(root, panel, out):
    measurements = list(observations(read(panel/"bench.csv")))
    pts = list(forecasts(root, measurements))
    check(len(pts) == 4032, "concurrent point coverage")
    write(out/"points.csv", pts)
    write(out/"metrics.csv", list(accuracy(pts)))
    write(out/"diagnostics.csv", list(diagnostics(pts)))
    write(out/"bootstrap.csv", list(compare(pts)))
    controls = list(pair_controls(measurements))
    write(out/"paired.csv", controls)
    write(out/"mechanisms.csv", list(mechanism(controls)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--panel", type=Path)
    ap.add_argument("--extra", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    dest = args.out or args.root/"analysis"
    dest.mkdir(exist_ok=True, parents=True)
    architecture(args.root, dest)
    if args.extra:
        architecture(args.root, dest, args.extra)
    if args.panel:
        timing(args.root, args.panel, dest)

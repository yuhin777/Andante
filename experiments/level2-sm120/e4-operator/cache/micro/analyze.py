"""Score disjoint-SM transfers using the runtime arbiter and target solo calibration."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import groupby
from math import ceil, isclose
from pathlib import Path
import random
from statistics import correlation, mean, median
import subprocess

from observe import SOLO_I, SOLO_A, JOINT, counters, deltas, observations, require, write

TARGETS = ("index", "main", "elapsed")
MODELS = ("M0", "M1", "M2")


def quantile(data, p):
    return sorted(data)[ceil(len(data)*p)-1]


def groups(rows, keys):
    bins = defaultdict(list)
    for r in rows:
        bins[tuple(r[k] for k in keys)].append(r)
    return bins.items()


def solution(ti, ta, lag, x, y, a, b, ni, na):
    """Independent progressive filling and a solo tail, in nanoseconds."""
    if lag >= ti or -lag >= ta:
        return ti, ta, max(ti+max(0, -lag), ta+max(0, lag))
    wi = ni/x if ni else 1/max(x, y)
    wa = na/a if na else 1/max(a, b)
    lo, hi = 0., max(1/wi, 1/wa)
    for _ in range(65):
        mid = (lo+hi)/2
        f, g = min(1., mid*wi), min(1., mid*wa)
        if max(f*x+g*a, f*y+g*b) <= 1:
            lo = mid
        else:
            hi = mid
    f, g = min(1., lo*wi), min(1., lo*wa)
    share = min((ti-max(0, lag))/f, (ta-max(0, -lag))/g)
    di, da = ti+share*(1-f), ta+share*(1-g)
    return di, da, max(di+max(0, -lag), da+max(0, lag))


def predict(predictor, timing, solo, ports, board):
    """Only range 1/2 totals, target solo spans and prescribed releases enter requests."""
    inputs = []
    for obs in timing:
        scale = obs["scale_mib"]
        transfers = ["local"] if board == "5080" else ["absolute"]
        if board == "5090" and scale == 96:
            transfers.append("normalized")
        for transfer in transfers:
            name = obs["case"]
            if transfer == "normalized":
                name = name.replace("-c96-", "-c64-")
            factor = 1.5 if transfer == "normalized" else 1.
            rates = {}
            ti, ta, lag = obs["solo_i_ns"], obs["solo_a_ns"], obs["lag_ns"]
            for side, mode, t in (("i", SOLO_I, ti), ("a", SOLO_A, ta)):
                for link in ("l2", "dram"):
                    rates[side+"_"+link] = factor*solo[name, mode][link]/t/ports[link.upper()+"_pre"]
            params = dict(**obs, transfer=transfer, source_case=name, factor=factor,
                          l2_gbps=ports["L2_pre"], dram_gbps=ports["DRAM_pre"],
                          **rates, max_offer=max(rates.values()))
            for model in MODELS:
                ni, na = (obs["split"], 84-obs["split"]) if model == "M2" else (0, 0)
                req = ti, ta, lag, *(min(r, 1.) for r in rates.values()), ni, na
                inputs.append((model, params, req))
    text = "".join(" ".join(map(str, req))+"\n" for model, _, req in inputs if model != "M0")
    got = subprocess.run([predictor.resolve()], input=text, capture_output=True, check=True, text=True)
    lines = iter(got.stdout.splitlines())
    for model, params, req in inputs:
        ti, ta, lag = req[:3]
        if model == "M0":
            di, da, elapsed = ti, ta, max(ti+max(0, -lag), ta+max(0, lag))
        else:
            di, da, elapsed = map(float, next(lines).split())
            require(all(isclose(x, y, rel_tol=1e-10)
                        for x, y in zip((di, da, elapsed), solution(*req), strict=True)),
                    "event runtime disagrees with independent solution")
        row = dict(**params, model=model)
        for k, p in zip(TARGETS, (di/ti, da/ta, elapsed), strict=True):
            row["pred_"+k] = p
            row[k+"_error_pct"] = 100*(p/row[k]-1)
        yield row
    require(next(lines, None) is None, "extra prediction")


def bootstrap(blocks):
    """Resample entire cases, preserving the two planned offsets and all paired predictions."""
    rng = random.Random(1222)
    n = len(blocks)
    draws = [sum(rng.choices(blocks, k=n))/n for _ in range(2000)]
    return quantile(draws, .025), quantile(draws, .975)


def metrics(scores):
    bins = defaultdict(list)
    for r in scores:
        tags = ["all", r["panel"], "wc_"+str(r["wc"]), "lag_"+str(r["lag_pct"]),
                "simultaneous" if r["mode"] == JOINT else "staggered",
                "wc_fit" if r["wc"] <= 1 else "wc_over",
                "reuse_fit" if r["reuse_wc"] <= 1 else "reuse_over",
                "near_capacity" if .875 <= r["wc"] <= 1.125 else "far_capacity"]
        if r["nominal"] in (.9375, 1.0625):
            tags.append("unseen_ratios")
        for side in TARGETS[:2]:
            if r[side] >= 1.2:
                tags.append("high_"+side)
        for tag in tags:
            bins[r["scale_mib"], r["transfer"], r["model"], tag].append(r)
    for (scale, transfer, model, tag), sub in bins.items():
        for k in TARGETS:
            signed = [r[k+"_error_pct"] for r in sub]
            ae = list(map(abs, signed))
            worst = sub[ae.index(max(ae))]
            low = high = missed = unit = ""
            if tag == "all":
                blocks = [mean(abs(r[k+"_error_pct"]) for r in block)
                          for _, block in groups(sub, ["case"])]
                low, high = bootstrap(blocks)
            if k != "elapsed":
                unit = sum(r["pred_"+k] <= 1+1e-10 for r in sub)
                missed = sum(r["pred_"+k] <= 1+1e-10 and r[k] >= 1.2 for r in sub)
            yield dict(scale_mib=scale, transfer=transfer, model=model, group=tag, target=k, n=len(sub),
                       bias=mean(signed), mape=mean(ae), low=low, high=high,
                       p95=quantile(ae, .95), maximum=max(ae), worst=worst["case"],
                       delay=worst["lag_pct"], measured=worst[k], predicted=worst["pred_"+k],
                       predicted_unit=unit, missed=missed)


def paired(scores):
    for (scale,), rows in groups(scores, ["scale_mib"]):
        by_method = dict(groups(rows, ["transfer", "model"]))
        for (transfer, model), sample in by_method.items():
            if model == "M0":
                continue
            refs = [(transfer, "M0" if model == "M1" else "M1")]
            if transfer == "normalized":
                refs.append(("absolute", model))
            for base_transfer, base_model in refs:
                base = {(r["case"],r["mode"]): r for r in by_method[base_transfer, base_model]}
                for k in TARGETS:
                    key = k+"_error_pct"
                    blocks = [mean(abs(r[key])-abs(base[r["case"],r["mode"]][key]) for r in block)
                              for _, block in groups(sample, ["case"])]
                    low, high = bootstrap(blocks)
                    yield dict(scale_mib=scale, transfer=transfer, model=model,
                               base_transfer=base_transfer, base_model=base_model, target=k, cases=len(blocks),
                               delta_mape=mean(blocks), low=low, high=high)


def mechanism(scores, controls, changes):
    """Join timing and non-solo counters only after scoring. These are diagnostic associations."""
    by_case = {r["case"]: r for r in controls}
    predictions = {(r["case"], r["mode"]): r for r in scores if r["model"] == "M2"}
    for delta in changes:
        name, mode, order = delta["case"], delta["mode"], delta["order"]
        c, r = by_case[name], predictions[name, mode]
        bound = max(delta["l2_joint"]/r["l2_gbps"], delta["dram_joint"]/r["dram_gbps"])
        point = dict(**delta, lag_pct=r["lag_pct"], lag_ns=r["lag_ns"], overlap_samples=r["overlap_samples"],
                     i_serial=c[order+"_i"], a_serial=c[order+"_a"],
                     serial_ns=c[order+"_ns"], ideal_serial_ns=c["solo_i_ns"]+c["solo_a_ns"],
                     serial_gap_ns=c[order+"_gap_ns"], joint_service_floor_ns=bound,
                     joint_floor_vs_m2_pct=(bound/r["pred_elapsed"]-1)*100,
                     joint_floor_vs_obs_pct=(bound/r["elapsed"]-1)*100)
        point["serial_penalty_pct"] = 100*((point["serial_ns"]-point["serial_gap_ns"])/point["ideal_serial_ns"]-1)
        point["dram_excess_per_a_l2"] = delta["dram_excess"]/delta["l2_a"]
        for k in TARGETS:
            point[k], point["pred_"+k] = r[k], r["pred_"+k]
            point["residual_"+k+"_pct"] = 100*(r[k]/r["pred_"+k]-1)
        yield point


def ranks(values):
    ranks = [0.]*len(values)
    pos = 1
    for _, same in groupby(sorted(range(len(values)), key=values.__getitem__), key=values.__getitem__):
        indices = list(same)
        for j in indices:
            ranks[j] = pos + (len(indices)-1)/2
        pos += len(indices)
    return ranks


def associations(points):
    pairs = [("dram_history_pct", "serial_penalty_pct"), ("dram_history_pct", "a_serial")]
    for x in ("dram_excess_pct", "dram_overlap_pct", "l2_excess_pct"):
        for k in TARGETS:
            pairs.append((x, "residual_"+k+"_pct"))
    for keys in (["order", "mode"], ["order", "mode", "panel"], ["order", "mode", "scale_mib"]):
        for _, rows in groups(points, keys):
            for x, y in pairs:
                a, b = (ranks([r[k] for r in rows]) for k in (x, y))
                rho = correlation(a, b) if len(set(a)) > 1 and len(set(b)) > 1 else ""
                yield dict(order=rows[0]["order"], mode=rows[0]["mode"],
                           panel=rows[0]["panel"] if "panel" in keys else "all",
                           scale_mib=rows[0]["scale_mib"] if "scale_mib" in keys else "all",
                           x=x, y=y, n=len(rows), spearman=rho)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("profile", type=Path)
    p.add_argument("timing", type=Path)
    p.add_argument("predictor", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    board, cohort, _, seed = (args.timing/"args.txt").read_text().split()
    digests = {}
    raw = counters(args.profile, cohort, digests)
    ports, control, timed = observations(args.timing, cohort, board, digests)
    solo = {key: r for key, r in raw.items() if key[1] in (SOLO_I, SOLO_A)}
    scores = list(predict(args.predictor, timed, solo, ports, board))
    changes, stats = list(deltas(raw)), list(metrics(scores))
    out = args.out
    out.mkdir()
    write(out/"ports.csv", [dict(board=board, cohort=cohort, seed=seed, **ports)])
    write(out/"controls.csv", control)
    write(out/"timing.csv", timed)
    write(out/"scores.csv", scores)
    write(out/"metrics.csv", stats)
    write(out/"paired.csv", paired(scores))
    if board == "5080":
        points = list(mechanism(scores, control, changes))
        write(out/"counters.csv", raw.values())
        write(out/"mechanism.csv", points)
        write(out/"associations.csv", associations(points))
    for r in stats:
        if r["group"] == "all":
            print(board, r["scale_mib"], r["transfer"], r["model"], r["target"],
                  *("%.3f" % r[key] for key in ("bias", "mape", "low", "high", "p95", "maximum")))


if __name__ == "__main__":
    main()

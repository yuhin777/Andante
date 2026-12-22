"""Conditional interference validation on disjoint sources. Durations in ns."""
import argparse
from collections import defaultdict
import csv
import json
from math import ceil, isclose
from pathlib import Path
import random
from statistics import mean, median
import subprocess

from design import manifest

FRACTION = {"C": 1., "P": .5, "H": 0.}
SLAB = 8 << 20
V7 = (6241.52385907, 1669.70698278)
TARGETS = ("index", "main", "elapsed")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, rows):
    with path.open("x", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def quantile(data, p):
    return sorted(data)[ceil(len(data) * p) - 1]


def duration(r, client):
    return r[client + "_end"] - r[client + "_start"]


def measured(r):
    return max(r["i_end"], r["a_end"]) - min(r["i_start"], r["a_start"])


def overlap(r):
    return max(0, min(r["i_end"], r["a_end"]) - max(r["i_start"], r["a_start"]))


def groups(root, cohort):
    ordered = cohort == "winners"
    sms = 84 if ordered else 170
    lines = (root / (cohort + ".txt")).read_text().splitlines()
    if not ordered:
        seed = dict(train=1222, test=1223, repeat=1224)[cohort]
        require(lines == list(manifest(cohort, seed)), "design drift")
    data = defaultdict(lambda: defaultdict(list))
    with (root / ("order.csv" if ordered else cohort + ".csv")).open() as stream:
        for r in csv.DictReader(stream):
            name = r.pop("case")
            v = {k: int(x) for k, x in r.items()}
            data[name][v["mode"], v["lag_ns"]].append(v)
    require(set(data) == {s.split()[0] for s in lines}, "cohort coverage")
    for line in lines:
        name, n, i, im, ip, a, am, ap, reps, control, *lags = line.split()
        ni, na, reps = int(n), sms - int(n), int(reps)
        if ordered:
            words = int(lags.pop())
            require(ni == na == 42 and words in (524288, 2097152), "trace geometry")
        group = data[name]
        arms = [(1, "i"), (2, "a")] if na else [(1, "i")]
        expected, digests, base = {}, {}, []
        for mode, side in arms:
            solo = group[mode, 0]
            pilot = [duration(r, side) for r in solo if r["rep"] < 0]
            require(len(pilot) == 3, "pilot count")
            base.append(median(pilot))
            digests[side] = solo[0][side + "_digest"]
            expected[mode, 0] = -3
        lagmap = {int(int(l) * base[int(l) < 0] / 100): int(l) for l in lags}
        for lag in lagmap:
            expected[3, lag] = 0
        if int(control):
            expected.update({(4, 0): 0, (5, 0): 0})
        require(set(group) == set(expected), "unexpected modes or releases")
        for (mode, lag), rows in group.items():
            require(sorted(r["rep"] for r in rows) == list(range(expected[mode, lag], reps)), name)
            for r in rows:
                require(r["unique_sm"] == {1: ni, 2: na}.get(mode, sms), "SM count")
                require(r["control_ns"] == {4: base[-1], 5: base[0]}.get(mode, 0), "arithmetic duration")
                for j, side in arms:
                    if mode in (1, 2) and mode != j:
                        continue
                    if mode != 6-j:
                        require(r[side + "_digest"] == digests[side], "checksum")
                    times = [r[side + k] for k in ("_start", "_last_start", "_first_end", "_end")]
                    require(times == sorted(times) and times[3] > times[0], "bad interval")
            group[mode, lag] = [r for r in rows if r["rep"] >= 0]
        meta = dict(case=name, split=ni, layout=i+a, i_math=int(im), a_math=int(am),
                    i_bytes=SLAB*ni*int(ip), a_bytes=SLAB*na*int(ap))
        if ordered:
            meta.update(a_bytes=words*512, layout="P_ID", num_sources=sms)
        yield meta, group, lagmap


def observations(root, cohort):
    cases, ports, controls = [], {}, []
    for meta, group, lagmap in groups(root, cohort):
        si = median(duration(r, "i") for r in group[1, 0])
        if meta["split"] == 170:
            ports[meta["case"]] = meta["i_bytes"] / si
            continue
        sa = median(duration(r, "a") for r in group[2, 0])
        control = dict(**meta, solo_i_ns=si, solo_a_ns=sa)
        for j, side, solo in ((1, "i", si), (2, "a", sa)):
            rel = [abs(duration(r, side) / solo - 1) * 100 for r in group[j, 0]]
            control[side+"_solo_mad_pct"] = median(rel)
            control[side+"_vs_math"] = median(duration(r, side) for r in group[3+j, 0]) / solo
        controls.append(control)
        for lag, pct in lagmap.items():
            joint = group[3, lag]
            di, da = (median(duration(r, k) for r in joint) for k in "ia")
            elapsed = median(map(measured, joint))
            cases.append(dict(**meta, delay_pct=pct, lag_ns=lag, solo_i_ns=si, solo_a_ns=sa,
                              joint_i_ns=di, joint_a_ns=da, index=di/si, main=da/sa, elapsed=elapsed,
                              actual_overlap_ns=median(map(overlap, joint)),
                              overlap_samples=sum(overlap(r) > 0 for r in joint),
                              start_error_ns=max(abs(r["a_start"] - r["i_start"] - lag) for r in joint),
                              start_span_ns=max(r[k+"_last_start"]-r[k+"_start"] for r in joint for k in "ia"),
                              elapsed_mad_pct=median(abs(measured(r)/elapsed-1)*100 for r in joint)))
    return cases, ports, controls


def requests(case, caps, sources):
    # Inputs are solo measurements, the requested start offset and the manifest only.
    si, sa = case["solo_i_ns"], case["solo_a_ns"]
    ni, na = case["split"], case.get("num_sources", 170)-case["split"]
    rates = []
    for k, t, loc in zip("ia", (si, sa), case["layout"][:2], strict=True):
        if case["layout"] == "P_ID":
            l2, dram = (case[k+"_proxy_"+r]/t for r in ("l2", "dram"))
        else:
            l2 = case[k+"_bytes"]/t
            dram = l2*FRACTION[loc]
        rates.extend([l2/caps[0], dram/caps[1]])
    return (si, sa, case["lag_ns"], *(min(r, 1.) for r in rates),
            ni if sources else 0, na if sources else 0), rates


def closed_form(ti, ta, lag, x, y, a, b, ni, na):
    """Independent progressive filling followed by one shared interval and a solo tail."""
    if lag >= ti or -lag >= ta:
        return ti, ta, max(ti+max(0, -lag), ta+max(0, lag))
    i = ni/x if ni else 1/max(x, y)
    m = na/a if na else 1/max(a, b)
    def trial(s):
        return min(1., s*i), min(1., s*m)
    lo, hi = 0., max(1/i, 1/m)
    for _ in range(65):
        mid = (lo+hi)/2
        f, g = trial(mid)
        if max(f*x+g*a, f*y+g*b) <= 1:
            lo = mid
        else:
            hi = mid
    f, g = trial(lo)
    both = min((ti-max(0, lag))/f, (ta-max(0, -lag))/g)
    di, da = ti+both*(1-f), ta+both*(1-g)
    return di, da, max(di+max(0, -lag), da+max(0, lag))


def evaluate(cases, ports, exe, models):
    rows = []
    for model in models:
        caps = V7 if model.endswith("_frozen") else (ports["L2"], ports["DRAM"])
        params = [requests(r, caps, model.startswith("per_source")) for r in cases]
        data = "".join(" ".join(map(str, req)) + "\n" for req, _ in params)
        pred = subprocess.run([exe], input=data, text=True, capture_output=True, check=True).stdout.splitlines()
        for r, (req, rates), line in zip(cases, params, pred, strict=True):
            ti, ta, lag = req[:3]
            got = tuple(map(float, line.split()))
            require(all(isclose(x, y, rel_tol=1e-10) for x, y in zip(got, closed_form(*req), strict=True)),
                    "two-event solution disagrees with runtime")
            if model == "free":
                got = ti, ta, max(ti+max(0, -lag), ta+max(0, lag))
            record = dict(**r, model=model, l2_gbps=caps[0], dram_gbps=caps[1],
                          **dict(zip(("i_l2", "i_dram", "a_l2", "a_dram"), rates, strict=True)))
            for k, p in zip(TARGETS, (got[0]/ti, got[1]/ta, got[2]), strict=True):
                record["pred_"+k] = p
                record[k+"_error_pct"] = (p/r[k]-1)*100
            rows.append(record)
    return rows


def metrics(rows):
    bins = defaultdict(list)
    for r in rows:
        groups = ["all"]
        if abs(r["delay_pct"]) > 100:
            groups.append("disjoint")
        else:
            groups += ["overlap", r["layout"], "split"+str(r["split"]), "lag"+str(r["delay_pct"])]
            if not r["delay_pct"] and not r["i_math"] and not r["a_math"] and r["layout"] in ("CC", "PC"):
                groups.append("heavy"+str(r["split"]))
        for key in groups:
            bins[r["model"], key].append(r)
    for (model, key), sub in bins.items():
        for k in TARGETS:
            errors = [r[k+"_error_pct"] for r in sub]
            ae = list(map(abs, errors))
            worst = sub[ae.index(max(ae))]
            yield dict(model=model, group=key, target=k, n=len(sub), bias=mean(errors),
                       mape=mean(ae), p95=quantile(ae, .95), maximum=max(ae),
                       worst=worst["case"], delay=worst["delay_pct"],
                       measured=worst[k], predicted=worst["pred_"+k])


def bootstrap(rows):
    # Resample complete combinations, keeping all their staggerings together.
    by_case = defaultdict(list)
    for r in rows:
        if abs(r["delay_pct"]) < 100:
            by_case[r["model"], r["case"]].append(r)
    for model in sorted({m for m, _ in by_case}):
        for k in TARGETS:
            block = [mean(abs(r[k+"_error_pct"]) for r in sub)
                     for (m, _), sub in by_case.items() if m == model]
            rng = random.Random(1222)
            draws = [sum(rng.choices(block, k=len(block)))/len(block) for _ in range(2000)]
            yield dict(model=model, target=k, groups=len(block), mape=mean(block),
                       low=quantile(draws, .025), high=quantile(draws, .975))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", choices=["train", "test", "repeat"])
    p.add_argument("input", type=Path)
    p.add_argument("predictor", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--baseline", action="store_true")
    args = p.parse_args()
    cases, ports, controls = observations(args.input, args.cohort)
    models = ["free", "equal_client", "equal_client_frozen"]
    if not args.baseline:
        models += ["per_source", "per_source_frozen"]
    scores = evaluate(cases, ports, args.predictor.resolve(), models)
    stats = list(metrics(scores))
    args.out.mkdir()
    write(args.out / "scores.csv", scores)
    write(args.out / "controls.csv", controls)
    write(args.out / "metrics.csv", stats)
    write(args.out / "bootstrap.csv", list(bootstrap(scores)))
    (args.out / "ports.json").write_text(json.dumps(ports, indent=2)+"\n")
    print(ports)
    for r in stats:
        if r["group"] == "overlap" or (r["group"].startswith("heavy") and r["model"] == "equal_client"):
            print(r["model"], r["group"], r["target"], *("%.3f" % r[f] for f in ("bias","mape","p95","maximum")))


if __name__ == "__main__":
    main()

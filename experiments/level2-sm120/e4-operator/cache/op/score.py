"""Prepared-operator conditional validation. All observations are grouped after prediction."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean, median
import sys

from observe import STARTS, SETUPS, activity, check, differences, group, load, read, summarize
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"contention"))
from validate import TARGETS, evaluate, quantile, write

MODELS = dict(free="M0", equal_client="M1", per_source="M2")


def summarize_error(rows, name, field):
    se = [r[field+"_error_pct"] for r in rows]
    ae = list(map(abs, se))
    worst = rows[ae.index(max(ae))]
    return dict(group=name, model=worst["model"], target=field, n=len(rows),
                bias=mean(se), mape=mean(ae), p95=quantile(ae, .95), maximum=max(ae),
                worst=worst["case"], mode=worst["mode"], setup=worst["setup"],
                measured=worst[field], predicted=worst["pred_"+field])


def report(rows):
    bins = defaultdict(list)
    for r in rows:
        for k in TARGETS:
            hit = (max(r["index"], r["main"]) if k=="elapsed" else r[k]) >= 1.2
            extent = r["overlap_fraction"]
            pressure = max(r["i_l2"]+r["a_l2"], r["i_dram"]+r["a_dram"])
            groups = ["all", r["mode"], "profile_"+r["profile"], "context_"+r["length"],
                      "event_overlap_"+("none" if not extent else "lt50" if extent<.5 else "ge50"),
                      "offer_"+("lt0.8" if pressure<.8 else "lt1" if pressure<1 else "ge1"),
                      "main_D_L2_"+("lt.25" if r["read_share"]<.25 else "lt.5" if r["read_share"]<.5 else "ge.5"),
                      "held_profiles" if r["profile"] in ("dots_bf","mistral") else "other_profiles",
                      "high" if hit else "low"]
            for g in groups:
                bins[r["model"], k, r["setup"]+"/"+g].append(r)
            bins[r["model"], k, "pooled"].append(r)
    for (_, k, name), sub in bins.items():
        yield summarize_error(sub, name, k)


def bootstrap(rows):
    for g in SETUPS:
        for k in TARGETS:
            blocks = defaultdict(list)
            for r in rows:
                if r["setup"] == g:
                    blocks[r["model"], r["case"]].append(abs(r[k+"_error_pct"]))
            cases = sorted({c for _, c in blocks})
            for x, y in [("M0",None),("M1",None),("M2",None),("M2","M1"),("M2","M0")]:
                val = [mean(blocks[x,c])-(mean(blocks[y,c]) if y else 0) for c in cases]
                rng = random.Random(1222)
                sample = [sum(rng.choices(val, k=len(val)))/len(val) for _ in range(2000)]
                yield dict(setup=g, target=k, contrast=x+"-"+y if y else x, cases=len(cases),
                           estimate=mean(val), low=quantile(sample,.025), high=quantile(sample,.975))


def scores(timing, counts, ports, sms, exe):
    obs = []
    for (key,g,m), r in timing.items():
        if m not in STARTS:
            continue
        _, n, name = key.split("/")
        si, sa = timing[key,g,"I"]["i"], timing[key,g,"A"]["a"]
        ci, ca = counts[key,g,"I"], counts[key,g,"A"]
        obs.append(dict(case=key, profile=name, length=n, setup=g, mode=m, lag_ns=r["lag"],
                        layout="P_ID", split=128, num_sources=128+sms, solo_i_ns=si, solo_a_ns=sa,
                        i_proxy_l2=ci["l2"], i_proxy_dram=ci["dram"],
                        a_proxy_l2=ca["l2"], a_proxy_dram=ca["dram"], read_share=ca["dr"]/ca["lr"],
                        index=r["i"]/si, main=r["a"]/sa, elapsed=r["elapsed"],
                        overlap_fraction=r["overlap_ns"]/min(r["i"], r["a"]), sm_count=r["sm_count"],
                        launch_error=r["offset"]-r["lag"], i_wait=r["i_wait"],
                        index_vs_math=timing[key,g,"mathA"]["i"]/si, main_vs_math=timing[key,g,"mathI"]["a"]/sa,
                        main_after_scan=timing[key,g,"IA"]["a"]/sa, index_after_main=timing[key,g,"AI"]["i"]/si))
    rows = evaluate(obs, ports, exe, MODELS)
    for r in rows:
        r["model"] = MODELS[r["model"]]
        r["capped"] = int(max(r[x] for x in ("i_l2", "i_dram", "a_l2", "a_dram")) > 1)
    return rows


def screen(deltas, rows):
    """Preregistered decision screen. A positive screen still requires attribution."""
    selected = [r for r in deltas if r["setup"] == "warm_pair" and r["mode"] == "joint"]
    scores = [r for r in rows if r["setup"] == "warm_pair" and r["model"] == "M2"]
    decision = {}
    for n in ("131072", "262144"):
        def family(r):
            return r["key"].split("/")[1] == n
        pairs = defaultdict(list)
        for r in filter(family, selected):
            pairs[r["key"]].append(r["dr_overlap_pct"])
        check(len(pairs) == 5 and all(len(x)==2 for x in pairs.values()), "screen coverage")
        lower = [min(x) for x in pairs.values()]
        part = [r for r in scores if r["length"] == n]
        decision[n] = dict(median_over_both=median(lower), positive=sum(x>0 for x in lower),
                           all_bias=mean(r["elapsed_error_pct"] for r in part),
                           joint_bias=mean(r["elapsed_error_pct"] for r in part if r["mode"]=="joint"))
    decision["traffic_pass"] = all(v["median_over_both"] > 5 and v["positive"] >= 4
                                  for v in decision.values())
    decision["bias"] = mean(r["elapsed_error_pct"] for r in scores)
    decision["joint_bias"] = mean(r["elapsed_error_pct"] for r in scores if r["mode"]=="joint")
    # Diagnostic only. Bound a deliberately pessimistic translation by the isolated read budget.
    decision["max_fraction_stress"] = max(min(1., max(0., r["dr_overlap"]/r["main_residual"]))
                                           for r in selected if r["main_residual"]>0)
    return decision


def main(base, board, cohort, exe, out, initial=False):
    tags = load(base/"inputs/design.json")[cohort]
    ref = load(base/"inputs/reference.json")
    variant = "train-c" if cohort == "train" else "test-d"
    counters = "confirm-confirm" if cohort == "train" and not initial else variant
    source = base/("5080-"+counters)/"job/artifacts/output"
    target = base/(board+"-"+variant)/"job/artifacts/output"
    ports = load(base/"ports-5090.json")
    if board == "5080":
        probe = read(base/"ports-5080.csv")[0]
        ports = {k:float(probe[k+"_pre"]) for k in ("L2","DRAM")}
    digests = {}
    counts = summarize(group(source, "counter", tags, digests))
    source_digests = dict(digests)
    if board == "5090":
        # CUDA random_() with the same seed need not give identical bits across GPUs.
        # Require per-board identity. The scanner consumes private random bytes.
        digests = {}
    out.mkdir(parents=True)
    write(out/"activity.csv", list(activity(target)))
    verified = []
    for root, phases in ((source, ["counter"]), (target, ["time", "repeat", "trace"])):
        for phase in phases:
            items = load(root/(phase+"-verified.json"))
            check(sorted(t["key"] for t in items) == sorted(tags), "graph coverage")
            for t in items:
                k = t["key"]
                rec, prior = t["request"], ref[k]["request"]
                check(all(rec[x] == prior[x] for x in ("ids_sha256","maps_sha256","workload","context","seed")),
                      "changed address order")
                verified.append(dict(key=k, phase=phase, q=t["q_bytes"], k=t["k_bytes"], ids=t["id_write"],
                                     goal_ns=t["scan_template_ns"], **{x:int(rec[x+"_sha256"]==prior[x+"_sha256"])
                                     for x in ("inputs","output","results")}))
    write(out/"verified.csv", verified)
    samples = {}
    for phase in ("time","repeat"):
        timing = summarize(group(target, phase, tags, digests))
        write(out/(phase+".csv"), list(timing.values()))
        scoreset = scores(timing, counts, ports, 84 if board=="5080" else 170, exe)
        samples[phase] = scoreset
        write(out/(phase+"-scores.csv"), scoreset)
        write(out/(phase+"-metrics.csv"), list(report(scoreset)))
        write(out/(phase+"-intervals.csv"), list(bootstrap(scoreset)))
        if board == "5080" and phase == "time":
            write(out/"counts.csv", list(counts.values()))
            for key, t in counts.items():
                check(t["lag"] == timing[key]["lag"], "profile lag mismatch")
            deltas = list(differences(counts, timing))
            write(out/"deltas.csv", deltas)
            if cohort == "train":
                (out/"screen.json").write_text(json.dumps(screen(deltas, scoreset), indent=2)+"\n")
    check(digests.keys() == source_digests.keys(), "scanner coverage")
    write(out/"payload.csv", [dict(key=k, common=int(c), source=source_digests[k,c],
                                    target=digests[k,c]) for k,c in sorted(digests)])
    repeat = []
    for x,y in zip(*samples.values(),strict=True):
        if x["model"] != "M2":
            continue
        d = {k:x[k] for k in ("case","mode","setup")}
        check(all(y[k]==v for k,v in d.items()), "repeat correspondence")
        for k in (*TARGETS,"solo_i_ns","solo_a_ns"):
            d[k+"_drift_pct"] = 100*(y[k]/x[k]-1)
        repeat.append(d)
    write(out/"drift.csv", repeat)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("board", choices=["5080", "5090"])
    p.add_argument("cohort", choices=["train","test"])
    p.add_argument("predictor", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--initial", action="store_true", help="Report the original training capture")
    args = p.parse_args()
    main(args.root, args.board, args.cohort, args.predictor, args.out, args.initial)

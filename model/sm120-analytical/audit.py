"""Fail-closed development inventory. This diagnostic cannot issue a freeze receipt."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median

import controls
import custody
from custody import require, manifest, launch_roster, summarize
from development import check_native
from extract_grids import stock_graph
import hardware


def tag(c):
    if c["family"] == "legacy":
        return f'b{c["batch"]}-h{c["context_k"]}k'
    stamp = f'b{c["batch"]}-q{c["rows"]}-h{c["context_k"]}k-{c["locality"]}'
    return c["design"] + "-" + stamp + ("-" + c["path"] if c["family"] == "exact" else "")


def read(path):
    return custody.parse(path.read_bytes())


def rosters(profiles, fresh):
    graphs = {}
    for c in manifest("development"):
        if c["family"] == "legacy":
            graph = stock_graph(profiles / (tag(c)+".sqlite.gz"))
        elif c["family"] in ("operator", "exact"):
            stamp = tag(c)[3:].split("-exact")[0]
            graph = read(fresh / (stamp+".graph.json"))
        else:
            continue
        graphs[tag(c)] = launch_roster(c, graph)
    return graphs


def direction(rows, configs, controls_report, csv_path):
    by_id = {c["id"]: c for c in configs}
    lookup = {tuple(str(c[k]) for k in controls.AXES): c["id"] for c in configs if c["family"] == "control"}
    aux = defaultdict(list)
    with csv_path.open() as f:
        for point in csv.DictReader(f):
            if point["competitor"] == "memory":
                key = lookup[tuple(point[k] for k in controls.AXES)]
                aux[key].append(4*int(point["aux_loads"])*1e6/custody.positive(float(point["aux_us"])))
    require(set(aux) == {k for k,c in by_id.items() if c.get("competitor") == "memory"}
            and all(len(v) == controls.REPS for v in aux.values()), "incomplete competitor evidence")
    points = {p["case"]: p for p in rows}
    pairs = defaultdict(list)
    for axis in ("batch","rows","context_k","locality"):
        groups = defaultdict(list)
        for c in configs:
            if c["family"] == "operator":
                k = tuple(c[a] for a in ("batch","rows","context_k","locality","design") if a != axis)
                groups[k].append(dict(points[tag(c)], id=c["id"]))
        label = {"rows":"query", "context_k":"context"}.get(axis, axis)
        for group in groups.values():
            pairs[label].extend(controls._compare(a,b) for a,b in combinations(group, 2))
    for axis in ("tile","depth","locality","competitor"):
        for pair in controls_report["pairs"][axis]:
            label = axis
            if axis == "competitor":
                arms = {by_id[pair[k]]["competitor"] for k in ("left","right")}
                label = "bandwidth" if arms == {"none","memory"} else "contention"
            pairs[label].append(pair)
    require(set(pairs) == set(custody.P["directions"]), "missing matched axis")

    def stats(items):
        kept = [p for p in items if p["correct"] is not None]
        return dict(total=len(items), significant=len(kept), correct=sum(p["correct"] for p in kept),
                    accuracy=mean(p["correct"] for p in kept) if kept else None,
                    ratio_mape=mean(p["ape"] for p in kept) if kept else None)

    return dict(method="development matched operators and warp controls, paired memory intervention",
                axes={k:stats(v) for k,v in pairs.items()}, overall=stats(sum(pairs.values(), [])),
                auxiliary_payload_Bps={k:median(v) for k,v in aux.items()}, pairs=pairs)


def study(out, profiles, fresh, csv_path, db_path, shared_path):
    split = manifest("development")
    roster = rosters(profiles, fresh)
    d, k, x, c, predictions = [read(out/(name+".json")) for name in
                               ("development", "kernels", "exact", "controls", "predictions")]
    shared = read(shared_path)
    db = read(db_path)
    require(set(hardware.values(db)) == custody.PARAMETERS, "wrong parameter inventory")
    require(set(controls.CASES[i]["id"] for i in range(len(controls.CASES))) ==
            {r["id"] for r in c["points"]} and len(c["points"]) == len(controls.CASES),
            "missing development controls")
    micro = [p["ape"] for p in shared["points"]+c["points"]]
    require(Counter(p["probe"] for p in shared["points"]) ==
            Counter(c["probe"] for c in split if c["family"] == "shared"), "wrong shared subset")
    ordinary = {tag(c) for c in split if c["family"] in ("legacy","operator")}
    require(not d["missing_fresh"] and set(predictions) == ordinary, "missing development operators")
    for name in ("complete", "index_to_output", "roofline", *custody.P["stages"]):
        require(Counter(r["case"] for r in d["errors"][name]) == Counter(ordinary), "wrong case roster")
    required = Counter((case,metric) for case in ordinary for metric in roster[case])
    actual = Counter((r["case"], "kernel/"+r["family"]+"/"+r["name"]) for r in k["errors"])
    require(required == actual, f"launch mismatch {list((required-actual).items())[:2]}")
    require(Counter(r["case"] for r in x["errors"]) ==
            Counter(tag(c) for c in split if c["family"] == "exact"), "missing forced diagnostic")
    native = {}
    hashes = defaultdict(list)
    for cfg in split:
        if cfg["family"] != "operator":
            continue
        case = tag(cfg)
        evidence = read(fresh/(case+".json"))
        check_native(evidence)
        row = evidence["correctness"]
        hashes[case[3:]].append([[a[k] for k in ("ids_sha256","slots_sha256","output_sha256")] for a in row]
                                + [evidence["lse"]["sha256"]])
        native[case] = dict(lse_max=evidence["lse"]["max_abs"], elements=evidence["lse"]["elements"],
                            rows=sum(a["unique_winner_lists"] for a in row),
                            bf16_elements=sum(a["attention"]["elements"] for a in row),
                            bf16_misses=sum(a["attention"]["archive_tolerance_misses"] for a in row),
                            bf16_max_relative_rms=max(a["attention"]["relative_rms"] for a in row))
    require(all(len(v)==2 and v[0]==v[1] for v in hashes.values()), "B0/B1 functional mismatch")
    dirs = direction(d["errors"]["complete"], split, c, csv_path)
    metrics = {name:summarize(p["ape"] for p in d["errors"][name])
               for name in ("complete","index_to_output",*custody.P["stages"])}
    metrics.update(micro=summarize(micro), kernel=summarize(p["ape"] for p in k["errors"]),
                   slowdown=c["slowdown"], forced_grid=x["summary"])
    require(metrics["slowdown"]["count"]*3 == 2*len(c["points"]), "incomplete slowdown pairs")
    lim = custody.LIMIT
    status = {a:metrics[a]["mape"] <= lim[a+"_mape"] for a in ("complete","micro","kernel","slowdown")}
    for a in custody.P["stages"]:
        status[a] = metrics[a]["mape"] <= lim["each_major_stage_mape"]
    accuracy = dirs["overall"]["accuracy"]
    status.update(complete_p90=metrics["complete"]["p90"] <= lim["complete_p90"],
                  direction=accuracy is not None and accuracy >= lim["direction_accuracy_min"])
    return dict(accepted=False, split="development", protocol_sha256=custody.PROTOCOL_SHA,
                inventory=dict(Counter(c["family"] for c in split)), metrics=metrics, diagnostic_pass=status,
                outstanding=["this ordinary audit excludes separate LSE replays and full EXACT graphs",
                             "first QK and last store acknowledgement are estimates",
                             "blind comparison locked until independent complete custody evaluation"],
                parameter_classes=dict(Counter(p["category"] for p in db["parameters"].values())),
                database_sha256=custody.digest(db_path.read_bytes()), launch_rosters=roster, native=native,
                wall_seconds={case:p["wall_seconds"] for case,p in predictions.items()}, directions=dirs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","profiles","fresh","csv","db","shared"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    report = study(a.out, a.profiles, a.fresh, a.csv, a.db, a.shared)
    with (a.out/"audit.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["diagnostic_pass"], report["directions"]["overall"])

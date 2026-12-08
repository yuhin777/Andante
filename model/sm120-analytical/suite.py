"""Assemble the complete public development split and run the independent evaluator.

All analytical forecasts are serialized before measurement or comparator
labels are opened. This entry point cannot collect, seal or evaluate blind data.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from statistics import median

import audit
import calibrate
import controls
import custody as c
from custody import require
from development import check_native
import extract_grids
import full_validation as exact
import hardware
import kernels
import numerical_check
import predict
import software


def metric(group):
    return "kernel/"+group["family"]+"/"+group["name"]


def ordinary(cfg, d):
    require(type(d) is dict and set(d)==exact.WORK and d["fallback"]=={}
            and type(d["candidates"]) is dict and type(d["addresses"]) is list
            and len(d["addresses"])==cfg["batch"]*cfg["rows"]
            and all(type(row) is list and len(row)==512 for row in d["addresses"])
            and all(d[k]==cfg[k] for k in ("batch","rows","seed","locality","design"))
            and d["length"]==1024*cfg["context_k"], "Unexpected ordinary workload")
    # Parsing also checks the expected candidate key set and valid ranges.
    return c.checksum({k:v for k,v in d.items() if k!="design"})


def forecast(task):
    cfg, data, profiles, h, stock = task
    tag = audit.tag(cfg)
    if cfg["family"] == "exact":
        path = data/("stock-exact" if stock else "full-exact")
        graph = audit.read(path/(tag+".graph.json"))
        return graph, exact.forecast((path,tag,cfg,h,stock))
    hashes, evidence = {}, {}
    if cfg["family"] == "legacy":
        graph = extract_grids.stock_graph(profiles/(tag+".sqlite.gz"))
        d = dict(batch=cfg["batch"], rows=cfg["rows"], length=cfg["context_k"]*1024,
                 seed=cfg["seed"], design=cfg["design"])
    else:
        path = data/"fresh"
        raw = (path/(tag+".work.json")).read_bytes()
        dispatch = (path/(tag[3:]+".graph.json")).read_bytes()
        hashes = dict(work_sha256=c.digest(raw), graph_sha256=c.digest(dispatch))
        d, graph = c.parse(raw), c.parse(dispatch)
        evidence["pair_sha256"] = ordinary(cfg,d)
    roster = c.launch_roster(cfg,graph)
    w = predict.parse(dict(d, gemm=extract_grids.project(graph)))
    if cfg["family"]=="operator":
        evidence["slots"] = exact.slot_hashes(w)
    result = predict.predict(w,h)
    g = kernels.group(software.build(w,h),result["timeline"],h)
    require(list(roster)==[metric(i) for i in g], "Model and captured graph disagree")
    return graph, dict(id=cfg["id"], sidecars=hashes, prediction=result, kernels=g, **evidence)


def shared(cfg, h):
    p = cfg["probe"]
    require(p in calibrate.DEV, "Unknown shared pattern")
    words = 4 if p=="shared_v4" else 1
    stride = 1 if words==4 else int(p.removeprefix("shared_stride"))
    payload = 512*8*(160-32)*4*words
    return payload/h["mhz"], calibrate.shared_rate(h, stride, words)


def forecasts(a, out, configs, h):
    operators = [cfg for cfg in configs if "path" in cfg]
    operators.sort(key=lambda x: -x["batch"]*x["rows"])
    tasks = [(cfg,a.data,a.profiles,h,a.stock) for cfg in operators]
    paths, results = {}, {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for cfg,(graph,r) in zip(operators,pool.map(forecast,tasks),strict=True):
            key = cfg["id"]
            paths[key] = graph
            results[key] = r
    for cfg in configs:
        if cfg["family"]=="shared":
            payload,bw = shared(cfg,h)
            results[cfg["id"]] = dict(elapsed=payload/bw)
        elif cfg["family"]=="control":
            results[cfg["id"]] = dict(elapsed=controls.predict(cfg,h)["elapsed_us"])
    protocol = dict(source_sha256=c.source_hash(), protocol_sha256=c.PROTOCOL_SHA,
                    parameters_sha256=c.digest(a.db.read_bytes()))
    exact.save(out/"development-launches.json",paths)
    raw = out/"analytical.json"
    manifest = dict(split="development",manifest_sha256=c.checksum(configs),launches_sha256=c.checksum(paths))
    digest = exact.save(raw, dict(**protocol, **manifest, records=results))
    (out/"analytical.sha256").write_text(digest+"  analytical.json\n")
    encoded = raw.read_bytes()
    require(c.digest(encoded)==digest,"Analytical predictions changed")
    return paths, c.parse(encoded)["records"], protocol, manifest


def export_predictions(configs, results, anchor):
    rows = []
    for cfg in configs:
        key = cfg["id"]
        value = results[key]
        if "path" in cfg:
            pred = value["prediction"]
            times = dict(complete=pred["complete_us"],index_to_output=pred["index_to_output_us"])
            times.update({"stage/"+s:pred["stages_us"][s] for s in c.P["stages"]})
            times.update({metric(k):k["predicted_us"] for k in value["kernels"]})
            row = dict(id=key, times=times, first_qk_to_output=pred["first_qk_to_output_us"],
                       comparators=dict(ideal_roofline=pred["roofline_us"],
                            linear_scaling=anchor*cfg["batch"]*cfg["rows"],
                            pr34=dict(unsupported="Outside B32 Q1024 paper-only contract")))
        else:
            row = dict(id=key, times=value)
            if cfg.get("competitor")=="none":
                row["bandwidth"] = dict(method="paired_memory")
        rows.append(row)
    return rows


def kernel_samples(groups, activity):
    exact.kernel_points("validation",groups,activity)
    return {metric(g):x["samples_us"] for g,x in zip(groups,activity,strict=True)}


def operator(a,cfg,p,proof,fixtures):
    tag,family = audit.tag(cfg),cfg["family"]
    g = p["kernels"]
    if family=="exact":
        root = a.data/("stock-exact" if a.stock else "full-exact")
        y = audit.read(root/(tag+".json"))
        raw = (root/(tag+".activity.json")).read_bytes()
        require(c.digest(raw)==y["activity_sha256"], "Stale EXACT activities")
        act = c.parse(raw)
        checks = exact.verify(cfg,p,y,act,proof)
        exact.check_pair(fixtures, tag, y, a.stock)
        exact.replay_order(act["kernels"])
        samples = kernel_samples(g,act["kernels"])
    elif family=="legacy":
        y = audit.read(a.e1/(tag+".json"))
        replay = audit.read(a.data/"numerical01"/(tag+".json"))
        numerical_check.validate(replay,cfg)
        require(y["fixture_sha256"]==replay["fixture_sha256"], "Different legacy inputs")
        for k in ("ids_sha256","slots_sha256","output_sha256"):
            require([r[k] for r in y["correctness"]]==[r[k] for r in replay["correctness"]],
                    "Unlinked numerical replay")
        # Historical graph events have no LSE API. Bind only the matching untimed replay.
        checks = check_native(dict(y,lse=replay["lse"]))
        _, actual = kernels.profile(a.profiles/(tag+".sqlite.gz"))
        samples = {}
        for group,(symbol,duration) in zip(g,actual,strict=True):
            require(symbol==group["symbol"], "Unexpected historical launch")
            samples[metric(group)] = [c.positive(duration)]
    else:
        y = audit.read(a.data/"fresh"/(tag+".json"))
        act = audit.read(a.data/"activity"/(tag+".json"))
        require(act["replay_checked"] is True and y["design"]==cfg["design"]
                and y["locality"]==cfg["locality"] and
                all(y[k]==act[k]==d for k,d in p["sidecars"].items()), "Wrong native sidecars")
        checks = check_native(y)
        require(p["slots"] == [x["slots_sha256"] for x in y["correctness"]], "Wrong ordinary slots")
        pair = [p["pair_sha256"], y["environment"], y["lse"], y["correctness"]]
        require(fixtures.setdefault(tag[3:], pair) == pair, "Mismatched B0/B1 fixtures")
        if any("starts_us" in k or "streams" in k for k in act["kernels"]):
            exact.replay_order(act["kernels"])
        samples = kernel_samples(g,act["kernels"])
    require(y["status"]=="ok" and y["environment"]["gpu"]=="NVIDIA GeForce RTX 5090"
            and y["environment"]["sms"]==170 and y["batch"]==cfg["batch"]
            and y["rows_per_request"]==cfg["rows"] and y["length"]==1024*cfg["context_k"]
            and y["seed"]==cfg["seed"], "Wrong development measurement")
    samples.update(complete=y["uninstrumented"]["complete"]["samples_us"],
                   index_to_output=y["marked"]["index_to_output"]["samples_us"])
    samples.update({"stage/"+s:y["marked"][s]["samples_us"] for s in c.P["stages"]})
    row = dict(id=cfg["id"], times=samples, design=cfg["design"], path=cfg["path"],
               forced_rows=int(family=="exact"), checks=checks)
    if family=="exact":
        row["passes"] = y["score_passes"]
    return row


def measurements(a, configs, results, h):
    csv_path = a.data/"ctrl01"/"controls.csv"
    intervals = controls.load(csv_path,a.data/"ctrl01"/"controls.log")
    bandwidth = defaultdict(list)
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["competitor"]=="memory":
                key = tuple(row[k] for k in controls.AXES if k!="competitor")
                bandwidth[key].append(4*int(row["aux_loads"])*1e6/c.positive(float(row["aux_us"])))
    raw = calibrate.rows(a.e3/"samples.csv")
    driver = "stock_exact.py" if a.stock else "full_exact.py"
    proof = dict(intervention=(dict(stock_binary=True,source_sha256=exact.SOURCES) if a.stock
                               else exact.intervention(a.data/"full-exact")),
                 driver_sha256=c.digest((exact.ROOT/"probes"/driver).read_bytes()))
    records, fixtures = [], {}
    for cfg in configs:
        key = cfg["id"]
        if "path" in cfg:
            obs = operator(a,cfg,results[key],proof,fixtures)
        elif cfg["family"]=="shared":
            payload,_ = shared(cfg,h)
            rates = calibrate.paired(cfg["probe"],[r for r in raw if r["probe"]==cfg["probe"]],h["mhz"])
            obs = dict(id=key,times=dict(elapsed=[payload/x for x in rates]),validated=True)
        else:
            obs = dict(id=key,times=dict(elapsed=intervals[key]),validated=True)
            if cfg["competitor"]=="none":
                group = tuple(str(cfg[k]) for k in controls.AXES if k!="competitor")
                require(len(bandwidth[group])==controls.REPS,"Missing auxiliary observations")
                obs.update(bandwidth=dict(method="paired_memory"),auxiliary_Bps=median(bandwidth[group]),
                           evidence="ctrl01/controls.csv, matched disjoint memory warp group")
        records.append(obs)
    return records


def study(a):
    out = a.out
    out.mkdir(parents=True,exist_ok=False)
    configs = c.manifest("development")
    h = hardware.load(a.db)
    require(h["sms"]==170 and a.workers>0, "Expected a 170-SM device")
    exact.inventory(a.data/("stock-exact" if a.stock else "full-exact"),exact.cases())
    paths,results,binding,identity = forecasts(a,out,configs,h)
    # Only the named external comparator uses an observed anchor.
    anchor = audit.read(a.e1/"b1-h4k.json")["uninstrumented"]["complete"]["median_us"]/128
    predictions = dict(**identity, **binding, records=export_predictions(configs,results,anchor))
    c.predictions("development",predictions,paths)
    exact.save(out/"development-predictions.json",predictions)
    observed = dict(**identity, gpu="NVIDIA GeForce RTX 5090", sms=170,
                    records=measurements(a,configs,results,h))
    exact.save(out/"development-measurements.json",observed)
    report = c.evaluate("development",predictions,observed,paths)
    report.update(stock_binary=a.stock, linear_anchor="b1-h4k, includes the anchor in the custody statistic",
                  scope="Development gates only. No independent source review or blind release.",
                  legacy_lse="Untimed independent replay with matching fixture, winner, slot and output hashes")
    exact.save(out/"diagnostics.json",report)
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("e3","e1","profiles","data","db","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--stock",action="store_true",help="Use stock-binary stress inputs for both EXACT paths")
    result = study(p.parse_args())
    print(result["gates"])
    print({k:result["statistics"][k]["mape"] for k in ("micro","complete","kernel","slowdown")})

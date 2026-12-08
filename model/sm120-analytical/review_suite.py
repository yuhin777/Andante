"""Describe a completed development run and compare the same observations across revisions."""
import argparse
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import mean, median

from audit import read, tag
import custody as c
from custody import require
from full_validation import save


def load(root):
    raw = (root/"analytical.json").read_bytes()
    require((root/"analytical.sha256").read_text().split() == [c.digest(raw), "analytical.json"],
            "Stale analytical forecasts")
    graph, observed, forecasts = (read(root/("development-"+field+".json"))
                                 for field in ("launches", "measurements", "predictions"))
    report = read(root/"diagnostics.json")
    for key, value in c.evaluate("development", forecasts, observed, graph).items():
        require(c.checksum(report[key])==c.checksum(value), "Inconsistent archived result for "+key)
    return report, (c.checksum(observed), c.checksum(graph))


def summary(rows):
    ape = sorted(row["ape"] for row in rows)
    return dict(n=len(rows), mape=mean(ape), p50=median(ape), p90=ape[ceil(.90*len(ape))-1],
                mae=mean(row["absolute_error"] for row in rows),
                under=sum(r["predicted"]<r["measured"] for r in rows),
                worst=max(rows,key=lambda r:r["ape"]))


def review(root, previous=None):
    report, hashes = load(root)
    ids = {cfg["id"]:cfg for cfg in c.manifest("development")}
    sets, directions = defaultdict(list), defaultdict(list)
    for point in report["points"]:
        if "ape" not in point:
            continue
        name, cfg = point["metric"], ids[point["id"]]
        case = tag(cfg) if "path" in cfg else cfg.get("probe",cfg["id"])
        row = dict(point, case=case)
        sets[name].append(row)
        if name.startswith("kernel/"):
            sets["kernel"].append(row)
            sets[name.rsplit("/",1)[0]].append(row)
        if name=="complete":
            sets["complete/"+cfg["family"]+"/"+cfg["path"]].append(row)
        if name=="elapsed":
            sets["micro"].append(row)
    for pair in report["comparisons"]:
        directions[pair["axis"]].append(pair)
    stats = {}
    for axis, pairs in directions.items():
        active = [p for p in pairs if p["correct"] is not None]
        stats[axis] = dict(total=len(pairs), significant=len(active),
                           correct=sum(p["correct"] for p in active),
                           ties=sum(p["predicted_ratio"]==1 for p in active),
                           ratio_mape=mean(p["ratio_ape"] for p in active) if active else None)
    result = dict(distributions={k:summary(v) for k,v in sets.items()}, directions=stats, configs=ids,
                  units="us for durations and their MAE, dimensionless ratios for slowdown and APE",
                  labels_sha256=hashes[0], launches_sha256=hashes[1], stock_binary=report["stock_binary"])
    if previous:
        old, refs = load(previous)
        require(hashes==refs and report["stock_binary"]==old["stock_binary"],
                "Runs do not share all measurements and launch inputs")
        index = {(r["id"],r["metric"]):r for r in old["points"] if "ape" in r}
        changes = {}
        for k, values in sets.items():
            diff = []
            for v in values:
                before = index[v["id"],v["metric"]]
                diff.append(dict(id=v["id"],metric=v["metric"],case=v["case"],
                                 prior=before["ape"],current=v["ape"],delta=v["ape"]-before["ape"]))
            changes[k] = dict(improved=sum(r["delta"]<0 for r in diff),
                              worse=sum(r["delta"]>0 for r in diff),
                              unchanged=sum(r["delta"]==0 for r in diff),
                              mean_change=mean(r["delta"] for r in diff),
                              largest_increase=max((r for r in diff if r["delta"]>0),
                                                   key=lambda r:r["delta"], default=None))
        result["regressions"] = changes
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--previous",type=Path)
    a = p.parse_args()
    save(a.out,review(a.root,a.previous))

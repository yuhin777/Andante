"""Compare independent native inputs and repetition dispersion between boards."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev

from design import SOLOS, check, write
from freeze import doc, read, verify


def inputs(folder):
    verify(folder)
    fixtures = {}
    for spec in doc(folder/"sources.json").values():
        v = doc(folder/"time"/(spec["file"]+".json"))
        fixtures[v["name"]] = v
    digests, events = {}, {}
    for row in read(folder/"time/events.csv"):
        mode, case = row["mode"], row["case"]
        check(mode in SOLOS, "Unexpected pair")
        if mode == "I":
            val = row["i_digest"]
            check(val and digests.setdefault(case, val) == val, "Changed K checksum")
        rep = int(row["rep"])
        if rep >= 0:
            ns = sum(int(row[name+"1"])-int(row[name+"0"]) for name in ("a", "i"))
            group = events.setdefault((mode, case), {})
            check(rep not in group and ns > 0, "Invalid repeat")
            group[rep] = ns
    device = doc(folder/"device.json")
    board, repeats = device["gpu"].split()[-1], device["reps"]
    summary, large = [], []
    for client in SOLOS:
        cv, mad = [], []
        for (mode, case), times in events.items():
            if client != mode:
                continue
            check(set(times) == set(range(repeats)), "Missing trial")
            med = median(times.values())
            cv.append(stdev(times.values())/mean(times.values()))
            mad.append(median(abs(x-med) for x in times.values())/med)
            for rep, ns in times.items():
                if ns/med > 1.3:
                    large.append(dict(board=board, client=client, case=case, rep=rep,
                                      duration_ns=ns, median_ns=med))
        summary.append(dict(board=board, client=client, repeats=float(repeats), cases=len(cv),
                            median_cv=median(cv), max_cv=max(cv),
                            median_mad_ratio=median(mad), max_mad_ratio=max(mad)))
    return fixtures, digests, summary, large


def compare(left, right, output):
    a, k, u, s = inputs(left)
    b, m, v, t = inputs(right)
    check(a.keys() == b.keys() and k.keys() == m.keys(), "Unmatched cases")
    check(all(a[p].keys() == b[p].keys() for p in a), "Fixture fields changed")
    fixtures = {p: {z: a[p][z] == b[p][z] for z in a[p]} for p in a}
    reader = {p: k[p] == m[p] for p in k}
    output.mkdir(parents=True)
    for name, obj in (("fixture", fixtures), ("k", reader)):
        (output/(name+"-comparison.json")).write_text(json.dumps(obj, indent=2)+"\n")
    write(output/"independent-dispersion.csv", u+v)
    (output/"trials-over-1.3x.json").write_text(json.dumps(s+t, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("left", "right", "output"):
        p.add_argument(arg, type=Path)
    compare(**vars(p.parse_args()))

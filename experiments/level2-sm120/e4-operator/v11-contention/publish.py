"""Isolate solo timing and unpaired kernel windows before whole-run scoring."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

from design import check, rows, write


def records(raw, plan):
    order = defaultdict(list)
    for p in plan:
        order[p["case"]].append(p["mode"])
    with (raw/"time/activity.jsonl").open() as f:
        for line in f:
            data = json.loads(line)
            case = data["case"]
            events = sorted(data["kernels"], key=lambda v:v["begin"])
            start = [j for j,e in enumerate(events) if "mark_epoch" in e["name"]]
            check(len(start)==len(order[case]), f"Missing start in {case}")
            for mode, j in zip(order[case],start):
                trace = []
                for e in events[j+1:]:
                    name = e["name"]
                    if "mark_epoch" in name or "sweep_data" in name:
                        break
                    if "lag_delay" in name or name.startswith(("Memcpy", "Memset", "[memory]")):
                        continue
                    trace.append(e)
                check(trace, f"Empty trace for {case} {mode}")
                yield case,mode,trace


def publish(panel, raw, dest):
    plan = list(rows(panel))
    pilots = json.loads((raw/"pilots.json").read_bytes())
    values = defaultdict(list)
    modes = ("I","A","control_I")
    with (raw/"time/events.csv").open() as f:
        for r in csv.DictReader(f):
            mode = r["mode"]
            if mode in modes and int(r["rep"])>=0:
                dt = int(r["i1"])-int(r["i0"])+int(r["a1"])-int(r["a0"])
                check(dt>0, "Invalid solo")
                values[r["case"],mode].append(dt)
    table,windows = [], []
    for p in plan:
        mode,case = p["mode"],p["case"]
        if mode in modes:
            s = values[case,mode]
            check(len(s)==(2 if panel=="smoke" else 13), "Incomplete solo")
            pi,pa = pilots[case]
            t = median(s)
            table.append(dict(**p,pilot_i_ns=pi,pilot_a_ns=pa,
                              i_ns=t if mode!="A" else 0, a_ns=t if mode=="A" else 0,
                              elapsed_ns=t))
    write(dest/"solos.csv",table)
    for case,mode,trace in records(raw,plan):
        if mode in modes:
            origin = trace[0]["begin"]
            for j,k in enumerate(trace):
                check(("index_reader" in k["name"])==(mode!="A"), "Mixed solo activity")
                windows.append(dict(case=case,mode=mode,order=j,name=k["name"],
                    begin_ns=round((k["begin"]-origin)*1000),end_ns=round((k["end"]-origin)*1000),
                    stream=k["stream"]))
    check({(w["case"],w["mode"]) for w in windows}==set(values), "Incomplete solos")
    write(dest/"solo-activity.csv",windows)


if __name__=="__main__":
    publish(sys.argv[1], Path("out"), Path("out"))

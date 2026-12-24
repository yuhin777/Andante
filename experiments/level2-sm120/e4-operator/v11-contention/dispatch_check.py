"""Reconcile stream IDs and kernels before computing actual overlap."""

from collections import defaultdict
import json
from pathlib import Path
import sys

from design import check
from publish import records


def activity(src, raw, plan):
    sys.path.insert(0,str(src/"bundle"))
    from dispatch import attention

    sources = json.loads((src/"sources.json").read_bytes())
    lookup = {(p["case"],p["mode"]):p for p in plan}
    streams = defaultdict(lambda:defaultdict(set))
    # mark_epoch always uses I. The positive-release lag kernel uses A.
    with (raw/"time/activity.jsonl").open() as f:
        for line in f:
            doc = json.loads(line)
            case = doc["case"]
            modes = iter(p["mode"] for p in plan if p["case"]==case)
            for k in sorted(doc["kernels"], key=lambda z:z["begin"]):
                if "mark_epoch" in k["name"]:
                    mode = next(modes)
                    streams[case]["i"].add(k["stream"])
                if "lag_delay" in k["name"]:
                    who = "a" if "plus" in mode else "i"
                    streams[case][who].add(k["stream"])
    active = {}
    for case, mode, trace in records(raw,plan):
        p=lookup[case,mode]
        bare=mode.removeprefix("control_")
        scanner=[k for k in trace if "index_reader" in k["name"]]
        main=[k for k in trace if "index_reader" not in k["name"]]
        check(len(scanner)==int(bare!="A"), f"Unexpected scanner launch {case}")
        check(bool(main)==(bare!="I"), f"Unexpected consumer {case}")
        streams[case]["i"].update(k["stream"] for k in scanner)
        streams[case]["a"].update(k["stream"] for k in main)
        calls = []
        if main:
            names=[k["name"] for k in main]
            profile=p["profile"]
            backend=sources[p["key"]]["request"]["validation"]["backend"]
            calls = attention(profile,backend,names)
            if profile in ("csa","glm","ernie"):
                sym = "map_batch" if profile=="csa" else "map_ids_kernel"
                check(any(sym in name for name in names), "Missing mapping dispatch")
        start,end=(scanner[0]["begin"],scanner[0]["end"]) if scanner else (0,0)
        merged=[]
        for k in main:
            if merged and merged[-1][1] >= k["begin"]:
                merged[-1][1]=max(merged[-1][1],k["end"])
            else:
                merged.append([k["begin"],k["end"]])
        overlap=sum(max(0,min(end,b)-max(start,a)) for a,b in merged)
        active[case,mode]=dict(active_overlap_ns=round(overlap*1000),
            active_i_ns=round((end-start)*1000), active_a_ns=round(sum(b-a for a,b in merged)*1000),
            active_lag_ns=round((merged[0][0]-start)*1000) if merged and scanner else 0,
            attention_calls=len(calls))
    for name, sets in streams.items():
        check(len(sets["i"])==len(sets["a"])==1 and sets["i"]!=sets["a"],
              f"Dispatch escaped designated streams {name} {sets}")
    check(active.keys()==lookup.keys(), "Missing activities")
    return active

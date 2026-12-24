"""Validate native dispatch, placement and event times from the managed archive."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import tempfile

from design import BUNDLE, GPU, check, rows, sha, write
from dispatch_check import activity
from publish import publish


def doc(path):
    return json.loads(path.read_bytes())


def validate(raw,src,plan):
    check((raw/"exit").read_text().strip()=="0", "Acquisition failed")
    hashes = {v.split("  ")[1]:v.split("  ")[0] for v in (raw/"SHA256SUMS").read_text().splitlines()}
    actual = {"./"+str(p.relative_to(raw)):sha(p) for p in raw.rglob("*")
              if p.is_file() and p.name!="SHA256SUMS"}
    check(hashes==actual,"Raw hashes")
    with (src/"design.csv").open() as f:
        check(list(csv.DictReader(f))==[{k:str(v) for k,v in p.items()} for p in plan],"Plan changed")
    data = raw/"time"
    meta = doc(data/"device.json")
    check(meta["bundle"]==BUNDLE and meta["uuid"]==GPU and meta["sms"]==84,
          "Device or operator changed")
    for n in ("8","64"):
        check(meta["resources"][n]["local"]==0 and meta["resources"][n]["resident"]>=1,
              "Scanner spills or cannot fit")
    sources = doc(src/"sources.json")
    check(set(sources)=={r["key"] for r in plan},"Missing fixture")
    for key,source in sources.items():
        x = doc(data/(source["file"]+".json"))
        check(x["ids_sha256"]==source["request"]["ids_sha256"] and
              x["maps_sha256"]==source["request"]["maps_sha256"] and
              x["map_sha256"]==source["map_sha256"],f"Physical support mismatch {key}")


def placement(data,p):
    """An oversized probe on each stream individually rules out scheduling by the other."""
    d = doc(data/(p["case"]+"-zones.json"))
    a,b = set(),set()
    check(len(d["samples"])==3,"Missing probes")
    for pair in d["samples"]:
        for ids,sample in zip((a,b),pair,strict=True):
            check(len(sample)==168 and all(x[2]>x[1] and x[3]>0 for x in sample),"Bad probe")
            ids.update(x[0] for x in sample)
    check(d["zones"]==[sorted(a),sorted(b)],"Zone summary")
    check(len(a)==p["i_capacity"] and len(b)==p["n_a"] and len(a|b)==84,"Bad capacities")
    check(len(a&b)==(0 if p["policy"]=="green" else 84),"SM overlap")
    return a,b


def event(p,r,pilot,eligible,digests):
    mode = r["mode"].removeprefix("control_")
    a,b,c,d = [int(r[k]) for k in ("i0","i1","a0","a1")]
    i,j,k = [int(r[v]) for v in ("k_start","k_last","k_end")]
    pi,pa = pilot
    pct=p["lag_pct"]
    lag=pi*pct//100 if pct>=0 else -(pa*(-pct)//100)
    check(int(r["lag_ns"])==lag,"Lag command")
    check(0<=a<b if mode!="A" else a==b==0,"I span")
    check(0<=c<d if mode!="I" else c==d==0,"A span")
    check((mode!="IA" or b<=c) and (mode!="AI" or d<=a),"Serial ordering")
    sms = list(map(int,r["sm_ids"].split()))
    check(len(sms)==(p["n_i"] if b else 0) and set(sms)<=eligible,"Scanner SM mismatch")
    if b:
        check(0<i<=j<=k and float(r["i_clock_mhz"])>0, "Gate order or clock")
        if not p["mode"].startswith("control"):
            digest = r["i_digest"]
            check(digest and digests.setdefault((p["key"],p["fan"]),digest)==digest,
                  "Reader contents changed")
    start=min(a,c) if b and d else max(a,c)
    return dict(lag_ns=lag,pilot_i_ns=pi,pilot_a_ns=pa,i_ns=b-a,a_ns=d-c,
        elapsed_ns=max(b,d)-start,overlap_ns=max(0,min(b,d)-max(a,c)),
        actual_lag_ns=c-a if b and d else 0,i_sm_count=len(set(sms)),
        i_launch_span_ns=int(r["launch_span_ns"]),i_cta_ns=k-i,i_gate_span_ns=j-i,
        i_wait_proxy_ns=i-a if b else 0,max_slip_ns=int(r["max_slip_ns"]),
        mean_slip_ns=float(r["mean_slip_ns"]),late_fraction=float(r["late_fraction"]),
        i_clock_mhz=float(r["i_clock_mhz"]),gate_overlap_ns=max(0,min(k,d)-max(i,c)))


def occupancy(data,p):
    case,mode=p["case"],p["mode"]
    if mode=="A":
        return dict(rep0_peak_sms=0,rep0_peak_ctas=0,rep0_mean_ctas=0)
    raw = doc(data/(case+"-"+mode+".json"))["warps"]
    check(len(raw)==128 and all(v[2]>v[0] and v[8]>0 for v in raw),"Warp census")
    n=p["warps"]
    edges=[]
    for j in range(0,128,n):
        w=raw[j:j+n]
        sms={v[3] for v in w}
        check(len(sms)==1,"CTA moved")
        sm=sms.pop()
        left,right=max(v[0] for v in w),min(v[2] for v in w)
        check(left<right,"No common warp interval")
        edges.extend(((left,1,sm),(right,-1,sm)))
    depth=defaultdict(int)
    peak,live=0,0
    for t,delta,sm in sorted(edges):
        depth[sm]+=delta
        peak=max(peak,sum(v>0 for v in depth.values()))
        live=max(live,sum(depth.values()))
    total=sum(-d*t for t,d,sm in edges)
    return dict(rep0_peak_sms=peak,rep0_peak_ctas=live,
                rep0_mean_ctas=total/(max(edges)[0]-min(edges)[0]))


def run(src,raw,panel,out):
    plan=list(rows(panel))
    validate(raw,src,plan)
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        dest=Path(temp)
        publish(panel,raw,dest)
        for name in ("solos.csv","solo-activity.csv"):
            check(sha(dest/name)==sha(raw/name),f"Solo export mismatch {name}")
            if (out/name).exists():
                check(sha(dest/name)==sha(out/name),"Early input changed")
            else:
                (out/name).write_bytes((dest/name).read_bytes())
    starts=doc(raw/"pilots.json")
    active=activity(src,raw,plan)
    data=raw/"time"
    zones,keys={},{}
    for p in plan:
        keys[p["case"],p["mode"]]=p
        if p["case"] not in zones:
            zones[p["case"]]=placement(data,p)
    digests={}
    repetitions=2 if panel=="smoke" else 13
    measured,pilots=defaultdict(dict),defaultdict(list)
    samples=[]
    with (data/"events.csv").open() as f:
        for order,r in enumerate(csv.DictReader(f)):
            check(int(r["order"])==order,"Order changed")
            case,mode=r["case"],r["mode"]
            key=case,mode
            rep=int(r["rep"])
            p=keys[key]
            dt=event(p,r,starts[case],zones[case][0],digests)
            if rep<0:
                check(mode in ("I","A"),"Pilot on concurrent data")
                pilots[key].append(dt["elapsed_ns"])
            else:
                check(rep not in measured[key],"Duplicate sample")
                measured[key][rep]=dt
                samples.append(dict(case=case,mode=mode,rep=rep,order=order,**dt))
    check(set(keys)==set(measured),"Missing case")
    summary=[]
    for (case,mode),p in keys.items():
        key=case,mode
        check(set(measured[key])==set(range(repetitions)),"Wrong count")
        if mode in ("A","I"):
            check(len(pilots[key])==5 and median(pilots[key])==starts[case][int(mode=="A")],
                  "Pilot value changed")
        z,v=zones[case]
        dt={k:median(x[k] for x in measured[key].values()) for k in measured[key][0]}
        check(mode not in ("IA","AI") or active[key]["active_overlap_ns"]==0,"CUPTI serial overlap")
        summary.append(dict(**p,**dt,**active[key],**occupancy(data,p),repeats=repetitions,
                            i_zone=len(z),a_zone=len(v),intersection=len(z&v)))
    write(out/"bench.csv",summary)
    write(out/"samples.csv",samples)
    write(out/"placement.csv",[dict(case=c,i_zone=len(z),a_zone=len(v),intersection=len(z&v),
        i_ids=" ".join(map(str,sorted(z))),a_ids=" ".join(map(str,sorted(v))))
        for c,(z,v) in zones.items()])
    print(len(zones),"conditions",len(summary),"modes",len(samples),"timing samples")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel",choices=("test","smoke"))
    for arg in ("src","raw","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    run(**vars(parser.parse_args()))

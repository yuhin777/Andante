"""Validate native dispatch, placement and event times from the managed archive."""

from collections import defaultdict
from pathlib import Path
from statistics import median
import sys
from design import BUNDLE,SOLOS,check,rows,sha,write
from freeze import doc,read,verify


def solo_table(base,plan):
    pilots=doc(base/"pilots.json")
    samples=defaultdict(list)
    reps=doc(base/"device.json")["reps"]
    for r in read(base/"time/events.csv"):
        check(r["mode"] in SOLOS,"Unexpected concurrent command during solo")
        if int(r["rep"])>=0:
            dt=int(r["a1"])-int(r["a0"])+int(r["i1"])-int(r["i0"])
            check(dt>0,"Bad duration")
            samples[r["case"],r["mode"]].append(dt)
    data=[]
    for p in plan:
        case,mode=p["case"],p["mode"]
        if mode not in SOLOS:
            continue
        values=samples[case,mode]
        check(len(values)==reps,"Missing solo")
        pi,pa=pilots[case]
        t=median(values)
        data.append(dict(**p,pilot_i_ns=pi,pilot_a_ns=pa,i_ns=t if mode!="A" else 0,
                         a_ns=t if mode=="A" else 0,elapsed_ns=t))
    return data


def placement(data,p,sms):
    """An oversized probe on each stream individually rules out scheduling by the other."""
    d = doc(data/(p["case"]+"-zones.json"))
    a,b = set(),set()
    check(len(d["samples"])==3,"Missing probes")
    for pair in d["samples"]:
        for ids,sample in zip((a,b),pair,strict=True):
            check(len(sample)==2*sms and all(x[2]>x[1] and x[3]>0 for x in sample),"Bad probe")
            ids.update(x[0] for x in sample)
    check(d["zones"]==[sorted(a),sorted(b)],"Zone summary")
    check(len(a)==p["i_capacity"] and len(b)==p["n_a"] and len(a|b)==sms,"Bad capacities")
    check(len(a&b)==(0 if p["policy"]=="green" else sms),"SM overlap")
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


def reduce_panel(solo,joint,out):
    check(doc(joint/"cut.json")["solo_sha256"]==verify(solo),"Unregistered solo")
    verify(joint)
    meta=doc(solo/"device.json")
    check(meta==doc(joint/"device.json") and meta["bundle"]==BUNDLE,"Runtime changed")
    sms,reps=meta["sms"],meta["reps"]
    candidates=doc(solo/"availability.json")
    green=[int(n) for n,v in candidates.items() if v["available"]]
    plan=list(rows(sms,green))
    lookup={(r["case"],r["mode"]):r for r in plan}
    pilots=doc(solo/"pilots.json")
    check(pilots==doc(joint/"pilots.json"),"Release commands changed")
    check([{k:str(v) for k,v in r.items()} for r in solo_table(solo,plan)]==read(solo/"solos.csv"),
          "Solo export changed")
    for src in doc(solo/"sources.json").values():
        path="time/"+src["file"]+".json"
        check(sha(solo/path)==sha(joint/path),"Different native fixture")
    samples,zones,registry,per_rep=[],[],{},[]
    seen,pilot_samples=defaultdict(dict),defaultdict(list)
    for phase,base in (("solo",solo),("joint",joint)):
        check(doc(base/"config.json")["phase"]==phase,"Wrong stage")
        check([{k:str(v) for k,v in p.items()} for p in plan]==read(base/"design.csv"),"Design drift")
        allocated={}
        for p in plan:
            case=p["case"]
            if case not in allocated:
                i,a=placement(base/"time",p,sms)
                allocated[case]=i,a
                zones.append(dict(phase=phase,case=case,i_zone=len(i),a_zone=len(a),
                                  intersection=len(i&a),i_ids=" ".join(map(str,sorted(i))),
                                  a_ids=" ".join(map(str,sorted(a)))))
        for order,r in enumerate(read(base/"time/events.csv")):
            case,mode=r["case"],r["mode"]
            check(order==int(r["order"]) and (phase=="solo")== (mode in SOLOS),"Mode crossover")
            key=case,mode
            rep=int(r["rep"])
            i,a=allocated[case]
            val=event(lookup[key],r,pilots[case],i,registry)
            if rep<0:
                check(mode in ("I","A"),"Unauthorized pilot")
                pilot_samples[key].append(val["elapsed_ns"])
            else:
                check(rep not in seen[key],"Duplicate sample")
                seen[key][rep]=val
                samples.append(dict(case=case,mode=mode,phase=phase,rep=rep,order=order,**val))
    check(set(lookup)==set(seen),"Missing condition")
    summary=[]
    for key,p in lookup.items():
        case,mode=key
        if mode in ("I","A"):
            check(len(pilot_samples[key])==5 and
                  median(pilot_samples[key])==pilots[case][int(mode=="A")],"Wrong pilot")
        check(set(seen[key])==set(range(reps)),"Missing rep")
        dt={k:median(r[k] for r in seen[key].values()) for k in seen[key][0]}
        raw=(solo if mode in SOLOS else joint)/"time"
        summary.append(dict(**p,**dt,active_overlap_ns="",active_i_ns="",active_a_ns="",
                      active_lag_ns="",attention_calls="",**occupancy(raw,p),repeats=reps,
                      i_zone=p["i_capacity"],a_zone=p["n_a"],
                      intersection=sms if p["policy"]=="shared" else 0))
    out.mkdir(parents=True)
    write(out/"bench.csv",summary)
    write(out/"samples.csv",samples)
    write(out/"placement.csv",zones)
    print(sms,"SMs",len(summary),"modes",len(samples),"trials",green,"available green splits")


if __name__=="__main__":
    reduce_panel(*(Path(p) for p in sys.argv[1:]))

"""Offline post-prediction checks and paired comparison to the archived RTX 5090 run."""
import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from forecast import read, write, require, load, sha, PHASES, STATES, MODES

ARMS=("i","a","elapsed")


def verify(op):
    job=op/"5090-test-d/job"
    manifest=load(job/"artifact-manifest.json")
    require(manifest["status"]=="verified","job")
    for p,meta in manifest["files"].items():
        require(sha(job/"artifacts"/p)==meta["sha256"],p)
    raw=job/"artifacts/output"
    for src in ("measure.py","proxy.cu"):
        require(sha(raw/src)==sha(op/"stage-d"/src),src)
    sets=[]
    for stage in ("time","repeat","trace"):
        records=load(raw/(stage+"-verified.json"))
        sets.append({r["key"]:r["request"] for r in records})
    require(sets[0]==sets[1]==sets[2] and len(sets[0])==17,"request mismatch")
    data={}
    hashes=defaultdict(set)
    for phase in PHASES:
        groups=defaultdict(dict)
        rows=read(raw/(phase+".csv"))
        require(len(rows)==11220,phase)
        for n,r in enumerate(rows):
            require(int(r["order"])==n,"timing order")
            rep=int(r["rep"])
            if rep<0:
                continue
            k,s,m=r["key"],r["setup"],r["mode"]
            i,j,a,b=[int(r[t]) for t in ("i0","i1","a0","a1")]
            cross=max(0,min(j,b)-max(i,a))
            end=max(j,b)-(min(i,a) if j and b else max(i,a))
            require(cross==int(r["overlap_ns"]) and end==int(r["elapsed"]),r)
            require(m!="IA" or j<=a,"IA order")
            require(m!="AI" or b<=i,"AI order")
            if j and m!="mathI":
                hashes[k,s=="warm_common"].add(r["i_digest"])
            if m in MODES:
                require(j>i and b>a and len(r["sm_ids"].split())==8,r)
            require(rep not in groups[k,s,m],r)
            groups[k,s,m][rep]=dict(i=j-i,a=b-a,elapsed=end,lag=int(r["lag"]),wait=j-i-int(r["i_cta_ns"]),
                    overlap_ns=cross,sms=len(set(r["sm_ids"].split())),actual_lag=a-i)
        old=read(op/"5090-test-scores"/(phase+".csv"))
        require(len(old)==len(groups)==510,phase)
        for r in old:
            tag=r["key"],r["setup"],r["mode"]
            z=groups[tag]
            require(sorted(z)==list(range(21)),tag)
            w={c:median(t[c] for t in z.values()) for c in z[0]}
            for c in (*ARMS,"lag","overlap_ns"):
                require(w[c]==float(r[c]),(phase,tag,c))
            data[phase,*tag]=w
    require(len(hashes)==34 and all(len(v)==1 and "" not in v for v in hashes.values()),"K digest")
    return data


def assess(op,main,out):
    meta=load(main/"inputs.json")
    require(meta["sha256"]["forecast.csv"]==sha(main/"forecast.csv"),"prediction hash")
    forecasts=read(main/"forecast.csv")
    require(len(forecasts)==918,"incomplete")
    truth=verify(op)
    current={(x["phase"],x["key"],x["setup"],x["mode"],x["model"]):x for x in forecasts}
    require(len(current)==918,"duplicate")
    for phase in PHASES:
        for row in read(op/"5090-test-scores"/(phase+"-scores.csv")):
            p=phase,row["case"],row["setup"],row["mode"]
            base=current[*p,"independent"]
            estimates=(float(row["solo_i_ns"])*float(row["pred_index"]),
                       float(row["solo_a_ns"])*float(row["pred_main"]),float(row["pred_elapsed"]))
            for k,t in zip(ARMS,estimates):
                if row["model"]=="M0":
                    require(math.isclose(float(base["pred_"+k]),t,abs_tol=.01),"M0 check")
            label="archive_"+row["model"]
            current[*p,label]=dict(zip(("pred_i","pred_a","pred_elapsed"),estimates),lag_ns=row["lag_ns"])
    require(len(current)==1836,"reference coverage")
    scored=[]
    for (phase,key,s,m,model),r in current.items():
        f=truth[phase,key,s,m]
        require(float(r["lag_ns"])==f["lag"],"command drift")
        iv=truth[phase,key,s,"I"]
        av=truth[phase,key,s,"A"]
        if model in ("independent","M5","dual"):
            require(float(r["solo_i"])==iv["i"] and float(r["solo_a"])==av["a"],"solo")
        pred={k:float(r["pred_"+k]) for k in ARMS}
        solo={"i":iv["i"],"a":av["a"],"elapsed":max(iv["i"]+max(-f["lag"],0),av["a"]+max(f["lag"],0))}
        row=dict(phase=phase,key=key,setup=s,mode=m,model=model,command_ns=f["lag"],
                 release_error_us=(f["actual_lag"]-f["lag"])/1000,
                 event_overlap_ns=f["overlap_ns"],median_sms=f["sms"],wait_extra_us=(f["wait"]-iv["wait"])/1000)
        for k in ARMS:
            row[k+"_measured"]=f[k]
            row[k+"_predicted"]=pred[k]
            row[k+"_err"]=100*(pred[k]/f[k]-1)
            row[k+"_slowdown"]=f[k]/solo[k]
            row[k+"_predicted_slowdown"]=pred[k]/solo[k]
        scored.append(row)
    out.mkdir()
    write(out/"scored.csv",scored)
    slices=defaultdict(list)
    for r in scored:
        for s in ("all",r["setup"]):
            for m in ("all",r["mode"]):
                slices[r["phase"],s,m,r["model"]].append(r)
    metrics=[]
    for (phase,state,mode,model),part in slices.items():
        for arm in ARMS:
            err=[r[arm+"_err"] for r in part]
            ape=sorted(map(abs,err))
            worst=max(part,key=lambda x:abs(x[arm+"_err"]))
            metrics.append(dict(phase=phase,setup=state,mode=mode,model=model,arm=arm,n=len(part),
                     mape=mean(ape),bias=mean(err),p95=ape[math.ceil(.95*len(part))-1],maximum=ape[-1],
                     over15=sum(v>15 for v in ape),worst=worst["key"],release=worst["mode"],
                     no_event_overlap=sum(r["event_overlap_ns"]==0 for r in part)))
    write(out/"metrics.csv",metrics)
    for r in metrics:
        if r["setup"]==r["mode"]=="all" and r["model"] in ("independent","M5","dual","archive_M2"):
            print(r["phase"],r["model"],r["arm"],*(round(r[k],4) for k in ("mape","p95","maximum")))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("op","main","out"):
        ap.add_argument(k,type=Path)
    a=ap.parse_args()
    assess(a.op,a.main,a.out)

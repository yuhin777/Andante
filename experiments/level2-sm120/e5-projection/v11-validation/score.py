"""Offline scoring. This process, unlike predictors, may read outcomes."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
import argparse
import csv
import math
import random


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, data):
    if not data:
        raise ValueError(path)
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)


def index(rows, *keys):
    values = {tuple(r[k] for k in keys):r for r in rows}
    if len(values) != len(rows):
        raise ValueError(("duplicates", keys))
    return values


def quantile(x, pct=95):
    return sorted(x)[math.ceil(len(x)*pct/100)-1] if x else ""


def summarize(group):
    err = [r["error"] for r in group]
    ae = list(map(abs,err))
    pct = [r["pct"] for r in group if r["pct"] != ""]
    ape = list(map(abs,pct))
    return dict(n=len(group), zero=len(group)-len(pct), bias=mean(err), mae=mean(ae),
                p95=quantile(ae), maximum=max(ae), mpe=mean(pct) if pct else "",
                mape=mean(ape) if pct else "", p95_ape=quantile(ape),
                max_ape=max(ape,default=""), avg_pred=mean(r["pred"] for r in group),
                avg_obs=mean(r["obs"] for r in group))


class Score:
    def __init__(self):
        self.points, self.groups, self.paired = [], defaultdict(list), defaultdict(dict)

    def add(self, r, model, metric, pred, obs, groups, cluster):
        pred,obs = float(pred),float(obs)
        if not math.isfinite(pred+obs):
            raise ValueError(r)
        error = pred-obs
        # Negative increments retain the sign of the prediction error.
        pct = 100*error/abs(obs) if obs else ""
        row = dict(case=r["case"], mode=r["mode"], variant=model, metric=metric,
                   pred=pred,obs=obs,error=error,absolute=abs(error),pct=pct,
                   ape=abs(pct) if obs else "",cluster=cluster)
        self.points.append(row)
        for group in groups:
            self.groups[group,model,metric].append(row)
            if obs and model in ("M0","M3","M4","M5") and metric in ("dr","elapsed_ns"):
                self.paired[group,metric,r["case"],r["mode"],cluster][model]=abs(pct)

    def save(self,out):
        out.mkdir(exist_ok=True,parents=True)
        write(out/"points.csv",self.points)
        write(out/"metrics.csv",[dict(group=g,variant=v,metric=m,**summarize(rows))
                                 for (g,v,m),rows in self.groups.items()])
        pairs = defaultdict(lambda:defaultdict(list))
        for (g,m,case,mode,cluster),d in self.paired.items():
            for base in ("M0","M3","M4"):
                if "M5" in d and base in d:
                    pairs[g,m,base][cluster].append(d["M5"]-d[base])
        # Paired mean absolute percentage error differences, not differences
        # between two independently resampled MAPEs. Fixed geometry clusters.
        comparison=[]
        rng=random.Random(72045)
        for (group,metric,base),samples in sorted(pairs.items()):
            vals=[v for d in samples.values() for v in d]
            sums=[(sum(d),len(d)) for d in samples.values()]
            boot=[]
            if len(sums)>1:
                for _ in range(4000):
                    u,n=zip(*rng.choices(sums,k=len(sums)))
                    boot.append(sum(u)/sum(n))
            comparison.append(dict(group=group,metric=metric,ref=base,n=len(vals),
                clusters=len(samples),diff_pp=mean(vals),ci025=quantile(boot,2.5),
                ci975=quantile(boot,97.5),wins=sum(x < -1e-8 for x in vals),
                losses=sum(x > 1e-8 for x in vals),ties=sum(abs(x)<=1e-8 for x in vals)))
        if comparison:
            write(out/"paired.csv",comparison)


def crossings(lookup, target, pred):
    ladders=defaultdict(dict)
    for r in target:
        m,q=int(r["target_mib"]),int(r["lag_32"])
        if r["family"] in ("capacity","extra_capacity"):
            ladders["MiB",q][m]=r
        if r["family"] in ("capacity","stair") and m in (60,68,96):
            ladders["lag/32",m][q]=r
    out=[]
    for (unit,anchor),points in ladders.items():
        for multiple in (1.10,1.50):
            def bracket(model):
                last=""
                for u,r in sorted(points.items()):
                    obs=r if model=="obs" else lookup.get((r["case"],model))
                    if obs is None:
                        return None,None
                    if float(obs["dr"])>=multiple*int(r["unique_bytes"]):
                        return last,u
                    last=u
                return last,""
            lo,hi=bracket("obs")
            for variant in sorted(pred):
                lower,upper=bracket(variant)
                if lower is None:
                    continue
                out.append(dict(unit=unit,anchor=anchor,threshold=multiple,variant=variant,
                    obs_previous=lo,obs_first=hi,pred_previous=lower,pred_first=upper,
                    error=upper-hi if upper!="" and hi!="" else "",
                    censored=("both" if hi==upper=="" else "obs" if hi=="" else
                              "pred" if upper=="" else "neither")))
    return out


def scan(a,f,out,extra=False):
    root=a/"scan"
    records=read(root/("extra-summary" if extra else "summary")/"scan.csv")
    cases=index(records,"case")
    if len(cases)!=(36 if extra else 132):
        raise ValueError("coverage")
    pred=read(f/("extra" if extra else "freeze")/"prior.csv")
    paths={"tree":f/"extra/tree.csv"} if extra else {
        k+"_diagnosis":f/"diagnostic"/(k+".csv") for k in ("observed","profile")}
    for mode,path in paths.items():
        pred.extend(dict(r,variant=mode) for r in read(path))
    # A second capacity heuristic collapses exactly coincident cohorts.
    src=defaultdict(dict)
    for r in read(root/("extra-design" if extra else "design")/"sources.csv"):
        src[r["case"]][r["base_byte"],r["start_cycles"],r["half_period"]]=int(r["key_bytes"])
    for r in records:
        u=int(r["unique_bytes"])
        pred.append(dict(case=r["case"],variant="M3_clock",lr=r["logical_bytes"],
                         dr=u if u<=64*2**20 else sum(src[r["case"]].values()),seconds=""))
    lookup=index(pred,"case","variant")
    scorer=Score()
    panel=[]
    for r in pred:
        name,v=r["case"],r["variant"]
        t=cases[name,]
        logical,u=int(t["logical_bytes"]),int(t["unique_bytes"])
        if int(r["lr"])!=logical:
            raise ValueError("unmatched scan")
        groups=["all",t["family"]]
        distinguish=abs(float(lookup[name,"M5"]["dr"])/u-1)>=.05
        if distinguish:
            groups.append("separating")
        if t["family"] in ("capacity","extra_capacity"):
            groups.append("lag"+t["lag_32"])
        if t["family"] in ("speed","capacity") and t["lag_32"]=="24":
            groups.append("period"+t["half_period"])
        if t["family"] in ("divergence","extra_divergence"):
            groups.append(t["mode"])
        if t["bg_readers"]=="0":
            groups.append("key")
        cluster=str(t["key_bytes"])
        for k in ("lr","lw","dr","dw"):
            scorer.add(t,v,k,r.get(k,0),t[k],groups,cluster)
        if t["bg_readers"]=="0":
            scorer.add(t,v,"k_pp",100*float(r["dr"])/logical,100*float(t["dr"])/logical,groups,cluster)
        if r["seconds"]!="":
            scorer.add(t,v,"cost_s",r["seconds"],0,groups,cluster)
        if v=="M5":
            row={k:t[k] for k in ("case","family","mode","key_bytes","logical_bytes","unique_bytes",
                "target_mib","lag_32","fan","half_period","bg_readers","lr","dr","lw","dw","hit_pct",
                "rate_pct","missed_gate_pct","gate_overlap_ns","gate_gap_ns","elapsed_ns","ncu_shift_pct")}
            panel.append(dict(**row,unique_ratio=float(t["dr"])/u,
                k_pct=100*float(t["dr"])/logical if t["bg_readers"]=="0" else "",
                k_l2_pct=100*float(t["dr"])/float(t["lr"]) if t["bg_readers"]=="0" else "",
                **{v:lookup[name,v]["dr"] for v in ["M0","M1","M2","M3","M3_clock","M4",
                    "M5","private","no_merge","aligned",*paths]}))
    scorer.save(out)
    write(out/"panel.csv",panel)
    write(out/"crossings.csv",crossings(lookup,records,set(v for _,v in lookup)))
    if not extra:
        contrast=[]
        for m in (56,64,68,72,96):
            x,y=f"B{m:03}pollute",f"B{m:03}after"
            for v in ("M0","M3","M4","M5","private","observed_diagnosis","profile_diagnosis"):
                diff=float(cases[x,]["dr"])-float(cases[y,]["dr"])
                hat=float(lookup[x,v]["dr"])-float(lookup[y,v]["dr"])
                contrast.append(dict(mib=m,variant=v,pred=hat,obs=diff,error=hat-diff))
        write(out/"pollution.csv",contrast)


def category(mode):
    if mode in ("I","A","control_I"):
        return mode
    if mode in ("IA","AI"):
        return "serial"
    return "control" if mode.startswith("control_") else "concurrent"


def real(a,f,out,root,panel="real"):
    rows=read(root/"bench.csv")
    actual=index(rows,"case","mode")
    folder="conditional" if panel=="real" else panel
    preds=read(f/folder/"predict.csv")
    pred=index(preds,"case","mode","variant")
    n={"real":507,"wide":225,"split":225,"paced":150}[panel]
    if len(actual)!=n or len(pred)!=20*n+5*15:
        raise ValueError(("incomplete panel",len(actual),len(pred)))
    scorer=Score()
    diag,compare=[],[]
    for h in preds:
        case,mode,v=h["case"],h["mode"],h["variant"]
        r=actual[case,mode]
        if int(h["lag_ns"])!=int(r["lag_ns"]):
            raise ValueError("lag")
        cat=category(mode)
        groups=["all",cat]
        if cat=="concurrent":
            groups+=["setup_"+r["setup"],"profile_"+r["profile"],"release_"+mode,
                     "length_"+r["length"]]
            if r["setup"]=="cold8":
                groups+=["default"]
            if mode=="joint" and r["setup"]=="cold8":
                groups+=["anchor"]
        if cat=="serial":
            groups+=[mode]
        cluster=r["profile"]+"-"+r["length"]
        for key in ("lr","lw","dr","dw","elapsed_ns"):
            scorer.add(r,v,key,h[key],r[key],groups,cluster)
        for key in ("i_ns","a_ns"):
            if float(r[key]):
                scorer.add(r,v,key,h[key],r[key],groups,cluster)
        if cat=="I":
            scale=100/int(r["k_bytes"])
            scorer.add(r,v,"k_pp",float(h["dr"])*scale,float(r["dr"])*scale,groups,cluster)
        scorer.add(r,v,"cost_s",sum(float(h[k]) for k in ("prep_s","warm_s","run_s")),0,
                   groups,cluster)
        if cat not in ("concurrent","control"):
            continue
        scorer.add(r,v,"overlap_ns",h["overlap_ns"],r["overlap_ns"],groups,cluster)
        ikey="control_I" if cat=="control" else "I"
        i,a0=actual[case,ikey],actual[case,"A"]
        it,at=float(i["i_ns"]),float(a0["a_ns"])
        io,ao=float(r["i_ns"])/it,float(r["a_ns"])/at
        ip,ap=float(h["i_ns"])/it,float(h["a_ns"])/at
        for key,x,y in [("i_slow",ip,io),("a_slow",ap,ao),
                        ("i_ratio",float(h["i_ns"])/float(pred[case,ikey,v]["i_ns"]),io),
                        ("a_ratio",float(h["a_ns"])/float(pred[case,"A",v]["a_ns"]),ao)]:
            scorer.add(r,v,key,x,y,groups,cluster)
        if cat=="control":
            continue
        if v=="M5":
            for alt,busy in (("warp_limit",128/(84*48)),("exclusive_limit",int(r["n_i"])/84)):
                lag=int(r["lag_ns"])
                si,sa=max(0,-lag),max(0,lag)
                start=max(si,sa)
                shared=max(0,min(si+it-start,(sa+at-start)/(1-busy)))
                t=at+shared*busy
                scorer.add(r,alt,"a_slow",t/at,ao,groups,cluster)
                scorer.add(r,alt,"elapsed_ns",max(si+it,sa+t),r["elapsed_ns"],groups,cluster)
        if cat=="concurrent":
            for serial in ("IA","AI","sum"):
                for metric in ("lr","dr","lw","dw"):
                    so=float(i[metric])+float(a0[metric]) if serial=="sum" else float(actual[case,serial][metric])
                    sp=(float(pred[case,ikey,v][metric])+float(pred[case,"A",v][metric])
                        if serial=="sum" else float(pred[case,serial,v][metric]))
                    do,dp=float(r[metric])-so,float(h[metric])-sp
                    name=serial+"_"+metric
                    scorer.add(r,v,name,dp,do,groups,cluster)
                    scorer.add(r,v,name+"_pp",100*dp/sp,100*do/so,groups,cluster)
        if v!="M5":
            continue
        lag=int(r["lag_ns"])
        ctl=actual.get((case,"control_"+mode))
        wall=float(r["elapsed_ns"])
        diag.append(dict(case=case,mode=mode,profile=r["profile"],length=r["length"],setup=r["setup"],
            lag=lag,actual_lag=r["actual_lag_ns"],active_lag=r["active_lag_ns"],
            wrong_sign=int(lag and lag*float(r["active_lag_ns"])<=0),
            i_solo=it,a_solo=at,ip=ip,io=io,ap=ap,ao=ao,
            ctrl_i=float(ctl["i_ns"])/float(actual[case,"control_I"]["i_ns"]) if ctl else "",
            ctrl_a=float(ctl["a_ns"])/at if ctl else "",
            wall=wall,hat=h["elapsed_ns"],overlap=r["overlap_ns"],active=r["active_overlap_ns"],
            i_sms=r["i_sm_count"],launch=r["i_launch_span_ns"],wait=r["i_wait_proxy_ns"],
            late=r["late_fraction"],ncu_shift=r["ncu_elapsed_shift_pct"],
            ncu_overlap_shift=r["ncu_overlap_shift_ns"],
            l2_load=(float(r["lr"])+float(r["lw"]))/wall/4073.638291335505,
            dram_load=(float(r["dr"])+float(r["dw"]))/wall/911.4752071876343,
            serial_dr=actual[case,"IA"]["dr"],joint_dr=r["dr"],
            dr_diff=float(r["dr"])-float(actual[case,"IA"]["dr"]),
            pred_diff=float(h["dr"])-float(pred[case,"IA",v]["dr"]),
            k_change=float(h["k_dr"])-float(pred[case,"IA",v]["k_dr"]),
            kv_change=float(h["kv_dr"])-float(pred[case,"IA",v]["kv_dr"]),
            rep_spread=abs(float(r["rep1_dr"])-float(r["rep2_dr"]))))
        for serial in ("IA","AI"):
            s=actual[case,serial]
            dist=[float(r[f"rep{z}_dr"])-float(s[f"rep{z}_dr"]) for z in (1,2)]
            compare.append(dict(case=case,mode=mode,reference=serial,delta1=dist[0],delta2=dist[1],
                mean_bytes=mean(dist),pp=100*mean(dist)/float(s["dr"]),
                band_separated=int(min(float(r[f"rep{z}_dr"]) for z in (1,2))>
                                   max(float(s[f"rep{z}_dr"]) for z in (1,2)))))
    scorer.save(out)
    write(out/"joint.csv",diag)
    write(out/"increments.csv",compare)
    # Causal direction for an isolated reread, not attribution of joint traffic.
    probes=index(read(root/"evictions.csv"),"case","mode")
    ev=[]
    for (case,m),r in probes.items():
        if not m.endswith("_idle"):
            continue
        arm=m.split("_")[1]
        b=probes[case,"evict_"+arm+"_other"]
        diff=float(b["dr"])-float(r["dr"])
        ev.append(dict(case=case,arm=arm,fan=r["fan"],profile=r["profile"],length=r["length"],
                       idle=r["dr"],other=b["dr"],delta=diff,pp=100*diff/float(actual[case,arm]["dr"]),
                       idle_elapsed=r["elapsed_ns"],other_elapsed=b["elapsed_ns"],
                       idle_wait=r["i_control_ns"],other_wait=b["i_control_ns"],
                       low=min(float(b[f"rep{z}_dr"]) for z in (1,2))-max(float(r[f"rep{z}_dr"]) for z in (1,2)),
                       high=max(float(b[f"rep{z}_dr"]) for z in (1,2))-min(float(r[f"rep{z}_dr"]) for z in (1,2))))
    if len(ev)!=(20 if panel=="paced" else 30) or len(diag)!=(169 if panel=="real" else n//3):
        raise ValueError((len(ev),len(diag)))
    write(out/"reread.csv",ev)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurements",required=True,type=Path)
    p.add_argument("--forecasts",required=True,type=Path)
    p.add_argument("--real",type=Path)
    p.add_argument("--panels",nargs="+",choices=["scan","extra","real","wide","split","paced"],default=["scan","extra","real","wide","split","paced"])
    args=p.parse_args()
    a,f=args.measurements,args.forecasts
    for panel in args.panels:
        out=f/"analysis"/panel
        if panel in ("real","wide","split","paced"):
            sub="test" if panel=="real" else panel
            real(a,f,out,args.real or a/"real"/sub,panel)
        else:
            scan(a,f,out,panel=="extra")

"""Matched diagnostics of event windows, occupancy, counters and increments."""
from pathlib import Path
import argparse
from statistics import median, mean
from collections import defaultdict
import math
from score import read, write, index, Score, category, quantile

PANELS={"real":("test","conditional"),"wide":("wide","wide"),
        "split":("split","split"),"paced":("paced","paced")}


def diagnose(a,f,key):
    dirname,job=PANELS[key]
    root=a/"real"/dirname
    data=f/job
    out=f/"analysis"/key/"diagnostic"
    bench=index(read(root/"bench.csv"),"case","mode")
    base=read(data/"predict.csv")
    hats=index([r for r in base if r["variant"]=="M5"],"case","mode")
    admission=index(read(data/"admission.csv"),"case","mode")
    residency=index(read(root/"residency.csv"),"case","mode")
    direction=index(read(data/"direction.csv"),"case","arm","other")
    samples=defaultdict(list)
    for r in read(root/"samples.csv"):
        samples[r["case"],r["mode"]].append(float(r["elapsed_ns"]))
    rows=[]
    scorer=Score()
    for (case,mode),r in bench.items():
        if category(mode)!="concurrent":
            continue
        i,a0=bench[case,"I"],bench[case,"A"]
        lag=float(r["lag_ns"])
        ti,ta=float(i["i_ns"]),float(a0["a_ns"])
        h=hats[case,mode]
        b=admission[case,mode]
        s=residency[case,mode]
        zero=dict(i_ns=ti,a_ns=ta,elapsed_ns=max(ti-lag,ta) if lag<0 else max(ti,ta+lag),
                  overlap_ns=max(0,min(ti-max(lag,0),ta+min(lag,0))),dr=hats[case,"IA"]["dr"])
        delay=max(0,-lag)
        rel="earlier_A" if lag<0 else "earlier_I" if lag>0 else "common"
        groups=["all",rel,mode,"fan"+r["fan"],"profile_"+r["profile"]]
        cluster=r["profile"]+"-"+r["length"]
        actual=float(r["dr"])-float(bench[case,"IA"]["dr"])
        for name,p in [("M5",h),("boundary",b),("null",zero)]:
            for metric in ("i_ns","a_ns","elapsed_ns"):
                scorer.add(r,name,metric,p[metric],r[metric],groups,cluster)
            scorer.add(r,name,"active_overlap",p["overlap_ns"],r["active_overlap_ns"],groups,cluster)
            # An event window includes a wait for admission. The CTA interval does not.
            window=max(0,min(float(p["i_ns"])-max(lag,0),float(p["a_ns"])+min(lag,0)))
            scorer.add(r,name,"window_overlap",window,r["overlap_ns"],groups,cluster)
            scorer.add(r,name,"increment",float(p["dr"])-float(hats[case,"IA"]["dr"]),
                       actual,groups,cluster)
            scorer.add(r,name,"i_slow",float(p["i_ns"])/ti,float(r["i_ns"])/ti,groups,cluster)
            scorer.add(r,name,"a_slow",float(p["a_ns"])/ta,float(r["a_ns"])/ta,groups,cluster)
        if len(samples[case,mode])!=11:
            raise ValueError("missing individual measurements")
        span=float(s["cta_span_ns"])
        first=bench[case,"IA"]
        ctrl=bench.get((case,"control_"+mode))
        tar=(int(r["length"])/int(r["ratio"])/16*16*int(r["p"])/2.73)
        cycle=tar+float(s["commanded_delay_ns"])
        wall=float(r["elapsed_ns"])
        def rate(x):
            return cycle/float(x["i_gate_span_ns"])
        rows.append(dict(case=case,mode=mode,release=rel,profile=r["profile"],fan=r["fan"],
            requested=lag,actual=float(r["active_lag_ns"]),programmed_wave=s["commanded_delay_ns"],
            observed_wave=s["wave_delay_ns"],elapsed=wall,median=median(samples[case,mode]),
            mad_pct=100*median(abs(v-wall) for v in samples[case,mode])/wall,
            event_overlap=r["overlap_ns"],activity=r["active_overlap_ns"],peak=s["peak_sms"],
            actual_i_slow=float(r["i_ns"])/ti,actual_a_slow=float(r["a_ns"])/ta,
            cta_i_slow=float(r["i_cta_ns"])/float(i["i_cta_ns"]),
            event_wait=float(r["i_wait_proxy_ns"]),solo_wait=float(i["i_wait_proxy_ns"]),
            ctrl_wait=float(ctrl["i_wait_proxy_ns"]) if ctrl else "",
            ctrl_i=float(ctrl["i_ns"])/float(bench[case,"control_I"]["i_ns"]) if ctrl else "",
            ctrl_a=float(ctrl["a_ns"])/ta if ctrl else "",mean_ctas=s["mean_live_ctas"],
            issued_to_plan_solo=rate(i),issued_to_plan=rate(r),late=r["late_fraction"],
            predicted_wait=b["wait_ns"],extra_bytes=actual,increment_hat=float(h["dr"])-float(hats[case,"IA"]["dr"]),
            delta_low=min(float(r[f"rep{z}_dr"]) for z in (1,2))-max(float(first[f"rep{z}_dr"]) for z in (1,2)),
            delta_high=max(float(r[f"rep{z}_dr"]) for z in (1,2))-min(float(first[f"rep{z}_dr"]) for z in (1,2)),
            ncu_shift=r["ncu_elapsed_shift_pct"],ncu_overlap_shift=r["ncu_overlap_shift_ns"],
            ncu_span_pct=100*abs(float(r["rep1_dr"])-float(r["rep2_dr"]))/float(r["dr"])))
    d=[]
    for r in read(out.parent/"reread.csv"):
        case,arm=r["case"],r["arm"]
        idle=direction[case,arm,"0"]
        other=direction[case,arm,"1"]
        name="I" if arm=="I" else "A"
        original=bench[case,name]
        pred=float(other["dr"])-float(idle["dr"])
        obs=float(r["delta"])
        groups=[name+"_reread",name+"_reread_fan"+r["fan"]]
        for label,x in [("M5",pred),("null",0.)]:
            scorer.add(original,label,"extra_reread",x,obs,groups,case)
        d.append(dict(**r,hat_idle=idle["dr"],hat_other=other["dr"],hat_delta=pred,
                      raw_error=pred-obs,cold_dr=original["dr"],cost_pct=100*(
                          float(r["other_elapsed"])/float(r["idle_elapsed"])-1)))
    scorer.save(out)
    write(out/"releases.csv",rows)
    write(out/"rereads.csv",d)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("a",type=Path)
    p.add_argument("f",type=Path)
    p.add_argument("panel",choices=list(PANELS))
    args=p.parse_args()
    diagnose(args.a,args.f,args.panel)

"""Post-test totals only. Keep raw counters and both serial orders."""
import argparse
import json
from pathlib import Path
import sys
from statistics import mean

from score import check, groups, read, write, percentile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"e4-operator/v11-validation/real"))
from reduce import counts, integrity


def test(raw, baseline, model, dest, policy):
    integrity(raw)
    t = raw/"time"
    cases = [r for r in read(baseline/"bench.csv") if r["policy"]==policy and
             r["mode"] in ("I","A","IA","AI","joint","control_joint")]
    bench = {(r["case"],r["mode"]):r for r in cases}
    pred = {(r["case"],r["mode"]):r for r in read(model) if r["variant"]=="M5"}
    check(len(bench)==252,"design")
    counters = list(counts(raw/"counters.csv.gz"))
    events = [r for r in read(t/"events.csv") if int(r["rep"])>=0]
    check(len(events)==len(counters)==504,"range count")
    passes = []
    parts = [t, *sorted(raw.glob("pass-*"))]
    fields = ["case", "mode", "rep", "lag_ns", "order", "i_digest"]
    for ix, part in enumerate(parts):
        trial = [r for r in read(part/"events.csv") if int(r["rep"])>=0]
        check(len(trial)==len(events), "incomplete pass")
        for j,(ref,alt) in enumerate(zip(events,trial)):
            check(all(ref[key]==alt[key] for key in fields),"pass order or K mismatch")
            case=alt["case"]
            b=bench[case,alt["mode"]]
            i0,i1,a0,a1=[int(alt[k]) for k in ("i0","i1","a0","a1")]
            if i1:
                first,last=map(set,json.loads((part/(case+"-zones.json")).read_text())["zones"])
                check(len(first)==int(b["i_capacity"]) and len(last)==int(b["n_a"]) and
                      len(first & last)==int(b["intersection"]),"partition")
                tags=list(map(int,alt["sm_ids"].split()))
                check(len(tags)==int(b["n_i"]) and set(tags)<=first, "residency")
            elapsed=max(a1,i1)-(min(i0,a0) if i1 and a1 else max(i0,a0))
            live=max(0,min(i1,a1)-max(i0,a0))
            check((live>0)==(alt["mode"] in ("joint","control_joint")), "window overlap")
            x=dict(replay=ix,id=j,case=case,mode=alt["mode"],rep=alt["rep"],
                   profile=b["profile"],n_i=b["n_i"],fan=b["fan"])
            for arm,span in zip(("i","a","elapsed","overlap"),(i1-i0,a1-a0,elapsed,live)):
                original=float(b[arm+"_ns"])
                x[arm+"_ns"]=span
                x[arm+"_shift_pct"]=100*(span/original-1) if original else 0
            passes.append(x)
    write(dest/"passes.csv",passes)
    records = []
    for idx, (r,z) in enumerate(zip(events,counters)):
        pair = r["case"],r["mode"]
        b = bench[pair]
        i0, i1, a0, a1 = [int(r[k]) for k in ("i0","i1","a0","a1")]
        active = max(i1,a1)-(min(i0,a0) if i1 and a1 else max(i0,a0))
        d = dict(id=idx, rep=r["rep"], case=pair[0],mode=pair[1],profile=b["profile"],n_i=b["n_i"],
                 fan=b["fan"],k_bytes=b["k_bytes"],**z)
        for arm, span in zip(("i","a","elapsed","overlap"),
                             (i1-i0,a1-a0,active,max(0,min(i1,a1)-max(i0,a0)))):
            original = float(b[arm+"_ns"])
            d[arm+"_ns"] = span
            d[arm+"_ref_ns"] = original
            d[arm+"_shift_pct"] = 100*(span/original-1) if original else 0
        check(z["lr"]>0 and z["dr"]>0 and z["lr"]>=32*z["l2_read_hit_sectors"],"sector totals")
        if pair[1] in ("I","IA","AI","joint"):
            check(z["lr"]>=.99*int(b["k_bytes"]),"missing K bytes")
        records.append(d)
    write(dest/"ranges.csv",records)
    stats = {}
    for k,v in groups(records,"case","mode").items():
        check(sorted(r["rep"] for r in v)==["0","1"],k)
        s = {m:mean(r[m] for r in v) for m in ("lr","lw","dr","dw","l2_read_hit_sectors","i_ns","a_ns")}
        for m in ("lr","lw","dr","dw"):
            s[m+"_rep_span"] = abs(v[0][m]-v[1][m])
        stats[k]=s
    paired=[]
    for r in cases:
        if r["mode"]!="joint":
            continue
        case = r["case"]
        i, a, ia, ai, j, ctrl = (stats[case,label] for label in ("I","A","IA","AI","joint","control_joint"))
        d = {k:r[k] for k in ("case","profile","length","n_i","fan","k_bytes")}
        for m in ("lr","lw","dr","dw"):
            d[m+"_joint"]=j[m]
            d[m+"_vs_ia"]=j[m]-ia[m]
            d[m+"_vs_ai"]=j[m]-ai[m]
            d[m+"_vs_sum"]=j[m]-i[m]-a[m]
            d[m+"_vs_control"]=j[m]-ctrl[m]
            d[m+"_rep_span"]=j[m+"_rep_span"]
            d[m+"_pred"]=float(pred[case,"joint"][m])
            d[m+"_pred_vs_ia"]=d[m+"_pred"]-float(pred[case,"IA"][m])
            d[m+"_err_pct"]=100*(d[m+"_pred"]/j[m]-1) if j[m] else None
        d.update(key_dr_solo_pct=100*i["dr"]/int(r["k_bytes"]),
                 profiled_i_pct=100*(j["i_ns"]/i["i_ns"]-1),
                 profiled_a_pct=100*(j["a_ns"]/a["a_ns"]-1),
                 hit_pct=3200*j["l2_read_hit_sectors"]/j["lr"],
                 hit_delta_pp=3200*(j["l2_read_hit_sectors"]/j["lr"]-ia["l2_read_hit_sectors"]/ia["lr"]))
        paired.append(d)
    check(len(paired)==42, "paired coverage")
    write(dest/"traffic.csv",paired)
    summary=[]
    for (n,fan),group in [(("all","all"),paired),*groups(paired,"n_i","fan").items()]:
        for m in ("lr","lw","dr","dw"):
            inc=[r[m+"_pred_vs_ia"]-r[m+"_vs_ia"] for r in group]
            err=[r[m+"_err_pct"] for r in group if r[m+"_err_pct"] is not None]
            mag=[abs(x) for x in err]
            ratio=[100*r[m+"_vs_ia"]/(r[m+"_joint"]-r[m+"_vs_ia"])
                   for r in group if r[m+"_joint"]!=r[m+"_vs_ia"]]
            d=dict(n_i=n,fan=fan,metric=m,n=len(group),mape_n=len(mag),
                   mape=mean(mag),mpe=mean(err),p95=percentile(mag),maximum=max(mag),
                   mae_bytes=mean(abs(r[m+"_pred"]-r[m+"_joint"]) for r in group),
                   mean_ia_pct=mean(ratio),max_ia_pct=max(ratio),above5=sum(x>5 for x in ratio),
                   delta_mae_bytes=mean(map(abs,inc)),delta_mbe_bytes=mean(inc),
                   p95_delta_abs=percentile(list(map(abs,inc))),max_delta_abs=max(map(abs,inc)))
            for measure in ("joint","vs_ia","vs_ai","vs_sum","vs_control","rep_span","pred_vs_ia"):
                d[measure]=mean(r[m+"_"+measure] for r in group)
            summary.append(d)
    write(dest/"traffic-summary.csv",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","baseline","pred","dest"):
        p.add_argument(name,type=Path)
    p.add_argument("--policy",default="green",choices=("green","shared"))
    a=p.parse_args()
    test(a.raw,a.baseline,a.pred,a.dest,a.policy)

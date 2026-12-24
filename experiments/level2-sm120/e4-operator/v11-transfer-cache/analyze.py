"""Check the acquisition and compare dependent latency across cache scales."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median,mean


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def write(path,rows):
    with path.open("x") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def launches(root):
    meta=json.loads((root/"manifest.json").read_text())
    for name,h in meta["sha256"].items():
        check(hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name)
    scales=(48,80) if meta["quick"] else (32,48,56,60,63,64,65,68,72,80,96,128)
    combos={(s,"linear",c,q) for s in scales for c in ("private","shared") for q in (0,1,24,40)}
    combos.update((s,o,"immediate",0) for s in scales for o in ("linear","permuted"))
    seen=set()
    with gzip.open(root/"samples.csv.gz","rt") as f:
        for seq,(idx,raw) in enumerate(groupby(csv.DictReader(f),key=lambda x:int(x["index"]))):
            rows=[{k:x if k in ("order","control") else int(x) for k,x in r.items()} for r in raw]
            check(len(rows)==64 and idx==seq,"launch count")
            r=rows[0]
            rep=idx//len(combos)
            key=(r["scale"],r["order"],r["control"],r["lag_32"])
            check(r["rep"]==rep and key in combos and (key,rep) not in seen,"design")
            seen.add((key,rep))
            groups=r["groups_per_chain"]
            cap=r["l2_bytes"]
            halves=2*groups
            footprint=groups*32*1088
            gate=r["gate_ns"]
            check(gate==(0 if r["control"]=="immediate" else 10240) and
                  abs(footprint-cap*r["scale"]/64)<=1088*16,"geometry")
            delay=halves*gate*r["lag_32"]//32
            for j,v in enumerate(rows):
                check(all(r[k]==v[k] for k in ("index","rep","scale","l2_bytes","groups_per_chain",
                      "order","control","lag_32","gate_ns")),"metadata")
                check((v["cohort"],v["chain"])==divmod(j,32),"chain identity")
                node=(j%32)*34+(3*cap//32 if j>=32 and r["control"]=="private" else 0)
                check(v["node"]==node and (delay if j>=32 else 0)<=v["first_ns"]<v["last_ns"]<=v["end_ns"]
                      and 0<v["busy_cycles"]<=v["span_cycles"] and 0<=v["late"]<=halves,v)
            check(len({v["sm"] for v in rows})==(64 if gate else 32),"SM collision")
            if not gate:
                check(all(a["sm"]==b["sm"] for a,b in zip(rows[:32],rows[32:])),"SM migration")
            result=dict(index=idx,rep=rep,scale=key[0],capacity_bytes=cap,footprint_bytes=footprint,
                        order=key[1],control=key[2],lag_32=key[3],gate_ns=gate,planned_lag_ns=delay)
            for name,cohort in (("a",rows[:32]),("b",rows[32:])):
                start=min(v["first_ns"] for v in cohort)
                last=max(v["last_ns"] for v in cohort)
                done=max(v["end_ns"] for v in cohort)
                result[name+"_start_ns"]=start
                result[name+"_span_ns"]=done-start
                result[name+"_gate_ns"]=(last-start)/(halves-1)
                result[name+"_cycles_per_hop"]=median(v["busy_cycles"]/(17*halves) for v in cohort)
                result[name+"_clock_ghz"]=median(v["span_cycles"]/(v["end_ns"]-v["first_ns"])
                                                   for v in cohort)
            a,b=result["a_start_ns"],result["b_start_ns"]
            end=a+result["a_span_ns"]
            stop=b+result["b_span_ns"]
            result.update(observed_lag_ns=b-a,overlap_ns=max(0,min(end,stop)-max(a,b)),
                          end_gap_ns=max(0,b-end),elapsed_ns=max(end,stop)-min(a,b),
                          late_pct=100*sum(v["late"] for v in rows)/(halves*64),
                          mean_slip_ns=mean(v["slip_ns"] for v in rows)/halves)
            if not gate:
                check(b>=end,"barrier")
            yield result
    check(len(seen)==len(combos)*meta["repeats"],"missing launch")


def analyze(root,out,history=None):
    raw=list(launches(root))
    categories=defaultdict(dict)
    for r in raw:
        key=(r["scale"],r["order"],r["control"],r["lag_32"])
        categories[key][r["rep"]]=r
    results=[]
    curves=defaultdict(list)
    for (s,order,mode,q),reps in sorted(categories.items()):
        if mode=="private":
            continue
        rows=list(reps.values())
        controls=reps if mode=="immediate" else categories[s,order,"private",q]
        ref="a_cycles_per_hop" if mode=="immediate" else "b_cycles_per_hop"
        ratios=[r["b_cycles_per_hop"]/controls[r["rep"]][ref] for r in rows]
        effect=median(ratios)
        d=dict(scale=s,nominal_capacity_fraction=s/64,footprint_bytes=rows[0]["footprint_bytes"],
               order=order,mode=mode,lag_32=q,n=len(rows),reread_ratio=effect,
               ratio_mad=median(abs(x-effect) for x in ratios),minimum=min(ratios),maximum=max(ratios),
               ref_cycles_per_hop=median(v[ref] for v in controls.values()),
               overlap_count=sum(r["overlap_ns"]>0 for r in rows))
        for k in ("a_cycles_per_hop","b_cycles_per_hop","a_gate_ns","b_gate_ns","a_clock_ghz",
                  "b_clock_ghz","planned_lag_ns","observed_lag_ns","overlap_ns","end_gap_ns","late_pct"):
            d[k]=median(r[k] for r in rows)
        results.append(d)
        curves[order,mode,q].append(d)
    full=len(categories)==120
    crossings=[]
    for (order,mode,q),rows in curves.items():
        for r in rows:
            r["normalized_ratio"]=r["reread_ratio"]/rows[0]["reread_ratio"]
        first=next((r["scale"] for r in rows if r["normalized_ratio"]>=1.10),"none")
        crossings.append(dict(order=order,mode=mode,lag_32=q,first_scale_ge_110pct=first if full else "quick"))
    out.mkdir(parents=True,exist_ok=False)
    write(out/"cases.csv",raw)
    write(out/"summary.csv",results)
    write(out/"crossings.csv",crossings)
    if history:
        check(full and raw[0]["capacity_bytes"]==64*(1<<20),"reference comparison is 5080-specific")
        references={}
        for panel in ("summary","extra-summary"):
            with (history/panel/"scan.csv").open() as f:
                for r in csv.DictReader(f):
                    if r["family"] in ("capacity","extra_capacity"):
                        references[int(r["target_mib"]),int(r["lag_32"])]=r
        paired=[]
        for point in results:
            r=references.get((point["scale"],point["lag_32"]))
            if point["mode"]=="shared" and r:
                paired.append(dict(scale=point["scale"],lag_32=point["lag_32"],prior_case=r["case"],
                                   prior_measured_read_over_unique=float(r["dr"])/float(r["unique_bytes"]),
                                   prior_measured_read_bytes=r["dr"],prior_unique_bytes=r["unique_bytes"],
                                   timing_ratio=point["reread_ratio"],normalized_timing_ratio=point["normalized_ratio"]))
        check(len(paired)==44,"historical coverage")
        write(out/"history.csv",paired)
    print(len(raw),"launches",len(results),"paired conditions",len(raw)*64,"checked chains")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("input",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--history",type=Path)
    args=parser.parse_args()
    analyze(args.input,args.out,args.history)

"""Reconcile every range and replay. Derive strictly diagnostic timing files."""
from collections import defaultdict
import csv
import gzip
import hashlib
from itertools import groupby
from pathlib import Path
from statistics import mean, median
import sys

from design import GROUP, panel, write


def check(ok, why):
    if not ok:
        raise ValueError(why)


def counters(path):
    """One NCU row per range, even when the application replays twice."""
    with gzip.open(path, "rt") as f:
        lines = csv.reader(s for s in f if s.startswith('"'))
        header, units = next(lines), next(lines)
        for idx, row in enumerate(lines):
            check(int(row[header.index("ID")]) == idx and row[header.index("Kernel Name")] == "range", idx)
            item = {}
            for op, k in (("read", "r"), ("write", "w")):
                l = header.index(f"lts__t_sectors_op_{op}.sum")
                d = header.index(f"dram__bytes_op_{op}.sum")
                check(units[l] == "sector" and units[d] == "byte", "units")
                item["l"+k] = int(row[l].replace(",", ""))*32
                item["d"+k] = int(row[d].replace(",", ""))
            h = header.index("lts__t_sectors_op_read_lookup_hit.sum")
            check(units[h]=="sector","hit units")
            item["hit_sectors"] = int(row[h].replace(",",""))
            check(min(item.values())>=0 and item["lr"] and item["dr"], item)
            yield item


def timing(warps, sources, reference):
    check(len(warps)==len(sources)*8, "warp count")
    # Median cycles per ns within a warp. Each local cycle clock has its
    # own origin. Only the device global timer links starts across CTAs.
    ghz=median((r["last_cycle"]-r["first_cycle"])/(r["last_ns"]-r["first_ns"]) for r in warps)
    ctas=[]
    for b,src in enumerate(sources):
        w=warps[8*b:8*b+8]
        n=src["key_bytes"]//GROUP*2
        target=src["half_period"]
        start=src["start_cycles"]
        max_mid_drift=0
        for j,r in enumerate(w):
            check((r["cta"],r["warp"],r["sm"])==(b,j,w[0]["sm"]),r)
            key=(src["key_bytes"],src["base_byte"],j)
            check(reference.setdefault(key,r["digest"])==r["digest"],r)
            visits=(n-1-j)//8+1
            expected=[start+(j+8*i)*target for i in (0,visits//2,visits-1)]
            stamps=[r[s+"_cycle"] for s in ("first","mid","last")]
            slips=[v-t for v,t in zip(stamps,expected)]
            check(0<=min(slips)<=max(slips)<=r["slip_max"]<=r["slip_sum"],r)
            check(stamps[0]<stamps[1]<stamps[2]<r["end_cycle"] and
                  0<=r["first_ns"]<r["mid_ns"]<r["last_ns"]<=r["end_ns"] and
                  0<=r["late"]<=visits,r)
            ideal_middle=stamps[0]+(stamps[2]-stamps[0])*(visits//2)/(visits-1)
            max_mid_drift=max(max_mid_drift,abs(stamps[1]-ideal_middle))
        first=min(r["first_ns"] for r in w)
        last=max(r["last_ns"] for r in w)
        period=(max(r["last_cycle"] for r in w)-min(r["first_cycle"] for r in w))/(n-1)
        ctas.append(dict(source=b,sm=w[0]["sm"],start_cycles=first*ghz,half_period=period,
                         first_ns=first,last_ns=last,end_ns=max(r["end_ns"] for r in w),
                         rate_pct=100*target/period,start_error_cycles=first*ghz-start,
                         max_mid_drift_cycles=max_mid_drift,
                         max_mid_drift_pct=100*max_mid_drift/((n-1)*period),
                         missed_gate_pct=100*sum(r["late"] for r in w)/n))
    check(len(set(r["sm"] for r in ctas))==len(sources),"placement")
    check(min(r["first_ns"] for r in ctas)==0,"time origin")
    foreground=[r for r,s in zip(ctas,sources) if s["kind"]=="key"]
    cohorts=defaultdict(list)
    for s,r in zip(sources,ctas):
        if s["kind"]=="key":
            cohorts[s["cohort"]].append(r)
    first,last=cohorts[min(cohorts)],cohorts[max(cohorts)]
    a=min(r["first_ns"] for r in first)
    b=min(r["first_ns"] for r in last)
    end=max(r["last_ns"] for r in first)
    finish=max(r["end_ns"] for r in first)
    final=max(r["last_ns"] for r in last)
    distinct=len(cohorts)>1
    issued=sum(s["key_bytes"]//GROUP*2 for s in sources)
    metrics=dict(clock_ghz=ghz,elapsed_ns=max(r["end_ns"] for r in ctas),
                 key_elapsed_ns=max(r["end_ns"] for r in foreground)-min(r["first_ns"] for r in foreground),
                 rate_pct=mean(r["rate_pct"] for r in foreground),
                 max_rate_error_pct=max(abs(r["rate_pct"]-100) for r in foreground),
                 actual_lag_ns=b-a if distinct else 0,
                 start_spread_ns=max(r["first_ns"] for r in foreground)-min(r["first_ns"] for r in foreground),
                 max_start_error_cycles=max(abs(r["start_error_cycles"]) for r in ctas),
                 gate_overlap_ns=max(0,min(end,final)-max(a,b)) if distinct else 0,
                 gate_gap_ns=max(0,b-end) if distinct else 0,
                 disjoint=int(distinct and b>=finish),
                 max_mid_drift_pct=max(r["max_mid_drift_pct"] for r in ctas),
                 mean_slip_cycles=sum(r["slip_sum"] for r in warps)/issued,
                 max_slip_cycles=max(r["slip_max"] for r in warps),
                 missed_gate_pct=100*sum(r["late"] for r in warps)/issued)
    return metrics,ctas


def launches(raw, series, size):
    replay=-1
    index=0
    with gzip.open(raw/(series+".csv.gz"),"rt") as f:
        lines=csv.reader(f)
        header=next(lines)
        for i,block in groupby(lines,key=lambda row:row[0]):
            if i=="range":
                check(list(block)==[header] and index==size,"incomplete replay")
                index=0
                continue
            if index==0:
                replay+=1
            check(int(i)==index and index<size,"range order")
            rows=[{k:v if k=="case" else int(v) for k,v in zip(header,row)} for row in block]
            yield replay,index,rows
            index+=1
        check(index==size,"incomplete final replay")


def process(raw, out):
    for manifest in ("inputs.sha256","outputs.sha256"):
        for row in (raw/manifest).read_text().splitlines():
            h,name=row.split()
            check(hashlib.sha256((raw/name).read_bytes()).hexdigest()==h,name)
    which=(raw/"panel.txt").read_text().strip()
    specs=list(panel(which))
    cases={c["case"]:c for c,_ in specs}
    sources={c["case"]:rows for c,rows in specs}
    for name,items in (("cases",list(cases.values())),("sources",[r for _,rows in specs for r in rows])):
        with (raw/"design"/(name+".csv")).open() as f:
            check(list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in items],name)
    cnt=list(counters(raw/"counters.csv.gz"))
    check(len(cnt)==len(cases)*2,"NCU range count")
    by_source=defaultdict(list)
    by_case=defaultdict(list)
    counts=defaultdict(list)
    sample_rows,cta_rows,profile_rows=[],[],[]
    digests,order={},{}
    for series,reps in (("time",5),("order",2)):
        seen=set()
        for replay,idx,warps in launches(raw,series,len(cases)*reps):
            name=warps[0]["case"]
            rep=idx//len(cases)
            check(all(r["case"]==name and r["rep"]==rep for r in warps),"mapping")
            tag=(name,rep,replay)
            check(tag not in seen,tag)
            seen.add(tag)
            timing_values,ctas=timing(warps,sources[name],digests)
            ident=dict(case=name,series=series,rep=rep,replay=replay,index=idx)
            by_case[series,name].append(timing_values)
            sample_rows.append({**ident,**timing_values})
            for b,r in enumerate(ctas):
                by_source[series,name,b].append(r)
                cta_rows.append({**ident,**r})
            if series=="order":
                check(order.setdefault(idx,name)==name,"replay case mismatch")
                if replay==0:
                    counts[name].append(cnt[idx])
                    profile_rows.append(dict(case=name,rep=rep,index=idx,**cnt[idx]))
        check(len(seen)==len(cases)*reps*(1 if series=="time" else 2),"unexpected NCU replay count")
    results=[]
    trace={"time":[],"order":[]}
    for name,c in cases.items():
        row=dict(c)
        pair=counts[name]
        check(len(pair)==2,"replicate count")
        for k in pair[0]:
            row[k]=mean(t[k] for t in pair)
        row["hit_pct"]=100*row["hit_sectors"]*32/row["lr"]
        row["dram_fraction"]=row["dr"]/row["lr"]
        row.update(repeats=5,profiles=2,ncu_passes_per_profile=2)
        for metric in ("lr","dr","hit_sectors"):
            diff=abs(pair[0][metric]-pair[1][metric])
            row[metric+"_spread_pct"]=100*diff/row[metric] if row[metric] else ""
        for series,prefix in (("time",""),("order","ncu_")):
            obs=by_case[series,name]
            for k in obs[0]:
                row[prefix+k]=median(r[k] for r in obs)
            row[prefix+"disjoint_count"]=sum(r["disjoint"] for r in obs)
            row[prefix+"overlap_count"]=sum(r["gate_overlap_ns"]>0 for r in obs)
            for b,s in enumerate(sources[name]):
                times=by_source[series,name,b]
                tr=dict(s)
                for k in ("start_cycles","half_period"):
                    tr[k]=median(x[k] for x in times)
                trace[series].append(tr)
        row["ncu_shift_pct"]=100*(row["ncu_elapsed_ns"]/row["elapsed_ns"]-1)
        results.append(row)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"scan.csv",results)
    write(out/"samples.csv",sample_rows)
    write(out/"profiles.csv",profile_rows)
    write(out/"observed_sources.csv",trace["time"])
    write(out/"profile_sources.csv",trace["order"])
    # Fixed gzip header for byte-identical local regeneration.
    import io
    with gzip.GzipFile(filename=str(out/"cta.csv.gz"), mode="xb",mtime=0) as f:
        with io.TextIOWrapper(f,encoding="utf-8") as text:
            w=csv.DictWriter(text,fieldnames=list(cta_rows[0]))
            w.writeheader()
            w.writerows(cta_rows)
    print(which,len(results),"cases,",len(sample_rows),"launches,",len(profile_rows),"counter ranges,",
          len(cta_rows)*8,"warp digests")
    for k in ("lr_spread_pct","dr_spread_pct","ncu_shift_pct","missed_gate_pct","ncu_missed_gate_pct"):
        print(k,"mean absolute",mean(abs(r[k]) for r in results),"maximum absolute",max(abs(r[k]) for r in results))


if __name__=="__main__":
    process(Path(sys.argv[1]),Path(sys.argv[2]))

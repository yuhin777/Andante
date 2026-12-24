"""Validate raw timing gates and NCU ranges, preserve all twenty conditions."""
from collections import defaultdict
import csv
import gzip
import hashlib
from itertools import groupby
from pathlib import Path
from statistics import median, mean
import sys

from design import panel


def check(ok, key):
    if not ok:
        raise ValueError(key)


def counters(path):
    with gzip.open(path, 'rt') as f:
        lines = csv.reader(s for s in f if s.startswith('"'))
        header, units = next(lines), next(lines)
        for idx, row in enumerate(lines):
            check(int(row[header.index("ID")]) == idx and row[header.index("Kernel Name")] == "range", idx)
            out = {}
            for op, k in (("read", "r"), ("write", "w")):
                l = header.index(f"lts__t_sectors_op_{op}.sum")
                d = header.index(f"dram__bytes_op_{op}.sum")
                check(units[l] == "sector" and units[d] == "byte", "units")
                out['l'+k] = int(row[l].replace(',', '')) * 32
                out['d'+k] = int(row[d].replace(',', ''))
            check(min(out.values()) >= 0 and out["lr"] and out["dr"], out)
            yield out


def timing(rows, geometry, reference):
    keys, p, lag = (geometry[k] for k in ("keys", "p", "lag_cycles"))
    n = keys//64
    sm = {}
    for j, r in enumerate(rows):
        b, w = divmod(j, 8)
        check((r["cta"],r["warp"]) == (b,w), j)
        check(sm.setdefault(b,r["sm"]) == r["sm"], (b,w))
        check(reference.setdefault((keys,w),r["digest"]) == r["digest"], r)
        t = (lag if b>=42 else 0) + w*8*p
        last = t + (n-1)*64*p
        check(t <= r["first_cycle"] < r["last_cycle"] < r["end_cycle"]
              and r["last_cycle"] >= last and r["first_ns"] < r["last_ns"] <= r["end_ns"], r)
        check(r["slip_max"] >= max(r["first_cycle"]-t, r["last_cycle"]-last)
              and r["slip_sum"] >= r["slip_max"] >= 0 and 0 <= r["late"] <= n, r)
    check(len(rows)==672 and len(set(sm.values()))==84, "placement")
    out = {}
    for prefix, group in (("a",rows[:336]), ("b",rows[336:])):
        for unit in ("ns","cycle"):
            out[prefix+"_first_"+unit] = min(r["first_"+unit] for r in group)
            out[prefix+"_last_"+unit] = max(r["last_"+unit] for r in group)
            out[prefix+"_end_"+unit] = max(r["end_"+unit] for r in group)
    # Use device-global ns for actual cross-SM overlap. Cycles only share
    # local origins relative to each CTA's release epoch.
    out["actual_lag_ns"] = out["b_first_ns"] - out["a_first_ns"]
    out["interval_ns"] = max(out["a_end_ns"],out["b_end_ns"]) - min(out["a_first_ns"],out["b_first_ns"])
    out["gate_overlap_ns"] = max(0, min(out["a_last_ns"],out["b_last_ns"])
                                  - max(out["a_first_ns"],out["b_first_ns"]))
    out["gate_gap_ns"] = max(0, out["b_first_ns"]-out["a_last_ns"])
    out["mean_slip_cycles"] = sum(r["slip_sum"] for r in rows)/(len(rows)*n)
    out["max_slip_cycles"] = max(r["slip_max"] for r in rows)
    out["missed_gate_pct"] = 100*sum(r["late"] for r in rows)/(len(rows)*n)
    return out


def write(path, rows):
    with path.open("x") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def process(raw, out):
    for manifest in ("inputs.sha256","outputs.sha256"):
        for row in (raw/manifest).read_text().splitlines():
            h, name = row.split()
            check(hashlib.sha256((raw/name).read_bytes()).hexdigest()==h, name)
    design = {r["case"]:r for r in panel()}
    with (raw/"design.csv").open() as f:
        check(list(csv.DictReader(f)) == [{k:str(v) for k,v in r.items()} for r in design.values()], "panel")
    counts = list(counters(raw/"counters.csv.gz"))
    check(len(counts)==40, "range count")
    by_case, digests, samples = defaultdict(list), {}, []
    measures = ("lr","lw","dr","dw")
    for series, reps in (("time",5),("order",2)):
        with gzip.open(raw/(series+".csv.gz"),"rt") as f:
            groups = groupby(csv.DictReader(f),key=lambda r:int(r["range"]))
            for i,(idx, rows) in enumerate(groups):
                values = [{k:(v if k=="case" else int(v)) for k,v in r.items()} for r in rows]
                key = values[0]["case"]
                check(idx==i and all(r["case"]==key and r["rep"]==i//20 for r in values), (series,idx))
                spans = timing(values,design[key],digests)
                c = counts[i] if series=="order" else dict.fromkeys(measures,"")
                item = dict(series=series, index=i, case=key, rep=i//20, **c, **spans)
                by_case[series,key].append(item)
                samples.append(item)
        for key in design:
            check([r["rep"] for r in by_case[series,key]]==list(range(reps)), (series,key))
    summary = []
    for key, geom in design.items():
        row = dict(geom)
        a,b = by_case["order",key]
        for metric in measures:
            row[metric] = (a[metric]+b[metric])/2
        row.update(repeats=5, profiles=2, footprint_bytes=geom["keys"]*68, requested_bytes=geom["keys"]*68*84)
        row["dram_fraction"] = row["dr"]/row["lr"]
        for metric in ("lr","dr"):
            row[metric+"_spread_pct"] = 100*abs(a[metric]-b[metric])/row[metric]
        for group, prefix in (("time",""),("order","ncu_")):
            for k in spans:
                row[prefix+k] = median(r[k] for r in by_case[group,key])
        row["ncu_shift_pct"] = 100*(row["ncu_interval_ns"]/row["interval_ns"]-1)
        summary.append(row)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"scan.csv", summary)
    write(out/"samples.csv", samples)
    print(len(samples), "ranges,", len(summary), "conditions,",len(samples)*672, "warp digests")
    for k in ("lr_spread_pct","dr_spread_pct","ncu_shift_pct","missed_gate_pct","ncu_missed_gate_pct"):
        print(k,"mean absolute",mean(abs(r[k]) for r in summary),"maximum absolute",max(abs(r[k]) for r in summary))


if __name__=="__main__":
    process(Path(sys.argv[1]),Path(sys.argv[2]))

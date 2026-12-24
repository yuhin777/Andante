"""Audit planned and realized launch differences without assuming fixed GHz."""
from collections import defaultdict
import csv
import gzip
from itertools import groupby
from pathlib import Path
from statistics import mean, median
import sys


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def audit(design, results):
    settings=defaultdict(list)
    for row in read(design/"sources.csv"):
        settings[row["case"]].append(row)
    series=defaultdict(list)
    ids=("case","series","rep","replay","index")
    with gzip.open(results/"cta.csv.gz","rt") as f:
        for key, block in groupby(csv.DictReader(f),lambda row:tuple(row[k] for k in ids)):
            name,kind,*_=key
            observed=list(block)
            src=settings[name]
            if len(observed)!=len(src) or any(x["source"]!=s["source"] for x,s in zip(observed,src)):
                raise ValueError(key)
            cohorts=defaultdict(list)
            for r,s in zip(observed,src):
                if s["kind"]=="key":
                    cohorts[int(s["cohort"])].append((r,s))
            first=cohorts[min(cohorts)]
            second=cohorts[max(cohorts)]
            def bounds(rows):
                return (min(int(r["first_ns"]) for r,s in rows),
                        max(int(r["last_ns"]) for r,s in rows),
                        max(int(r["end_ns"]) for r,s in rows))
            start_a,stop_a,end_a=bounds(first)
            start_b,stop_b,end_b=bounds(second)
            # A complete burst train has H-1 gate intervals. The nominal
            # delay uses H full periods. Convert the measured gate extent
            # to H intervals with the same endpoint convention.
            a=first[0][1]
            b=second[0][1]
            halves=int(a["key_bytes"])//544
            observed_span=(stop_a-start_a)*halves/(halves-1)
            nominal_span=int(a["half_period"])*halves
            commanded=(int(b["start_cycles"])-int(a["start_cycles"]))/nominal_span
            actual=(start_b-start_a)/observed_span
            series[name,kind].append(dict(
                nominal_offset_pct=100*commanded,measured_offset_pct=100*actual,
                offset_error_pp=100*(actual-commanded),
                first_rate_pct=mean(float(r["rate_pct"]) for r,s in first),
                last_rate_pct=mean(float(r["rate_pct"]) for r,s in second),
                max_cta_rate_error_pct=max(abs(100-float(r["rate_pct"])) for r in observed),
                max_midpoint_error_pct=max(float(r["max_mid_drift_pct"]) for r in observed),
                gate_overlap_ns=max(0,min(stop_a,stop_b)-max(start_a,start_b)) if len(cohorts)>1 else 0,
                completion_gap_ns=max(0,start_b-end_a) if len(cohorts)>1 else 0,
                separated=int(len(cohorts)>1 and start_b>=end_a)))
    for name in settings:
        for kind,n in (("time",5),("order",4)):
            points=series[name,kind]
            if len(points)!=n:
                raise ValueError((name,kind))
            yield dict(case=name,series=kind,launches=n,
                       **{k:median(r[k] for r in points) for k in points[0] if k!="separated"},
                       max_abs_offset_error_pp=max(abs(r["offset_error_pp"]) for r in points),
                       separated_count=sum(r["separated"] for r in points))


if __name__=="__main__":
    out=Path(sys.argv[2])
    data=list(audit(Path(sys.argv[1]),out))
    with (out/"gates.csv").open("x") as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

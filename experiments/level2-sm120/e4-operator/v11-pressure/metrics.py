"""Shared latency error reporting. Strong labels must be set before observing paired data."""
import csv
import math
from statistics import mean,median
from collections import defaultdict
from pathlib import Path
import hashlib

def read(path):
    with open(path) as g:
        return list(csv.DictReader(g))

def write(path, rows):
    with open(path,'x',newline='') as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check(ok,why):
    if not ok:
        raise ValueError(why)

def groups(rows,*fields):
    out=defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in fields)].append(row)
    return out

def quantile(x,q):
    return sorted(x)[math.ceil(q*len(x))-1]

# Evaluated on unthrottled, solo-conditioned offers, never on paired observations.
def strong(kl,kd,al,ad):
    return kl>=.25 and kl+al>=.55 and kd<=.02 and ad>=.70

def score(rows,dest):
    check(len(rows)==len(set((r['case'],r['mode'],r['variant']) for r in rows)), "duplicate")
    metrics=[]
    for (policy,scan,model),cases in groups(rows,'policy','scan','variant').items():
        for part in ('all','strong','target','other'):
            pts=[r for r in cases if part=='all' or
                 (part=='other' and not int(r["strong"])) or
                 (part in ('strong','target') and int(r[part]))]
            for arm in ('i','a','wall'):
                diff=[float(r[arm+"_pred_ns"])-float(r[arm+"_ns"]) for r in pts]
                e=[100*x/float(r[arm+"_ns"]) for r,x in zip(pts,diff)]
                a=[abs(x) for x in e]
                uns=[float(r[arm+"_ref_ns"]) for r in pts]
                metrics.append(dict(policy=policy,scan=scan,variant=model,panel=part,arm=arm,
                    n=len(e),clusters=len({r['case'] for r in pts}),
                    mape=mean(a) if a else None, signed=mean(e) if e else None,
                    median_ape=median(a) if a else None,p95=quantile(a,.95) if a else None,
                    maximum=max(a) if a else None,above15=sum(v>15 for v in a) if a else None,
                    mae_us=mean(map(abs,diff))/1000 if a else None,
                    slowdown_mae_pp=100*mean(abs(x)/u for x,u in zip(diff,uns)) if a else None,
                    observed_slowdown=mean(float(r[arm+"_ns"])/u for r,u in zip(pts,uns)) if a else None,
                    predicted_slowdown=mean(float(r[arm+"_pred_ns"])/u for r,u in zip(pts,uns)) if a else None))
    write(dest/'metrics.csv',metrics)
    write(dest/'points.csv',rows)

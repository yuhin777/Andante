"""Bounded column matrix. Keep electrical misses separate from failed timesteps."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip
import hashlib
import json
import shutil
import time

from column import deck
from cards import campaign, simulate
from measure import measure


def experiments():
    for style in ("sa","full"):
        for q in (0,1):
            d = dict(style=style,q=q,old=1-q,full=True,wledge=30)
            for old in (0,1):
                yield f"{style}-r{old}{q}",dict(d,old=old)
                yield f"{style}-w{old}{q}",dict(d,op="w",same=old==q)
            for op in ("idle","masked","skip"):
                yield f"{style}-{op}{q}",dict(d,op=op)
            if style=="sa":
                for cap in (5,8,11):
                    yield f"{style}-load{cap}-{q}",dict(d,cap=cap)
                for tag,params in (("near",dict(depth=0)),("mid",dict(depth=63)),
                                   ("wide",dict(wledge=65)),("bldouble",dict(blcap=.08,resistance=12)),
                                   ("skew",dict(skew=.1)),("narrow",dict(pulse=30)),
                                   ("long",dict(pulse=100)),("shortwire",dict(blcap=.02,resistance=3))):
                    yield f"{style}-{tag}-{q}",dict(d,cap=8,**params)
                for corner,temp in (("SS",85),("FF",0)):
                    for op in ("r","w","idle"):
                        yield f"{corner}-{op}{q}",dict(d,op=op,corner=corner,temp=temp,
                                                       cap=8)


def run(job):
    name,opts=job
    t=time.time()
    records=[]
    for attempt,(solver,step) in enumerate((("gear",3),("gear",1.75),("trap",2))):
        kw=dict(opts,solver=solver,step=step)
        text,controls,counts=deck(**kw)
        d=Path("reports")/f"{name}-a{attempt}"
        record=dict(name=name,kw=kw,attempt=attempt,
                    counts={"_".join(map(str,k)):v for k,v in counts.items()},
                    sha=hashlib.sha256(text.encode()).hexdigest())
        records.append(record)
        try:
            simulate(d,text)
        except RuntimeError as err:
            if "Timestep too small" not in str(err):
                raise
            record["error"]=str(err)
            (d/"sample").unlink(missing_ok=True)
            continue
        record.update(measure(d/"sample",kw,controls))
        if record["valid"] and name not in ("sa-r01","sa-r10","sa-w01","sa-w10",
                                               "full-r01","full-r10","sa-skip1","sa-load11-1",
                                               "sa-idle0","sa-masked1","SS-r0","SS-w0"):
            shutil.rmtree(d)
        else:
            with gzip.open(d/"sample.gz","wb") as f:
                f.write((d/"sample").read_bytes())
            (d/"sample").unlink()
        break
    records[-1]["seconds"]=time.time()-t
    return records


if __name__=="__main__":
    args = campaign(load_sweep=True)
    if args.scope == "light":
        jobs=[(f"sa-light{cap}-{q}",dict(style="sa",q=q,old=1-q,full=True,wledge=30,cap=cap))
              for q in (0,1) for cap in (.25,.5,1,1.5)]
    else:
        jobs = list(experiments())
    assert len(jobs)==len(set(n for n,c in jobs))
    with ProcessPoolExecutor(args.workers) as pool, Path("reports/data.jsonl").open("x") as f:
        for measures in pool.map(run,jobs):
            for record in measures:
                print(json.dumps(record,allow_nan=False),file=f,flush=True)
            print(record["name"],record.get("valid","incomplete"),record["attempt"],flush=True)

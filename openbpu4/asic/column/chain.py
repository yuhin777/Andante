"""Replay measured decoder control traces on a full 6T column for two edges."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip
import hashlib
import json
import math
import re
import shutil

from column import deck, VDD, RAILS
from cards import campaign, simulate

CLOCK = 3333
PINS = ("wl","pc","en","ph","pb")


def defaults(phase, q):
    return dict(op=phase,q=q,old=1-q,full=True,wledge=30,cap=11)


def build(controls, case, solver="gear", step=3):
    arch,mode,q=case
    source,ports,_=deck(**defaults("w" if mode=="wr" else "r",q),solver=solver,step=step)
    change=mode=="flip"
    different=125 if q==0 else 126
    if change:
        for line,side in (("bl",0),("bb",1)):
            high=f"{line}{different} 0 x{different}_{side} "
            assert source.count(high)==1
            source=source.replace(high,high.replace(" 0 "," nextwl "))
        ports.append("nextwl")
        if f"v(x{different}_0)" not in source.split("wrdata sample ")[1]:
            source=source.replace("wrdata sample ",f"wrdata sample v(x{different}_0) v(x{different}_1) ")
    for name in ports:
        pat=r"^V"+name+r" "+name+r" 0 (.*)$"
        if name=="nextwl":
            source=source.replace("Vwl wl 0 ", "Vnextwl nextwl 0 0\nVwl wl 0 ")
        assert len(re.findall(pat,source,re.M))==1
        data=[]
        for i,kind in enumerate((("w" if mode=="wr" else "r"),"r")):
            state=controls[arch][kind]
            if name in ("w0","w1"):
                if i==0 and kind=="w" and int(name[-1])==q:
                    points=[(0,0),(370,0),(385,.7),(1035,.7),(1050,0),(CLOCK,0)]
                else:
                    points=[(0,0),(CLOCK,0)]
            elif (name=="nextwl" and i==0) or (name=="wl" and change and i==1):
                points=[(0,0),(CLOCK,0)]
            else:
                points=state["wl" if name=="nextwl" else name]
            # Always preserve the decoder waveform on the second cycle.
            for x,y in points:
                now=i*CLOCK+x
                if data and now-data[-1][0] < .001:
                    assert abs(y-data[-1][1])<.01
                    continue
                data.append((now,y))
        pwl="pwl("+"\n+".join(f" {x:.6f}p {y:.9g}" for x,y in data)+")"
        source=re.sub(pat,f"V{name} {name} 0 "+pwl,source,flags=re.M)
    assert f"tran {step}p 3333p " in source
    return source.replace(f"tran {step}p 3333p ",f"tran {step}p 6666p ")


def score(path,case):
    opener = gzip.open if path.suffix==".gz" else open
    with opener(path,"rt") as f:
        waves=dict(zip(next(f).split(),zip(*[list(map(float,l.split())) for l in f])))
    assert all(math.isfinite(x) for vec in waves.values() for x in vec)
    t=[x*1e12 for x in waves["time"]]
    assert all(b>a for a,b in zip(t,t[1:])) and abs(t[-1]-6666)<.01
    arch,mode,q=case
    change=mode=="flip"
    different=125 if q==0 else 126
    def v(node):
        return waves["v("+node+")"]
    def expected(x,b):
        return x if b else VDD-x
    result=[]
    old=1-q
    for i,kind in enumerate((("w" if mode=="wr" else "r"),"r")):
        read=kind=="r"
        state=1-q if change and i==1 else q
        bit=state if read else old
        active=different if change and i==1 else 127
        indices=[j for j,x in enumerate(t) if 0<=x-i*CLOCK<=CLOCK]
        def time(j):
            return t[j]-i*CLOCK
        def final(y,limit):
            miss=[j for j in indices if y[j]<limit]
            if not miss:
                return 0.
            j=miss[-1]
            if j==indices[-1]:
                return None
            return time(j)+(time(j+1)-time(j))*(limit-y[j])/(y[j+1]-y[j])
        def first(name,threshold):
            return next(j for j in indices if v(name)[j]>threshold)
        out=[expected(x,bit) for x in v("out")]
        t10,t50,t80,t90=[final(out,a*VDD) for a in (.1,.5,.8,.9)]
        slew=t90-t10 if bit!=old and t90 is not None else None
        cell=min(expected(v(f"x{active}_{s}")[j],state^s) for j in indices for s in (0,1)
                 if read or time(j)>=1100)
        held=min(expected(v("out")[j],old) for j in indices if time(j)<650)
        level=min(out[j] for j in indices if time(j)>=1200)
        steady=min(out[j] for j in indices) if old==bit else None
        recovery=min(v(n)[indices[-1]] for n in ("bl","bb","bl127","bb127"))
        other=127 if active!=127 else different if change else 126
        other_bit=q if other==127 else other%2
        disturb=min(expected(v(f"x{other}_{s}")[j],other_bit^s)
                    for j in indices for s in (0,1))
        success=(min(held,level,recovery,disturb)>.8*VDD and cell>(.5 if read else .8)*VDD and
                 (old!=bit or steady>.8*VDD))
        diff=None
        if read:
            a=first("en",.1*VDD)-1
            diff=(1 if state else -1)*(v("bl")[a]-v("bb")[a])
            b=first("ph",.1*VDD)-1
            success &= diff>0 and expected(v("raw")[b],state)>.8*VDD
        rails={}
        for rail in RAILS:
            current=waves[f"i(v{rail})"]
            rails[rail]=-.5e3*VDD*sum((t[j]-t[j-1])*(current[j]+current[j-1]) for j in indices[1:])
        result.append(dict(op=kind,old=old,bit=bit,addr=active,read_diff=diff,disturb=disturb,
                           recovery=recovery,store=cell,held=held,level=level,t50_ps=t50,t80_ps=t80,
                           slew_ps=slew,rails=rails,without_load_fj=sum(rails.values())-.49*11*(bit>old),
                           valid=bool(success)))
        old=bit
    return result


def run(case):
    controls=json.loads(Path("controls.json").read_text())
    arch,mode,q=case
    tag=f"{arch}-{mode}-{q}"
    for attempt,(solver,step) in enumerate((("gear",3),("gear",1.75),("trap",2))):
        source=build(controls,case,solver,step)
        path=Path("reports")/f"{tag}-{attempt}"
        try:
            simulate(path,source)
        except RuntimeError as error:
            if "Timestep too small" not in str(error):
                raise
            (path/"sample").unlink(missing_ok=True)
            continue
        result=score(path/"sample",case)
        ok=all(r["valid"] for r in result)
        if not ok or (q==0 and mode in ("flip","wr")):
            with gzip.open(path/"sample.gz","wb") as f:
                f.write((path/"sample").read_bytes())
            (path/"sample").unlink()
        else:
            shutil.rmtree(path)
        return dict(case=case,solver=solver,step=step,sha=hashlib.sha256(source.encode()).hexdigest(),
                    tag=tag,attempt=attempt,cycles=result,valid=ok)
    raise RuntimeError(tag+" failed after numerical retries")


if __name__=="__main__":
    args = campaign()
    traces=json.loads(Path("controls.json").read_bytes())
    jobs=[(a,m,q) for a in traces for m in ("rr","flip","wr") for q in (0,1)]
    with ProcessPoolExecutor(args.workers) as pool, Path("reports/data.jsonl").open("x") as f:
        for r in pool.map(run,jobs):
            print(json.dumps(r,allow_nan=False),file=f,flush=True)
            print(r["tag"],r["valid"],r["attempt"],flush=True)

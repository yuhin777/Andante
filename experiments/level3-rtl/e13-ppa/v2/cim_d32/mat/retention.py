"""Probe hold, off-state and high receiver load through the next edge."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import sys
import json
import shutil
import math

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"spice"))
from lane import deck, VDD, RAW_FF, PIN_FF, RAILS, expected, outputs
from cards import simulate


def once(s, key, replacement):
    assert s.count(key) == 1
    return s.replace(key,replacement)


def emit(mode, depth, q, old, state, load):
    b = (1 if mode in ("raw6","raw") else 3) if state == "on" else 0
    prev = [old, 1 if mode in ("raw6","raw") else 3]
    s = deck(mode, q, b, rows=depth, pin=True, old=prev)
    s = once(s, "tran 3p 1800p", "tran 3p 3333p")
    if not b:
        s = once(s, "Vclock clock 0 pulse(0 .7 690p 15p 15p 165p 3333p)", "Vclock clock 0 0")
    if state == "idle":
        s = once(s, "Vpc pc_b 0 pulse(.7 0 300p 15p 15p 800p 3333p)", "Vpc pc_b 0 .7")
    if load:
        caps = RAW_FF if mode in ("raw6","raw") else PIN_FF
        for i, (name, c) in enumerate(zip(outputs(mode), caps)):
            s = once(s, f"Cout{i} y{name} 0 {c}f", f"Cout{i} y{name} 0 {load}f")
    return s, expected(q,b,mode) if b else expected(*prev,mode)


def run(cfg):
    mode, depth, q, old, state, load = cfg
    name = "-".join(map(str,cfg))
    d = Path("reports")/name
    s,bits = emit(*cfg)
    simulate(d,s)
    with (d/"sample").open() as f:
        w = dict(zip(next(f).split(),zip(*[list(map(float,l.split())) for l in f])))
    t = [x*1e12 for x in w["time"]]
    assert t[0]<5 and abs(t[-1]-3333)<.001
    assert all(math.isfinite(x) for col in w.values() for x in col)
    target = lambda v,b: v if b else VDD-v
    out = [w["v(y"+n+")"] for n in outputs(mode)]
    margin = [min(target(v[i],b) for b,v in zip(bits,out)) for i in range(len(t))]
    late = [i for i,x in enumerate(margin) if x<.8*VDD]
    good = t[min(late[-1]+1,len(t)-1)] if late else 0
    minimum = min(v for x,v in zip(t,margin) if x>=920)
    slew = []
    if old == 15-q and state == "on" and mode in ("raw6","raw"):
        for bit, v in zip(bits,out):
            normalized = [target(x,bit)/VDD for x in v]
            def last(edge):
                j = max(i for i,x in enumerate(normalized) if x<edge)
                return t[j]+(t[j+1]-t[j])*(edge-normalized[j])/(normalized[j+1]-normalized[j])
            if normalized[-1] >= .9:
                slew.append(dict(rise=bit, t50_ps=last(.5), slew_20_80_ps=last(.8)-last(.2),
                                 slew_10_90_ps=last(.9)-last(.1)))
    guard = min(target(x,(q>>i&1)^int(bool(c))) for i in range(4) for c in ("","b")
                for x in w[f"v(q{depth-1}_{i}{c})"])
    recovery = min(v[-1] for k,v in w.items() if k.startswith("v(bl"))
    costs = {}
    for r in (*RAILS,"latch","pulse"):
        current = w[f"i(v{r})"]
        costs[r] = -500*VDD*sum((x-y)*(a+b) for x,y,a,b in zip(t[1:],t,current[1:],current))
    ok = min(minimum,recovery)>=.8*VDD and guard>.5*VDD and (state=="on" or not late)
    if ok and (q,old)!=(15,0):
        shutil.rmtree(d)
    return dict(key=name, slew=slew, cfg=cfg, valid=ok, rail_fj=costs, total_fj=sum(costs.values()),
                settled_at_ps=good, margin_v=minimum, cell_v=guard, recovery_v=recovery,
                sha256=hashlib.sha256(s.encode()).hexdigest())


def tasks():
    if len(sys.argv)>2:
        assert sys.argv[2]=="edge"
        # Match the upper load envelope across Q ports. One full-depth bitline.
        for load in (0,7.2,8.85,10.1):
            for q in range(16):
                yield ("raw6",128,q,15-q,"on",load)
        return
    for depth in (16,128):
        for mode in ("raw6","raw","near","sense","split","clamp"):
            if mode in ("raw6","raw"):
                for old in (0,5,10,15):
                    for state in ("skip","idle"):
                        yield (mode,depth,15,old,state,0)
            for q in (0,5,10,15):
                for cap in (0,5,10):
                    yield (mode,depth,q,15-q,"on",cap)


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as pool, Path("reports/data.jsonl").open("w") as f:
        for r in pool.map(run,tasks()):
            print(json.dumps(r,allow_nan=False),file=f,flush=True)
            print(r["key"], r["valid"], r["settled_at_ps"], flush=True)

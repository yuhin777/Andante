"""Integrate signed rail currents, characterize control loading and verify sampled edges."""
import gzip
import math
from column import VDD, RAILS


def measure(path, cfg, controls):
    opener = gzip.open if path.suffix==".gz" else open
    with opener(path,"rt") as f:
        data=dict(zip(next(f).split(),zip(*[list(map(float,l.split())) for l in f])))
    assert all(math.isfinite(v) for col in data.values() for v in col)
    t=[x*1e12 for x in data["time"]]
    assert t[0]<10 and abs(t[-1]-3333)<.01 and all(b>a for a,b in zip(t,t[1:]))
    def volts(name):
        return data[f"v({name})"]
    def current(name):
        return data[f"i(v{name})"]
    def closest(at):
        return min(range(len(t)),key=lambda i:abs(t[i]-at))
    def energy(i,start=0):
        return -500*VDD*sum((t[j]-t[j-1])*(i[j]+i[j-1]) for j in range(start+1,len(t)))
    def target(v,bit):
        return v if bit else VDD-v
    def last(y,b):
        bad=[i for i,v in enumerate(y) if v < b]
        if not bad:
            return 0.
        i=bad[-1]
        if i==len(t)-1:
            return None
        return t[i]+(b-y[i])*(t[i+1]-t[i])/(y[i+1]-y[i])
    cfg = dict(dict(op="r",q=0,old=1,cap=2,style="sa",pulse=55,launch=450,depth=-1,rows=128,wledge=15),**cfg)
    q,old,op,cap,sa=cfg["q"],cfg["old"],cfg["op"],cfg["cap"],cfg["style"]=="sa"
    launch = cfg["launch"]
    addr=cfg["depth"]%cfg["rows"]
    sample=closest(launch+cfg["pulse"]+24+2*cfg["wledge"])
    capture=launch+cfg["pulse"]+2*cfg["wledge"]+(180 if sa else 140)
    mark=closest(capture-20)
    res={}
    rails={r:energy(current(r)) for r in RAILS}
    start=closest(2800)
    leakage={r:energy(current(r),start)*1e6/(t[-1]-t[start]) for r in RAILS}
    ctl={}
    for name in controls:
        v=volts(name)
        # Clock source sees net charge during the positive transition plus
        # the short interval immediately following it. No energy recycling.
        edge=[j for j in range(1,len(v)) if v[j]>v[j-1]+1e-6]
        if not edge:
            ctl[name]=0.
            continue
        start,end=edge[0]-1,closest(t[edge[-1]]+10)
        i=current(name)
        ctl[name]=(-500/VDD)*sum((t[j]-t[j-1])*(i[j]+i[j-1]) for j in range(start+1,end+1))
    expected=q if op=="r" else old
    y=[target(v,expected) for v in volts("out")]
    early=min(target(v,old) for v,x in zip(volts("out"),t) if x<=capture-5)
    arrival=[last(y,m*VDD) for m in (.1,.5,.8,.9)]
    slew=(arrival[-1]-arrival[0]) if all(x is not None for x in arrival) and expected!=old else None
    raw=target(volts("raw")[mark],q)
    cell=[min(target(a,q),target(b,1-q)) for a,b in zip(volts(f"x{addr}_0"),volts(f"x{addr}_1"))]
    recovery=min(volts(k)[-1] for k in ("bl","bb",f"bl{addr}",f"bb{addr}"))
    diff=(1 if q else -1)*(volts("bl")[sample]-volts("bb")[sample])
    correct=min(y[-1],early,cell[-1],recovery)>.8*VDD
    guards=[]
    for key,col in data.items():
        if key.startswith("v(x"):
            r,c = map(int,key[3:-1].split("_"))
            if r!=addr:
                guards.append(min(target(v,(r%2)^c) for v in col))
    if guards:
        correct &= min(guards)>.8*VDD
        res.update(unselected_v=min(guards))
    if op!="w":
        correct &= min(cell)>.5*VDD
    else:
        correct &= min(cell[closest(launch+470):])>.8*VDD
    if op=="r":
        correct &= raw>.8*VDD
        if sa:
            correct &= diff>0 and min(target(volts("s")[mark],q),target(volts("sb")[mark],1-q))>.8*VDD
    if expected==old:
        correct &= min(y)>.8*VDD
    good_940 = min(y[closest(940):])>.8*VDD
    load=.49*cap if expected>old else 0.
    res.update(rail_fj=rails,total_fj=sum(rails.values()),without_load_fj=sum(rails.values())-load,
               static_nw=sum(leakage.values()),leakage_nw=leakage,net_gate_ff=ctl,source_fj=sum(ctl.values())*.49,
               read_diff=diff,sample_ps=t[sample],raw=raw,cell_min=min(cell),cell_final=cell[-1],
               cell_cross=last(cell,.8*VDD),recovery=recovery,held_min=early,t50_ps=arrival[1],
               t80_ps=arrival[2],t90_ps=arrival[3],slew_ps=slew,valid=bool(correct),
               initial_aperture=good_940 and bool(correct),bitline_min=min(*volts("bl"),*volts("bb")))
    return res

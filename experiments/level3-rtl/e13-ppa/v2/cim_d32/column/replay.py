"""Convert compact far-end decoder observations to ngspice PWL stimuli."""
from pathlib import Path
import json
import math
import sys

from chain import CLOCK,PINS,defaults,deck


def reduce_points(trace, tol=.00010):
    # Piecewise-linear approximation with an explicit bound at original samples.
    pending=[(0,len(trace)-1)]
    keep={0,len(trace)-1}
    while pending:
        a,b=pending.pop()
        x,y=trace[a]
        xx,yy=trace[b]
        assert xx>x
        if b<=a+1:
            continue
        v,i=max((abs(trace[j][1]-y-(yy-y)*(trace[j][0]-x)/(xx-x)),j) for j in range(a+1,b))
        if v>tol:
            keep.add(i)
            pending.extend([(a,i),(i,b)])
    return [trace[i] for i in sorted(keep)]


def sample(path,idx,control):
    with (path/str(idx)/"short").open() as f:
        names=next(f).split()
        w=dict(zip(names,zip(*[list(map(float,l.split())) for l in f])))
    assert all(math.isfinite(x) for v in w.values() for x in v)
    data={}
    for k,n in zip(PINS,control):
        points=[]
        for x,y in zip(w["time"],w["v("+n+")"]):
            t=round(x*1e12,6)
            if points and t<=points[-1][0]+.001:
                assert abs(y-points[-1][1])<.005
                continue
            points.append((t,y))
        assert points[0][0]<5 and abs(points[-1][0]-CLOCK)<.01
        points[0]=(0,points[0][1])
        points[-1]=(CLOCK,points[-1][1])
        data[k]=reduce_points(points)
    return data


def reference():
    result={}
    for op in ("r","w"):
        s,_,_=deck(**defaults(op,1))
        pulses={}
        for pin in PINS:
            raw=next(line for line in s.splitlines() if line.startswith(f"V{pin} ")).split(" 0 ",1)[1]
            if raw.startswith("pulse"):
                a,b,start,rise,fall,width,_=[float(x.rstrip("p")) for x in raw[6:-1].split()]
                end=start+rise+width
                points=[(0,a),(start,a),(start+rise,b),(end,b),(end+fall,a),(CLOCK,a)]
            else:
                points=[(0,float(raw)),(CLOCK,float(raw))]
            pulses[pin]=points
        result[op]=pulses
    return result


def build(path,selected):
    analog=json.loads(selected.read_text())
    result={}
    for arch in ("mono","twin","mirror"):
        result[arch]={}
        for op in ("r","w"):
            if analog[arch][op] is None:
                result[arch][op]=reference()[op]
                continue
            idx,wl,pc,en,ph,pb=analog[arch][op]
            result[arch][op]=sample(path,idx,(wl,pc,en,ph,pb))
    return result


if __name__=="__main__":
    controls={"reference":reference()}
    if sys.argv[1]!="reference":
        controls.update(build(Path(sys.argv[1]),Path(sys.argv[2])))
    Path(sys.argv[3]).write_text(json.dumps(controls,allow_nan=False)+"\n")

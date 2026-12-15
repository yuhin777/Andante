"""Translate routed Q loads into transition-specific slew and event time."""
from bisect import bisect_left
import json
from ledger import caps, pins, get


def profile(root,dest,labels,variants,light=False):
    records=(root.parent/"column/matrix/data.jsonl").read_text().splitlines()
    table={v["name"]:v for v in map(json.loads,records)}
    lib=pins(root.parent.parent/"20261214-v2-timing-closure/t3-andante-map-a/work",
             get(root.parent/"glitch/placed/identity.json"))
    low=(.25,.5,1,1.5) if light else ()
    if light:
        extras=(root.parent/"column/light/data.jsonl").read_text().splitlines()
        for case in map(json.loads,extras):
            assert case["valid"] and case["name"] not in table
            table[case["name"]]=case
    grid=(*low,2,5,8,11)
    curves={}
    for rising in (0,1):
        points=[table[f"sa-r{1-rising}{rising}"]]+[table[f"sa-load{c}-{rising}"] for c in (5,8,11)]
        points=[table[f"sa-light{c}-{rising}"] for c in low]+points
        for key in ("t50_ps","slew_ps"):
            curves[rising,key]=[v[key] for v in points]
    def interp(load,rising,key):
        assert 0<load<=grid[-1] and (not light or load>=grid[0])
        hi=max(1,bisect_left(grid,load))
        lo=hi-1
        a=curves[rising,key]
        return a[lo]+(a[hi]-a[lo])*(max(grid[0],load)-grid[lo])/(grid[hi]-grid[lo])
    result={}
    for label in labels:
        d=root/("variants" if variants else "detail")/label
        ports=caps(d/"detail.spef.gz",lib,True)
        result[label]=seq=[]
        with (dest/(label+".times")).open("w") as times,(dest/(label+".slew")).open("w") as slew:
            for i in range(128):
                k=f"response_i[{i}]"
                ff=sum(ports[k])
                t=[]
                for r,edge in enumerate(("fall","rise")):
                    s=interp(ff,r,"slew_ps")
                    t.append(round(interp(ff,r,"t50_ps")*100))
                    print(f"set_input_transition -{edge} {s:.4f} [get_ports {{{k}}}]",file=slew)
                    seq.append(dict(pin=k,rise=r,ff=ff,slew=s,t50=t[-1]/100))
                print(*t,file=times)
    (dest/"profile.json").write_text(json.dumps(result,indent=2))

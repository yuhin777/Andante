"""Cross-check signal transition energy from pin and SPEF loads only."""
import gzip
import json
import re
import sys
from pathlib import Path
from collections import Counter,defaultdict
from audit import load,counts,levels,MODES,SHAPES,MODELS,sha


def pins(root,ref):
    result={}
    for name,h in ref["lib"].items():
        path=root/(name+".lib")
        assert sha(path)==h
        for blk in path.read_text().split("\n  cell (")[1:]:
            kind=blk.split(")")[0]
            port=blk.split("\n    pin (")[1:]
            for sub in port:
                if 'direction : input;' in sub:
                    f=lambda side:float(re.search(side+r'_capacitance : ([\d.]+);',sub)[1])
                    result[kind,sub.split(")")[0]]=(f("rise"),f("fall"))
    return result


def wire_cost(path,pin):
    t=gzip.decompress(path.read_bytes()).decode()
    assert '"PIN_CAP NONE"' in t and '*C_UNIT 1 FF' in t
    result={}
    for part in t.split("\n*D_NET ")[1:]:
        name,ff=part.splitlines()[0].split()
        rise=fall=0.
        drivers=[]
        for line in part.splitlines():
            if not line.startswith(("*P ","*I ")):
                continue
            s=line.split()
            if s[0]=="*P" and s[2]=="O":
                rise+=3.898
                fall+=3.898
            elif s[0]=="*I" and s[2]=="I":
                assert s[3]=="*D"
                r,f=pin[s[4],s[1].split(":")[1]]
                rise+=r
                fall+=f
            else:
                drivers.append(s[1].replace(":","/"))
        src,=drivers
        if not src.startswith("clk"):
            assert src not in result
            result[src]=(float(ff),max(rise,fall))
    return result


def costs(case,base,hist,wire,group):
    assert set(wire)==set(base)==set(hist)==set(group)
    charge=defaultdict(Counter)
    for name,(bus,cell) in wire.items():
        pairs=(hist[name][1]-base[name][1])//2
        assert 2*pairs==hist[name][1]-base[name][1] and pairs>=0
        c=Counter(wire_fj=pairs*bus*.49/8192,pin_fj=pairs*cell*.49/8192,
                  total_fj=pairs*(bus+cell)*.49/8192)
        charge["total"].update(c)
        charge[group[name]].update(c)
    return dict(charge)


def main(e13,root):
    ref=load(root/"placed/identity.json")
    hist=load(root/"audit.json")
    pin=pins(e13/"20261214-v2-timing-closure/t3-andante-map-a/work",ref)
    result={}
    for mode in MODES:
        group=levels(root/"placed",mode)
        wires=wire_cost(root.parent/"physical/mono"/(mode+"-mono")/"gr.spef.gz",pin)
        for shape in SHAPES:
            case=mode+"_"+shape
            base=counts(root/"placed"/(case+".saif"))
            for model in MODELS:
                delayed=root/model/(case+".saif")
                key=case+"_"+model
                assert sha(delayed)==hist[key]["saif"]
                result[key]=costs(case,base,counts(delayed),wires,group)
    print(json.dumps(result,indent=2,sort_keys=True))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))

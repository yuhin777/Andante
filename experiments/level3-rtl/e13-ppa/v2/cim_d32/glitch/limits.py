"""Discard short simulated excursions without claiming an analog pulse transfer."""
from collections import defaultdict
from pathlib import Path
from audit import bundle,levels
from charge import pins,wire_cost,load,MODES
import sys
import json


def main(e13,root,job):
    ref=load(root/"placed/identity.json")
    totals=load(root/"charge.json")
    pin=pins(e13/"20261214-v2-timing-closure/t3-andante-map-a/work",ref)
    costs={m:wire_cost(root.parent/"physical/mono"/(m+"-mono")/"gr.spef.gz",pin)
           for m in MODES}
    out={}
    for label,text in bundle(root/job):
        mode,shape,model=label.rsplit("_",2)
        bins=[0.]*5
        for line in text.splitlines():
            name,*counts=line.split()
            ff=sum(costs[mode][name])
            for i,x in enumerate(map(int,counts[-5:])):
                bins[i]+=ff*x*.49/8192
        out[label]={str(thresh):sum(bins[i:]) for i,thresh in enumerate((0,10,20,40,80))}
        assert abs(out[label]["0"]-totals[label]["total"]["total_fj"])<1e-6
    print(json.dumps(out,indent=2,sort_keys=True))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])

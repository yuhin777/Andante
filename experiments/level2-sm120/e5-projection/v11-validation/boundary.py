"""Kernel-boundary admission sensitivity. A new hypothesis, never V11."""
import argparse
from pathlib import Path
import csv
import json
from collections import defaultdict
import subprocess
import sys
from stress import once
from real_predict import rows, require


def extract(path, plan, output):
    # Only the independent A entry, recorded before any joint in this trace.
    modes=defaultdict(list)
    for r in rows(plan):
        modes[r["case"]].append(r["mode"])
    data={}
    for line in path.read_text().splitlines():
        trace=json.loads(line)
        case=trace["case"]
        require(modes[case][:2]==["I","A"],"unexpected ordering")
        seq=sorted(trace["kernels"],key=lambda x:x["begin"])
        j=[i for i,k in enumerate(seq) if "mark_epoch" in k["name"]][1]
        kernels=[]
        for k in seq[j+1:]:
            if "sweep_data" in k["name"]:
                break
            require("index_reader" not in k["name"] and "lag_delay" not in k["name"], "not solo")
            kernels.append(k)
        t0,t1=kernels[0]["begin"],kernels[-1]["end"]
        data[case]=[[(k["begin"]-t0)/(t1-t0),(k["end"]-t0)/(t1-t0)] for k in kernels]
    require(data.keys()==modes.keys(),"solo geometry")
    with output.open("x") as f:
        json.dump(data,f,indent=2)


def stage(root,bounds):
    original=(root/"real_predict.py").read_text()
    staged=once(original,'            body += f"{d[', '''            if lag<0:
                norm=-lag/t["A"]
                for start,finish in EDGES[name]:
                    if start<=norm<finish:
                        lag=-max(-lag,round(finish*t["A"]))
                        break
            body += f"{d[''')
    script=root/"admission.py"
    with script.open("x") as f:
        f.write("EDGES="+bounds.read_text()+"\n"+staged)


def convert(data,base,output):
    # Restore the original CUDA event boundary, which includes queue time.
    old={(r["case"],r["mode"]):r for r in rows(base) if r["variant"]=="M5"}
    trial=rows(data)
    require(len(trial)==len(old),"coverage")
    with output.open("x") as f:
        w=csv.DictWriter(f,fieldnames=list(trial[0])+["wait_ns"])
        w.writeheader()
        for r in trial:
            p=old[r["case"],r["mode"]]
            wait=int(p["lag_ns"])-int(r["lag_ns"])
            require(wait>=0 and (wait==0 or int(p["lag_ns"])<0),"delay")
            r.update(variant="boundary",wait_ns=wait,i_ns=float(r["i_ns"])+wait,
                     lag_ns=p["lag_ns"])
            w.writerow(r)


if __name__=="__main__":
    command,*args=sys.argv[1:]
    {"extract":extract,"stage":stage,"convert":convert}[command](*map(Path,args))

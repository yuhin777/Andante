"""Extend the V11 native adapter in a fresh staging directory.

No concurrent measurements, counter columns or fitted timing coefficients.
"""
import argparse
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from stage import once, HERE
ORIGINAL=HERE.parent/"v11-validation"
sys.path.insert(0,str(ORIGINAL))
from real_predict import rows, require, get_times, HEADER

VARIANTS=("M5","admit","sm","dual","l2only","dramonly","strong")


def stage(path):
    path.mkdir(parents=True,exist_ok=False)
    cpp=(ORIGINAL/"real.cpp").read_text()
    cpp=once(cpp,"using Grid =", '#include "coincidence.hpp"\nusing Grid =')
    cpp=once(cpp,"ni==8 && na==84","(ni==8||ni==64) && (na==84||na+ni==84)")
    cpp=once(cpp,"double ti,ta,tc,l2,dram;","double ti,ta,tc,l2,dram,reduced;")
    cpp=once(cpp,">>p.l2>>p.dram",">>p.l2>>p.dram>>p.reduced")
    cpp=once(cpp,"    auto [f,g]=Grid::grants(il/di/l2,id/di/dram,al/da/l2,ad/da/dram,order,sources,na);",
    """    // The native graph loses capacity only while scanner CTAs are live.
    // Reduced-partition A time is an independent solo with exactly 84-ni SMs.
    const bool shares=na==84 && variant!="M5" && variant!="admit";
    double duty=shares?std::min(1.,da/reduced):1.;
    const double x=il/di/l2, y=id/di/dram, a=al*duty/da/l2, b=ad*duty/da/dram;
    auto hard=Grid::grants(x,y,a,b,order,sources,shares?84-ni:na);
    int link=variant=="l2only"?1:variant=="dramonly"?2:0;
    double strength=variant=="strong"?1.:(variant=="dual"||link)?.5:0.;
    auto [f,g]=Coincidence::bound(hard,x,y,a,b,strength,link);
    g*=duty;""")
    (path/"proxy.cpp").write_text(cpp)
    shutil.copyfile(HERE/"coincidence.hpp",path/"coincidence.hpp")


def releases(pct,t,edges,admit):
    lag=t["pi"]*pct//100 if pct>=0 else -(t["pa"]*(-pct)//100)
    hold=0
    if admit and lag<0:
        progress=-lag/t["A"]
        for left,right in edges:
            if left<=progress<right:
                hold=max(0,round(t["A"]*right)+lag)
                break
    return lag,hold


def prepare(args):
    layout=defaultdict(list)
    for r in rows(args.design/"design.csv"):
        layout[r["case"]].append(r)
    inputs=get_times(args.solos,layout)
    ref=json.loads((args.priors/"solo-kernels.json").read_text())
    files=json.loads((args.design/"sources.json").read_text())
    for x in files.values():
        path=args.maps/x["file"]
        require(hashlib.sha256(path.read_bytes()).hexdigest()==x["map_sha256"],path)
    ports=rows(args.priors/"ports.csv")
    rates=[mean(float(p["gbps"]) for p in ports if p["series"]=="time" and p["probe"].startswith(tag))
           for tag in ("L2","DRAM")]
    prior={r["profile"]:r for r in rows(args.priors/"calibration.csv")}
    require(len(layout)==84 and all(len(x)==11 for x in layout.values()),"unexpected design")
    partition={}
    for name,pts in layout.items():
        r=pts[0]
        if r["policy"]=="green":
            partition[r["key"],r["n_i"],r["fan"]]=inputs[name]["A"]

    def build(name):
        items=layout[name]
        r=items[0]
        case=inputs[name]
        is_shared=r["policy"]=="shared"
        require(set(case)=={"I","A","control_I","pi","pa"} and min(case.values())>0,"solo")
        geo=[r[k] for k in "length fan local ratio p n_i n_a".split()]
        geo+=[0,r["history_stride"],r["k_bytes"]]
        require(int(r["n_i"])*int(r["warps"])==128 and r["state"]=="cold","layout")
        reduced=partition[r["key"],r["n_i"],r["fan"]]
        edges=ref[f'{r["profile"]}-{r["length"]}-300000-cold8']
        cal=[prior[r["profile"]][k] for k in "read write writeback cold_read".split()]
        path=args.maps/files[r["key"]]["file"]
        jobs=[]
        release={}
        for v in args.variants:
            if not is_shared and v in ("admit","sm") and "M5" in args.variants:
                continue
            points=[pt for pt in items if v=="M5" or pt["mode"] not in ("I","A","IA","AI","control_I")]
            # The control has no K memory demand. All port trials therefore
            # coincide with the corresponding scheduler-only prediction.
            if v in ("dual","strong","l2only","dramonly") and "sm" in args.variants:
                points=[pt for pt in points if not pt["mode"].startswith("control_")]
            body=[name,v,path,*geo,case["I"],case["A"],case["control_I"],*rates,reduced,*cal,len(points)]
            jobs.append(" ".join(map(str,body)))
            for d in points:
                lag,wait=releases(int(d["lag_pct"]),case,edges,is_shared and v!="M5")
                release[v,d["mode"]]=lag,wait
                jobs.append(f'{d["mode"]} {lag-wait}')
        proc=subprocess.run([args.engine.resolve()],input="\n".join(jobs)+"\n",
                            capture_output=True,text=True)
        require(not proc.returncode,(name,proc.stderr))
        output={}
        for pred in csv.DictReader(io.StringIO(HEADER+"\n"+proc.stdout)):
            v,mode=pred["variant"],pred["mode"]
            lag,wait=release[v,mode]
            require(int(pred["lag_ns"])==lag-wait,"programmed offset")
            duration=float(pred["i_ns"])+wait
            wall=float(pred["elapsed_ns"])
            if (mode not in ("IA","AI")):
                require(abs(wall-max(duration+max(-lag,0),float(pred["a_ns"])+max(lag,0)))<.01,
                        "event boundary")
            pred.update(lag_ns=lag,wait_ns=wait,i_ns=duration,reference_A=reduced,computed_as=v)
            output[v,mode]=pred
        require(len(output)==len(release),"forecast coverage")
        for v in args.variants:
            for d in items:
                mode=d["mode"]
                if (v,mode) in output:
                    continue
                alt="sm" if is_shared and mode.startswith("control_") and mode!="control_I" else "M5"
                output[v,mode]=dict(output[alt,mode],variant=v)
        return list(output.values())

    with args.out.open("x") as f,ThreadPoolExecutor(args.jobs) as pool:
        writer=None
        for forecasts in pool.map(build,layout):
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=forecasts[0].keys())
                writer.writeheader()
            writer.writerows(forecasts)
            f.flush()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="action",required=True)
    commands.add_parser("stage").add_argument("dir",type=Path)
    exp=commands.add_parser("run")
    for item in ("engine","design","priors","solos","maps","out"):
        exp.add_argument("--"+item,required=True,type=Path)
    exp.add_argument("--jobs",type=int,default=6)
    exp.add_argument("--variants",nargs="+",choices=VARIANTS,default=VARIANTS)
    args=p.parse_args()
    if args.action=="stage":
        stage(args.dir)
    else:
        require("M5" in args.variants,"M5 base")
        prepare(args)

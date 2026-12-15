"""Audit all mapped arcs, D32 boundaries and the optional measured gate charges."""
import argparse
from collections import Counter,defaultdict
from functools import cache
import gzip
import hashlib
import math
from pathlib import Path
import re
import sys
import tempfile
from zipfile import ZipFile

import activity
import experiment
from experiment import CASES,DIGITAL,HERE,read,require,save,sha
import audit as original
import reconcile
from screen import TCL,PERIOD


def timing(folder,job,tech,lib,mode):
    from flow import mapping,area_ledger
    rel=read(folder/"release.json")
    design="d32.sv" if mode==15 else "fused.sv"
    require(rel["parameters"]==dict(MODE=mode) and rel["top"]=="d32" and rel["sources"]==[design],"source")
    prefix="reports/"+folder.name
    require((folder/"map.ys").read_text()==mapping(rel).replace("reports/",prefix+"/"),"mapping")
    raw=gzip.decompress((folder/"netlist.v.gz").read_bytes())
    net=gzip.decompress((folder/"local8/netlist.v.gz").read_bytes())
    buf=read(folder/"local8/buffers.json")
    require(hashlib.sha256(raw).hexdigest()==buf["source_sha256"]==buf["collapsed_sha256"]
            and hashlib.sha256(net).hexdigest()==buf["netlist_sha256"],"graph")
    if mode==15:
        require(buf["netlist_sha256"]==activity.power.NETS["held_mask"],"baseline topology")
    data=read(folder/"summary.json")
    census=area_ledger(read(folder/"area.json"),tech,"d32")
    cells=Counter(re.findall(r"^  (\w+_ASAP7_75t_R) \w+ \($",net.decode(),re.M))
    require(cells==Counter(census["cell_counts"])+Counter({buf["buffer"]:data["buffers"]}) and
            census["flops"]==data["flops"]==activity.flops(mode),"cells")
    require(math.isclose(sum(tech["area_um2"][c]*n for c,n in cells.items()),data["area_um2"])
            and buf["limit"]==8 and not buf["modules"]["d32"]["skipped_high_fanout"],"area and buffers")
    expected=TCL.replace("{key_i* read_i}","{key_i* read_i load_key_i}").replace("@CQ@",str(job["query_cq_ps"]))
    require((folder/"screen.tcl").read_text()==expected.replace("@PERIOD@",str(PERIOD)).replace("@OUT@",prefix),"timing")
    require(not any((folder/n).read_text().strip() for n in ("electrical.rpt","setup.rpt")),"diagnostics")
    log=(folder/"sta.log").read_text()
    require("Error" not in log and "D32_DONE" in log and " time 1ps" in log and " capacitance 1fF" in log
            and re.search(r"^core\s+3333\.00\s+0\.00\s+1666\.50\s*$",log,re.M),"clock or units")
    warnings=re.findall(r"^Warning.*",log,re.M)
    require(len(warnings)==10 and all(w.startswith("Warning 1212: work/SIMPLE.lib") for w in warnings),"warnings")
    response=original.pins(net.decode(),lib,data["ports"][0])
    global_slack={}
    for side in ("max","min"):
        worst=float(re.search(r"^worst slack "+side+r" ([-\d.]+)$",log,re.M)[1])
        require(worst>=0 and float(re.search(r"^tns "+side+r" ([-\d.]+)$",log,re.M)[1])==0,"WNS/TNS")
        global_slack[side]=worst
        for family in ("global","key","steer","reg","response","partials"):
            key=family+"_"+side
            text=(folder/(key+".rpt")).read_text()
            slack=list(map(float,re.findall(r"^\s*([-\d.]+)\s+slack \(MET\)",text,re.M)))
            require(len(slack)==(8 if family=="global" else 1) and min(slack)>=0,key)
            require(abs(min(slack)-(worst if family=="global" else data["slack_ps"][key]))<.001,key)
            if family=="response":
                cap,pol,idx=re.search(r"^\s*\d+\s+([.\d]+)\s+20\.0000\s+0\.0000\s+[.\d]+\s+([v^]) response_i\[(\d+)\] \(in\)",text,re.M).groups()
                expected=response[int(idx)]["rise" if pol=="^" else "fall"][int(side=="max")]
                require(abs(float(cap)-expected)<.00011,"response load")
    return dict(summary=data,global_slack=global_slack,inputs=response,netlist_sha256=buf["netlist_sha256"],
                sum_high_ff=sum(max(v["rise"][1],v["fall"][1]) for v in response.values()))


def topology(text,lib,mode):
    """Assign each cell to the nearest register layer, steering or shared logic."""
    if mode==15:
        return reconcile.topology(text,lib)
    @cache
    def cap(cell,port):
        pin=lib[cell].split("    pin ("+port+") {")[1].split("    pin (")[0]
        return tuple(float(re.search(r"\b"+edge+r"capacitance\s*:\s*([.\d]+)",pin)[1])
                     for edge in ("","rise_","fall_"))

    gates,regs,drivers={},{},{}
    totals=[defaultdict(float) for _ in range(3)]
    for cell,inst,body in re.findall(r'^  (\w+_ASAP7_75t_R) (\w+) \(\n(.*?)\n  \);',text,re.M|re.S):
        ports=dict(re.findall(r'\.(\w+)\(([^)]+)\)',body))
        if "QN" in ports:
            y=ports.pop("QN")
            regs[y]=ports["D"]
        else:
            y=ports.pop("Y")
            gates[y]=tuple(ports.values())
        drivers[y]=inst
        for p,n in ports.items():
            for row,c in zip(totals,cap(cell,p)):
                row[n]+=c
    outputs={n for n in drivers if n.startswith(("steer_o","active_o","partial_o"))}
    for n in outputs:
        require(totals[0][n]==0,"Shared output")
        for row in totals:
            row[n]+=reconcile.LOAD

    @cache
    def cone(n):
        if n not in gates:
            return {n}
        return {n}.union(*(cone(p) for p in gates[n]))
    preceding={r:cone(d)&regs.keys() for r,d in regs.items()}
    labels={r:0 for r,src in preceding.items() if src=={r}}
    for layer in range(1,4):
        for r,src in preceding.items():
            if src and all(labels.get(p)==layer-1 for p in src) and r not in labels:
                labels[r]=layer
    require(Counter(labels.values())=={0:128,1:(27 if mode%2 else 89),2:27,3:27},"register boundary")
    kind=("key_ff","d16_active_ff" if mode%2 else "quad_active_ff",
          "alignment_ff" if mode%2 else "d16_active_ff","result_ff")
    steering=set().union(*(cone(y) for y in outputs if y.startswith("steer_o")))
    data=set().union(*(cone(d) for d in regs.values()))
    owners={}
    for n,inst in drivers.items():
        if n in labels:
            owner=kind[labels[n]]
        elif n in steering:
            owner="shared_control" if n in data else "steering_only"
        else:
            owner="data_logic"
        owners[inst]=owner
    scalar,rise,fall=totals
    return drivers,scalar,owners,outputs,{k:max(rise[k],fall[k]) for k in scalar}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","mapped","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--charge",nargs=2,type=Path,metavar=("RAW","COMPRESSED"))
    args=p.parse_args()
    require(not args.out.exists(),"Fresh output")
    folder=activity.reports(args.mapped)
    with tempfile.TemporaryDirectory() as d:
        staged=Path(d)/"source"
        experiment.stage(args.root,staged)
        job=read(staged/"job.json")
        require(job==read(folder/"job.json")==read(args.mapped/"job.json"),"map identity")
        require(all(sha(args.mapped/file)==h for file,h in job["files"].items()),"map inputs")
    sys.path.insert(0,str(DIGITAL.parents[1]))
    from root_repair import libraries
    work=args.root/"20261214-v2-timing-closure/t3-andante-map-a/work"
    require(all(sha(work/(k+".lib"))==h for k,h in reconcile.TT.items()),"logic reference")
    lib=libraries(work)
    tech=read(folder/"technology.json")
    data={name:timing(folder/name,job,tech,lib,mode) for mode,name in CASES.items()}
    require(read(folder/"results.json")=={n:d["summary"] for n,d in data.items()},"summary drift")
    if args.charge:
        raw,compressed=args.charge
        power=activity.reports(compressed,raw)
        with tempfile.TemporaryDirectory() as d:
            staged=Path(d)/"source"
            activity.stage(args.root,args.mapped,staged)
            lock=read(staged/"lock.json")
            require(lock==read(raw/"lock.json")==read(power/"lock.json"),"activity identity")
        require(all(sha(raw/f)==h for f,h in lock.items()),"activity inputs")
        require(sha(compressed/"transfer.py")==sha(HERE/"transfer.py"),"transport")
        with ZipFile(compressed/"input.zip") as f:
            require(sorted(f.namelist())==sorted([*lock,"lock.json"]) and
                    all(hashlib.sha256(f.read(n)).hexdigest()==sha(raw/n) for n in f.namelist()),"zip")
        lib=activity.power.library(work)
        for mode,name in CASES.items():
            graph=topology((raw/(name+".v")).read_text(),lib,mode)
            for case in ("csa","dots3"):
                label=name+"_"+case
                result=reconcile.audit(raw,power/label,label,graph)
                data[name][case]=result
                print(label,result["charged_gate_pj"],result["charged_directional_pj"])
    save(args.out,data)


if __name__=="__main__":
    main()

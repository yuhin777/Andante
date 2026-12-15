"""Offline verification and ownership of the measured D32 gate-power report."""
import argparse
from collections import Counter, defaultdict
from functools import cache
import json
import math
from pathlib import Path
import re
import sys
import tempfile

from power import NETS, library, require, save, sha, stage

TT = {
    "AO":"b1ece108c0a2acd8d01c05cee6daee2834425037b1d9aad625d6f1dd640f1940",
    "OA":"6529c6c72465cd133dfbfb03952327ab2774bb6aa4be866d78fd7bc6c58c9f6f",
    "INVBUF":"a4ceb32e418e1aac8667e28fbd8e9e46baf520180be4db075598a4d7c681a56e",
    "SIMPLE":"fa92e6ab1481810602811b1eea54bc016a341f11fb5188d7512c026599adf038",
    "SEQ":"57a0b403485b99ebd676942af4673ac086b86c7c75fbdc3e5c0038501dd22ba3",
}
PS = 3333
V = 0.70
LOAD = 3.898
COLS = ("internal","switching","leakage","total")


def get(file):
    return json.loads(file.read_text())


def topology(net,lib):
    """Classify each flop from its nearest launch stage and count all receiver loads."""
    @cache
    def cap(cell,port):
        blk = lib[cell].split("    pin ("+port+") {")[1].split("    pin (")[0]
        return tuple(float(re.search(r"\b"+edge+r"capacitance\s*:\s*([.\d]+)",blk)[1])
                     for edge in ("","rise_","fall_"))

    gates,regs = {},{}
    loads,drivers = defaultdict(float),{}
    rise,fall = defaultdict(float),defaultdict(float)
    for cell,inst,body in re.findall(r'^  (\w+_ASAP7_75t_R) (\w+) \(\n(.*?)\n  \);',net,re.M|re.S):
        ports = dict(re.findall(r'\.(\w+)\(([^)]+)\)',body))
        if "QN" in ports:
            y = ports.pop("QN")
            regs[y]=ports["D"]
        else:
            y = ports.pop("Y")
            gates[y]=tuple(ports.values())
        drivers[y]=inst
        for port,wire in ports.items():
            scalar,r,f = cap(cell,port)
            loads[wire]+=scalar
            rise[wire]+=r
            fall[wire]+=f
    outputs = {n for n in drivers if n.startswith(("steer_o","active_o","partial_o"))}
    for n in outputs:
        require(loads[n]==0,"Review shared top output "+n)
        loads[n]+=LOAD
        rise[n]+=LOAD
        fall[n]+=LOAD

    @cache
    def cone(n):
        if n not in gates:
            return {n}
        return {n}.union(*(cone(p) for p in gates[n]))

    preceding = {r:cone(d) & regs.keys() for r,d in regs.items()}
    labels = {r:0 for r,src in preceding.items() if src=={r}}
    for layer in range(1,4):
        for r,src in preceding.items():
            if src and all(labels.get(p)==layer-1 for p in src) and r not in labels:
                labels[r]=layer
    require(Counter(labels.values())=={0:128,1:288,2:89,3:27},"Unexpected register boundary")
    kind = ("key_ff","product_ff","quad_active_ff","result_ff")
    steering = set().union(*(cone(y) for y in outputs if y.startswith("steer_o")))
    data = set().union(*(cone(d) for d in regs.values()))
    owners = {}
    for n,inst in drivers.items():
        if n in labels:
            owners[inst]=kind[labels[n]]
        elif n in steering and n not in data:
            owners[inst]="steering_only"
        elif n in steering:
            owners[inst]="shared_control"
        else:
            owners[inst]="data_logic"
    effective = {k:max(rise[k],fall[k]) for k in loads}
    return drivers,loads,owners,outputs,effective


def audit(staged,folder,label,graph):
    drivers,loads,owners,outputs,effective = graph
    data = get(staged/(label+".json"))
    n = data["cycles"]
    counts = data["counts"]
    require(n==2000 and all(0<=ones<=n and 0<=tc<=n-16 for ones,tc in counts.values()),"activity window")
    require(all(math.isclose(v,loads[k]) for k,v in data["loads_ff"].items()),"PI load disagreement")
    log = (folder/"sta.log").read_text()
    require("D32_POWER_DONE" in log and "Error" not in log and
            re.search(r"^core\s+3333\.00\s+0\.00\s+1666\.50\s*$",log,re.M),"clock or run")
    warnings = [line for line in log.splitlines() if line.startswith("Warning")]
    require(all(line.startswith("Warning 1212: work/SIMPLE.lib") for line in warnings),"Unexpected warnings")
    report = (folder/"coverage.rpt").read_text()
    annotated = re.findall(r"^ saif\s+(\S+)",report,re.M)
    require(len(annotated)==data["pins"] and set(annotated)==set(data["annotations"].values()),"SAIF coverage")
    cells = {}
    for line in (folder/"cells.rpt").read_text().splitlines()[3:]:
        fields = line.split()
        if fields:
            require(len(fields)==5 and fields[4] not in cells,"cell table")
            cells[fields[4]] = [float(x)*PS for x in fields[:4]]
    require(cells.keys()==owners.keys(),"cell coverage")
    total, = [[float(x)*PS for x in line.split()[1:5]]
              for line in (folder/"power.rpt").read_text().splitlines() if line.startswith("Total ")]
    split = {}
    for key in sorted(set(owners.values())):
        group = [cells[inst] for inst,label_ in owners.items() if label_==key]
        split[key] = dict(count=len(group),**dict(zip(COLS,map(math.fsum,zip(*group)))))
    summed = list(map(math.fsum,zip(*cells.values())))
    require(all(math.isclose(a,b,rel_tol=4e-5) for a,b in zip(summed,total)),"component sum")
    require(math.isclose(sum(total[:3]),total[-1],rel_tol=1e-6),"total sum")
    require(all(math.isfinite(v) for v in total) and all(v>=0 for v in total),"invalid power")
    # OpenSTA power has no top input driver. Keep external load owners separate.
    def charge(wire,caps=loads):
        tc = counts[wire][1] if wire!="clk" else n*2
        return 0.5*caps[wire]*V**2*tc/n*1e-3
    primary = {w for w in counts if w not in drivers}
    response = math.fsum(charge(w) for w in primary if w.startswith("response_i"))
    other = math.fsum(charge(w) for w in primary if not w.startswith("response_i"))
    clock = charge("clk")
    output = math.fsum(charge(w) for w in outputs)
    require(other==0 and all(counts[w][1]==0 for w in outputs if w.startswith("steer_o")),"stationarity")
    require(all(math.isclose(charge(w),cells[drivers[w]][1],rel_tol=1e-5,abs_tol=1e-10)
                for w in outputs),"output switching")
    # The scalar capacitance is an independent cross-check, with any model
    # difference shown separately and never added to the reported switching.
    est = math.fsum(charge(w) for w in drivers)
    # Recreate the larger of summed rising and summed falling loads for
    # each mapped driver. This also detects a misplaced SAIF activity.
    require(all(math.isclose(charge(w,effective),cells[inst][1],rel_tol=1e-5,abs_tol=1e-13)
                for w,inst in drivers.items()),"driver switching")
    directional = math.fsum(charge(w,effective) for w in drivers)
    require(math.isclose(directional,total[1],rel_tol=4e-5),"total switching")
    response_directional = math.fsum(charge(w,effective) for w in primary if w.startswith("response_i"))
    require(math.isclose(clock,charge("clk",effective)),"clock capacitance")
    return dict(annotated=len(annotated),windows=16,cycles=n,cells=len(cells),owners_pj=split,
                drivers_crosschecked=len(drivers),switching_directional_pj=directional,
                external_response_directional_pj=response_directional,
                charged_directional_pj=total[-1]+clock+response_directional+other,
                gate_pj=dict(zip(COLS,total)),switching_scalar_pj=est,external_clock_pj=clock,
                external_response_pj=response,external_other_pj=other,output_included_pj=output,
                charged_gate_pj=total[-1]+clock,charged_with_response_pj=total[-1]+clock+response+other)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("results","staged","out"):
        p.add_argument(k,type=Path)
    args = p.parse_args()
    dest = args.staged.resolve()
    bundle = Path(str(dest)+".reports")
    folder = bundle/"artifacts/reports"
    work = args.results/"20261214-v2-timing-closure/t3-andante-map-a/work"
    require(all(sha(work/(k+".lib"))==h for k,h in TT.items()),"logic reference")
    lib = library(work)
    graphs = {name:topology((dest/(name+".v")).read_text(),lib) for name in NETS}
    with tempfile.TemporaryDirectory() as d:
        temp = Path(d)/"source"
        stage(args.results,temp)
        lock = get(temp/"lock.json")
        require(lock==get(dest/"lock.json")==get(folder/"lock.json"),"stage")
        require(all(sha(dest/f)==h for f,h in lock.items()),"inputs")
    manifest = get(bundle/"artifact-manifest.json")
    require(manifest["status"]=="verified","manifest")
    for name,row in manifest["files"].items():
        require(sha(bundle/"artifacts"/name)==row["sha256"],name)
    sys.path.insert(0,str(dest))
    from technology import same_technology
    tech = get(folder/"technology.json")
    actual = get(bundle/"run.json")
    require(actual["state"]=="succeeded" and actual["environment"]["image_id"]==tech["expected_image"]
            and same_technology(tech,get(dest/"reference.json")),"Tool identity")
    report = {}
    for name,graph in graphs.items():
        for case in ("csa","dots3"):
            label = name+"_"+case
            report[label]=audit(dest,folder/label,label,graph)
            print(label,report[label]["charged_gate_pj"],report[label]["charged_with_response_pj"])
    require(not args.out.exists(),"Use fresh output")
    save(args.out,report)


if __name__=="__main__":
    main()

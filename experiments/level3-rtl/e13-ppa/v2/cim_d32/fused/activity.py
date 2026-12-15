"""Evaluate the buffered D32 graphs over the original independent first-key windows."""
import argparse
from collections import defaultdict
from graphlib import TopologicalSorter
from functools import cache
import gzip
import hashlib
from pathlib import Path
import re
import shutil
import sys

from experiment import CASES,DIGITAL,HERE,read,require,save,sha
sys.path.insert(0,str(DIGITAL/"power"))
import power
from power import ALL


def flops(mode):
    require(mode in CASES,mode)
    return 532 if mode==15 else 209 if mode%2 else 271


def graph(text,lib,mode):
    """Return the same evaluate, pins, FF, loads, response width and steer width tuple."""
    pp = mode in (24,25)
    nr, ns = (224,64) if pp else (128,32)
    pi = ["load_key_i","read_i"]+[f"key_i[{i}]" for i in range(128)]+[f"response_i[{i}]" for i in range(nr)]
    pins = dict(zip(pi,pi))
    primary = set(pi) | {"clk"}

    @cache
    def func_of(cell):
        func, = re.findall(r'\bfunction : "([^"]+)";',lib[cell])
        require(re.fullmatch(r'[A-E123!*+() ]+',func),func)
        return func.replace("*","&").replace("+","|").replace("!","~")

    @cache
    def scalar(cell,port):
        blk = lib[cell].split("    pin ("+port+") {")[1].split("    pin (")[0]
        return float(re.search(r'\bcapacitance\s*:\s*([.\d]+)',blk)[1])

    ff,comb,graph,loads = {},{},{},defaultdict(float)
    for cell,inst,body in re.findall(r'^  (\w+_ASAP7_75t_R) (\w+) \(\n(.*?)\n  \);',text,re.M|re.S):
        ports = dict(re.findall(r'\.(\w+)\(([^)]+)\)',body))
        out = "QN" if "QN" in ports else "Y"
        y = ports.pop(out)
        require(y not in pins,"Duplicate driver")
        pins[y] = inst+"/"+out
        for port,net in ports.items():
            if net in primary:
                loads[net] += scalar(cell,port)
        if out=="QN":
            require(cell=="DFFHQNx1_ASAP7_75t_R" and ports["CLK"]=="clk","flop")
            ff[y]=ports["D"]
        else:
            func = func_of(cell)
            comb[y] = re.sub(r'[A-E][123]?',lambda m:"v["+repr(ports[m[0]])+"]",func)
            graph[y] = list(ports.values())
    require(len(ff)==flops(mode) and len(ff)+len(comb)==text.count("_ASAP7_75t_R "),"cell coverage")
    require(set(n for row in graph.values() for n in row).union(ff.values())<=pins.keys(),"undriven")
    lines = ["def evaluate(v):"]
    for name in TopologicalSorter(graph).static_order():
        if name in comb:
            lines.append(f" v[{name!r}]=({comb[name]})&{ALL}")
    scope = {}
    exec("\n".join(lines),scope)
    return scope["evaluate"],pins,ff,loads,nr,ns


def reports(staged,reference=None):
    bundle = Path(str(staged)+".reports")
    folder = bundle/"artifacts/reports"
    manifest = read(bundle/"artifact-manifest.json")
    require(manifest["status"]=="verified","manifest")
    for name,row in manifest["files"].items():
        require(sha(bundle/"artifacts"/name)==row["sha256"],name)
    reference = reference or staged
    sys.path.insert(0,str(reference.resolve()))
    from technology import same_technology
    tech = read(folder/"technology.json")
    actual = read(bundle/"run.json")
    require(actual["state"]=="succeeded" and actual["environment"]["image_id"]==tech["expected_image"]
            and same_technology(tech,read(reference/"reference.json")),"Tool identity")
    return folder


def stage(root,mapped,dest):
    folder = reports(mapped)
    job = read(folder/"job.json")
    require(job==read(mapped/"job.json") and job["cases"]==list(CASES)
            and job["modes"]==list(CASES.values()),"stage")
    require(all(sha(mapped/name)==digest for name,digest in job["files"].items()),"mapping inputs")
    tok = root/"20261215-v2-cim-d32/workload/tokens.hex"
    require(sha(tok)==power.TOK,"tokens")
    records = [[int(x,16) for x in line.split()] for line in tok.read_text().splitlines()]
    lib = power.library(root/"20261214-v2-timing-closure/t3-andante-map-a/work")
    dest.mkdir()
    shutil.copyfile(DIGITAL/"power/power.py",dest/"power.py")
    for name in ("technology.py","reference.json"):
        shutil.copyfile(mapped/name,dest/name)
    for mode,name in CASES.items():
        net = gzip.decompress((folder/name/"local8/netlist.v.gz").read_bytes())
        digest = hashlib.sha256(net).hexdigest()
        require(digest==read(folder/name/"local8/buffers.json")["netlist_sha256"],name)
        if mode==15:
            require(digest==power.NETS["held_mask"],"Different control topology")
        (dest/(name+".v")).write_bytes(net)
        pp = mode in (24,25)
        sim = graph(net.decode(),lib,mode)
        for index,workload in enumerate(("csa","dots3")):
            base = index*4096
            rows = [records[i:i+512:4] for j in range(4) for i in range(base+j*1024,base+j*1024+4)]
            require(all(len(r)==128 and all(x[1]==r[0][1] and x[4] for x in r) for r in rows),"held workload")
            blob,data = power.exercise(sim,rows,pp)
            label = name+"_"+workload
            (dest/(label+".saif")).write_text(blob)
            save(dest/(label+".json"),data)
            tcl = (folder/name/"screen.tcl").read_text().split("check_setup")[0].replace("work/netlist.v",name+".v")
            tcl += f"""read_saif -scope dut {label}.saif
report_activity_annotation -report_annotated > reports/{label}/coverage.rpt
report_power -digits 9 > reports/{label}/power.rpt
report_power -instances [get_cells *] -digits 9 > reports/{label}/cells.rpt
puts D32_POWER_DONE
"""
            (dest/(label+".tcl")).write_text(tcl)
            print(label,data["pins"],flush=True)
    save(dest/"lock.json",{f.name:sha(f) for f in dest.iterdir()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","mapped","dest"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    stage(args.root,args.mapped,args.dest)

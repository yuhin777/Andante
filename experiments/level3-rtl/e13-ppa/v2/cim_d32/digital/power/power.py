"""D32 settled-gate activity and optional pinned OpenSTA screen."""
import argparse
from collections import defaultdict
from graphlib import TopologicalSorter
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
NETS = {"held_pp":"520e6c42a324f779e9ab81e63e2509a71118448459c27c38b8695cb5d59a7bff",
        "held_mask":"110eb8cccbaf3269b984be1de4120ccff69613933b2397a316d65b228d808ad5"}
TOK = "f6dbb18775ebc5348739af8cad3b005a6a3fd1b0f16ac15f9492d0c5af8da7f5"
WIDTH = 16
ALL = (1 << WIDTH) - 1


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def save(file,data):
    file.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")


def library(work):
    cells = {}
    for kind in ("AO","OA","SEQ","SIMPLE","INVBUF"):
        for block in (work/(kind+".lib")).read_text().split("\n  cell (")[1:]:
            cells[block.split(")")[0]] = block
    return cells


def parse(text,lib,pp):
    nr, ns = (224,64) if pp else (128,32)
    pi = ["load_key_i","read_i"]+[f"key_i[{i}]" for i in range(128)]+[f"response_i[{i}]" for i in range(nr)]
    pins = dict(zip(pi,pi))
    ff,comb,graph,loads = {},{},{},defaultdict(float)
    for cell,inst,body in re.findall(r'^  (\w+_ASAP7_75t_R) (\w+) \(\n(.*?)\n  \);',text,re.M|re.S):
        ports = dict(re.findall(r'\.(\w+)\(([^)]+)\)',body))
        out = "QN" if "QN" in ports else "Y"
        y = ports.pop(out)
        require(y not in pins,"Duplicate driver")
        pins[y] = inst+"/"+out
        for port,net in ports.items():
            if net in pi or net=="clk":
                blk = lib[cell].split("    pin ("+port+") {")[1].split("    pin (")[0]
                loads[net] += float(re.search(r'\bcapacitance\s*:\s*([.\d]+)',blk)[1])
        if out=="QN":
            require(cell=="DFFHQNx1_ASAP7_75t_R" and ports["CLK"]=="clk","flop")
            ff[y]=ports["D"]
        else:
            func, = re.findall(r'\bfunction : "([^"]+)";',lib[cell])
            require(re.fullmatch(r'[A-E123!*+() ]+',func),func)
            func = func.replace("*","&").replace("+","|").replace("!","~")
            comb[y] = re.sub(r'[A-E][123]?',lambda m:"v["+repr(ports[m[0]])+"]",func)
            graph[y] = list(ports.values())
    require(len(ff)==532 and len(ff)+len(comb)==text.count("_ASAP7_75t_R "),"cell coverage")
    require(set(n for row in graph.values() for n in row).union(ff.values())<=pins.keys(),"undriven")
    lines = ["def evaluate(v):"]
    for name in TopologicalSorter(graph).static_order():
        if name in comb:
            lines.append(f" v[{name!r}]=({comb[name]})&{ALL}")
    scope = {}
    exec("\n".join(lines),scope)
    return scope["evaluate"],pins,ff,loads,nr,ns


def pack(rows):
    return [sum((x>>i&1)<<j for j,x in enumerate(rows)) for i in range(256)]


def response(q,k,pp):
    result,steer = 0,0
    for i in range(32):
        a,b = q>>(4*i)&15,k>>(4*i)&15
        hi,lo = int(bool(b&6)), b&1
        if not (hi or lo):
            continue
        if pp:
            x,y = int(bool(a&6)), a&1
            result |= ((a>>1)<<4 | x*hi<<3 | x*lo<<2 | y*hi<<1 | y*lo)<<(7*i)
            steer |= (hi*2+lo)<<(2*i)
        else:
            result |= a<<(4*i)
            steer |= 1<<i
    return result,steer


def exercise(sim,rows,pp):
    evaluate,pins,ff,loads,nr,ns = sim
    hist = {k:[0,0] for k in pins}
    old = None
    keys = [r[0][1] for r in rows]
    key = pack(keys)
    expected = []
    v = {y:ALL for y in ff}
    for t in range(-1,131):
        pos = max(0,min(127,t))
        responses,steer = zip(*(response(r[pos][0],k,pp) for r,k in zip(rows,keys)))
        answer = pack([r[pos][6]|r[pos][7]<<13|r[pos][5]<<26 for r in rows])
        expected.append(answer)
        v.update(read_i=ALL,load_key_i=ALL if t<0 else 0)
        v.update({f"key_i[{i}]":x for i,x in enumerate(key[:128])})
        v.update({f"response_i[{i}]":x for i,x in enumerate(pack(responses)[:nr])})
        evaluate(v)
        if t>=0:
            require([v[f"steer_o[{i}]"] for i in range(ns)]==pack(steer)[:ns],"steering")
        if t>=3:
            require([v[f"partial_o[{i}]"] for i in range(26)]+[v["active_o"]]==expected[-4][:27],f"result {t}")
        if 3<=t<128:
            for name,h in hist.items():
                h[0] += v[name].bit_count()
                if old is not None:
                    h[1] += (v[name]^old[name]).bit_count()
            old = v
        v = {y:ALL^v[d] for y,d in ff.items()}
    n = WIDTH*125
    lines = ['(SAIFILE','(SAIFVERSION "2.0")','(DIRECTION "backward")','(DESIGN )','(DIVIDER /)',
             '(TIMESCALE 1 ps)',f'(DURATION {n*3333})','(INSTANCE dut','(NET']
    sub = []
    for name,pin in pins.items():
        ones,tc = hist[name]
        val = f"(T0 {(n-ones)*3333})(T1 {ones*3333})(TX 0)(TC {tc})(IG 0)"
        if "/" in pin:
            inst,p = pin.split("/")
            sub.append(f"(INSTANCE {inst} (NET ({p} {val})))")
        else:
            lines.append(f"({pin} {val})")
    blob = "\n".join(lines+[")"]+sub+["))",""])
    return blob,dict(cycles=n,pins=len(pins),loads_ff=loads,counts=hist,annotations=pins)


def stage(root,dest):
    dig = root/"20261215-v2-cim-d32/digital"
    held = dig/"ob4-cim-d32-hold-1215a"
    report = Path(str(held)+".reports")/"artifacts/reports"
    tok = dig.parent/"workload/tokens.hex"
    require(sha(tok)==TOK,"tokens")
    records = [list(map(lambda x:int(x,16),line.split())) for line in tok.read_text().splitlines()]
    lib = library(root/"20261214-v2-timing-closure/t3-andante-map-a/work")
    dest.mkdir()
    shutil.copyfile(HERE/"power.py",dest/"power.py")
    for name in ("technology.py","reference.json"):
        shutil.copyfile(held/name,dest/name)
    for name,digest in NETS.items():
        net = gzip.decompress((report/name/"local8/netlist.v.gz").read_bytes())
        require(hashlib.sha256(net).hexdigest()==digest,name)
        (dest/(name+".v")).write_bytes(net)
        pp = name=="held_pp"
        sim = parse(net.decode(),lib,pp)
        for index,workload in enumerate(("csa","dots3")):
            base = index*4096
            rows = [records[i:i+512:4] for j in range(4) for i in range(base+j*1024,base+j*1024+4)]
            require(all(len(r)==128 and all(x[1]==r[0][1] and x[4] for x in r) for r in rows),"held workload")
            blob,data = exercise(sim,rows,pp)
            label = name+"_"+workload
            (dest/(label+".saif")).write_text(blob)
            save(dest/(label+".json"),data)
            tcl = (report/name/"screen.tcl").read_text().split("check_setup")[0].replace("work/netlist.v",name+".v")
            tcl += f"""read_saif -scope dut {label}.saif
report_activity_annotation -report_annotated > reports/{label}/coverage.rpt
report_power -digits 9 > reports/{label}/power.rpt
report_power -instances [get_cells *] -digits 9 > reports/{label}/cells.rpt
puts D32_POWER_DONE
"""
            (dest/(label+".tcl")).write_text(tcl)
            print(label,data["pins"],flush=True)
    save(dest/"lock.json",{f.name:sha(f) for f in dest.iterdir()})


def run():
    from technology import audit,same_technology,STA
    lock = json.loads(Path("lock.json").read_text())
    require(all(sha(Path(f))==v for f,v in lock.items()),"identity")
    out,work = Path("reports"),Path("work")
    out.mkdir()
    work.mkdir()
    shutil.copyfile("lock.json",out/"lock.json")
    require(same_technology(audit(out,work),json.loads(Path("reference.json").read_text())),"TT")
    for file in sorted(Path(".").glob("*.tcl")):
        folder = out/file.stem
        folder.mkdir()
        with (folder/"sta.log").open("w") as stream:
            subprocess.run([STA,"-no_init","-threads","1","-exit",file],stdout=stream,stderr=subprocess.STDOUT,check=True)
        print(file,(folder/"power.rpt").read_text(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["stage","run"])
    p.add_argument("args",type=Path,nargs="*")
    opt = p.parse_args()
    if opt.action=="stage":
        stage(*opt.args)
    else:
        run()

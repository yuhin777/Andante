"""Convert OpenSTA's scalar post-CTS SDF graph to indexed two-state gate arcs."""
import re
import gzip
import json
from collections import defaultdict
from functools import lru_cache
from graphlib import TopologicalSorter
from pathlib import Path

PI = ["load_key_i","read_i"]+[f"{src}_i[{b}]" for src in ("key","response") for b in range(128)]


def ns(s, choice):
    a,_,b = s.split(":")
    return int(round(100*float((a,b)[choice])))


@lru_cache(None)
def table(expr, pins):
    assert re.fullmatch(r"[() ~!*+&|A-E123]+",expr),expr
    expr=expr.replace("!","~").replace("*","&").replace("+","|")
    code = compile(expr,"<liberty>","eval")
    return sum((eval(code, {"__builtins__":{}},
        {k:x>>i&1 for i,k in enumerate(pins)})&1)<<x for x in range(1<<len(pins)))


def assemble(sdf,lib,choice=1):
    t=gzip.decompress(sdf.read_bytes()).decode()
    assert "(TIMESCALE 1ps)" in t and "(VOLTAGE 0.700::0.700)" in t
    edges={}
    for a,b,r,f in re.findall(r"\(INTERCONNECT (\S+) (\S+) \(([^)]+)\) \(([^)]+)\)\)",t):
        assert b not in edges
        edges[b] = (a,ns(f,choice),ns(r,choice))
    assert len(edges)==t.count("(INTERCONNECT ")
    kind={}
    paths={}
    logical={}
    graph={}
    ff={}
    clock={"clk":0}
    seen=0
    cpaths=0
    for cell in t.split('\n (CELL\n')[2:]:
        c,inst=re.search(r'\(CELLTYPE "(\w+)"\)\s+\(INSTANCE (\w+)\)',cell).groups()
        by_pin=defaultdict(list)
        outs=set()
        for cond,pin,out,r,f in re.findall(r"(?:\(COND ([^\n]+)\n\s*)?\(IOPATH (\w+) (\w+) \(([^)]+)\) \(([^)]+)\)\)",cell):
            by_pin[pin].append((cond,ns(f,choice),ns(r,choice)))
            outs.add(out)
            seen+=1
            cpaths+=bool(cond)
        out,=outs
        y=inst+"/"+out
        assert y not in kind
        kind[y]=c
        if out=="QN":
            assert c=="DFFHQNx1_ASAP7_75t_R"
            ff[y]=(edges[inst+"/D"][0], edges[inst+"/CLK"],by_pin["CLK"][0])
            continue
        assert out=="Y"
        pins=tuple(sorted(by_pin))
        assert len(pins)<=5
        truth=table(lib[c],pins)
        paths[y] = []
        graph[y] = []
        logical[y] = truth
        for p in pins:
            src,f,r = edges[inst+"/"+p]
            graph[y].append(src)
            conds=[(table(e,pins),a,b) for e,a,b in by_pin[p] if e]
            uncond=[(a,b) for e,a,b in by_pin[p] if not e]
            by_code=[]
            for code in range(1<<len(pins)):
                arrivals=[(a,b) for mask,a,b in conds if mask>>code&1] or uncond
                assert arrivals,(c,p,code)
                by_code.append(max(arc[truth>>code&1] for arc in arrivals))
            paths[y].append((src,f,r,*by_code))
    assert seen==t.count("(IOPATH ") and cpaths==t.count("(COND ")
    assert len(kind)==t.count("(CELLTYPE ")-1
    ordered=[]
    for y in TopologicalSorter(graph).static_order():
        if y not in graph:
            assert y in PI or y=="clk" or y in ff
            continue
        if any(p in clock for p in graph[y]):
            assert len(paths[y])==1 and (logical[y]==2 or y.startswith("clkload")),(y,kind[y],paths[y],logical[y])
            src,f,r,a,b=paths[y][0]
            clock[y]=clock[src]+r+b
        else:
            ordered.append(y)
    keys=PI+list(ff)+ordered
    assert len(keys)==len(set(keys))
    index={y:i for i,y in enumerate(keys)}
    assert len(index)+len(clock)==len(kind)+len(PI)+1
    outputs=[index[edges[p][0]] for p in [f"partial_o[{i}]" for i in range(26)]+["active_o"]]
    lines=[f"{len(index)} {len(ff)}"," ".join(map(str,outputs)),*PI]
    ck=[]
    for y,(d,(src,f,r),(_,a,b)) in ff.items():
        launch=clock[src]+r
        ck.append(launch)
        lines.append(f"{y} {index[d]} {launch+a} {launch+b}")
    for y in ordered:
        parts=[y,len(graph[y]),logical[y]]
        for src,*arcs in paths[y]:
            parts.extend([index[src],*arcs])
        lines.append(" ".join(map(str,parts)))
    stats=dict(cells=len(kind),clock=len(clock)-1,ff=len(ff),pins=len(index),
               interconnect=len(edges),arcs=seen,conditional=cpaths,
               clock_arrival_ps=[min(ck)/100,max(ck)/100])
    return "\n".join(lines)+"\n",stats


def loadlib(root):
    result={}
    for file in ("INVBUF","AO","OA","SIMPLE","SEQ"):
        for block in (root/(file+".lib")).read_text().split("\n  cell (")[1:]:
            f=re.findall(r'\bfunction : "([^"]+)";',block)
            if len(f)==1:
                result[block.split(")")[0]]=f[0]
    return result

"""Reconstruct the first sign-bit hazard at a D16 capture on the accepted graph."""
from collections import defaultdict
from pathlib import Path
import gzip
import itertools
import re
import json
import sys

def network(root):
    graph=gzip.decompress((root/"placed/direct_three.graph.gz").read_bytes()).decode()
    lines=graph.splitlines()
    n,nf=map(int,lines[0].split())
    names=[]
    gates=[]
    for line in lines[2:]:
        f=line.split()
        i=len(names)
        names.append(f[0])
        if i<258:
            gates.append(None)
        elif i<258+nf:
            gates.append(tuple(map(int,f[1:])))
        else:
            size,table=map(int,f[1:3])
            width=3+2**size
            arcs=[tuple(map(int,f[start:start+width])) for start in range(3,len(f),width)]
            gates.append((table,arcs))
    assert len(names)==n
    return names,nf,gates


def changed(old,final,edges):
    assert old^final==len(edges)%2
    return old,final,edges


def evaluate(table,arcs,w):
    switches=defaultdict(int)
    before=0
    for j,(src,down,up,*_) in enumerate(arcs):
        old,new,order=w[src]
        before|=old<<j
        tpin=[]
        for t in order:
            old^=1
            t+=up if old else down
            if tpin and t<=tpin[-1]:
                tpin.pop()
            else:
                tpin.append(t)
        for t in tpin:
            switches[t]^=1<<j
    previous=table>>before&1
    now=previous
    pulses=[]
    bits=before
    for t,changes in sorted(switches.items()):
        bits^=changes
        new=table>>bits&1
        if new==now:
            continue
        delay=max(arc[3+bits] for j,arc in enumerate(arcs) if changes>>j&1)
        if pulses and t<pulses[-1]:
            pulses.pop()
        else:
            pulses.append(t+max(1,delay))
        now=new
    return changed(previous,now,pulses)


def search(root):
    names,nf,gates=network(root)
    target=names.index("_11703_/Y")
    sink=names.index("_13351_/QN")
    assert gates[sink][0]==target
    spef=gzip.decompress((root.parent/"physical/mono/direct_three-mono/gr.spef.gz").read_bytes()).decode()
    marker=r"*D_NET d16\[0\].sum[12] "
    assert "*I _11703_:Y O" in spef.split(marker)[1].split("*END")[0]
    code=(root/"settled/csa.trace").read_text().splitlines()
    prev=[(0,0,[])]*len(gates)
    for t in range(133):
        load,read,k,q,z=code[t].split()
        payload=[int(load),int(read)]
        for word in (k,q):
            payload.extend(int(word,16)>>i&1 for i in range(128))
        for j in range(258,258+nf):
            payload.append(1 if not t else 1-prev[gates[j][0]][1])
        w=[]
        for i,b in enumerate(payload):
            old=prev[i][1] if t else b
            time=10000
            if 130<=i<258:
                time=120000-6000*(((i-130)*73+11)%128)//127
            elif i>=258:
                time=gates[i][1+b]
            w.append(changed(old,b,[time] if old!=b else []))
        for i in range(len(w),len(gates)):
            w.append(evaluate(*gates[i],w))
        if t>=6:
            old,now,transitions=w[target]
            a,b=[int(line.split()[4])&8191 for line in code[t+2:t+4]]
            assert old==a>>12 and now==b>>12
            if old==now and len(transitions)>=4:
                signed=lambda x:x-8192 if x&4096 else x
                return dict(profile="csa",stream=0,sample=t,old_q=code[t-1].split()[3],
                            new_q=q,k=k,previous_d16=signed(a),new_d16=signed(b),
                            signal=names[target],start=old,finish=now,
                            transitions_ps=[x/100 for x in transitions],
                            sink=names[sink],recorded_output_samples=[t+2,t+3])
        prev=w
    raise AssertionError("Missing witness")


if __name__=="__main__":
    print(json.dumps(search(Path(sys.argv[1])),indent=2))

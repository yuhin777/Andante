"""Directed, independent fixed-point oracle at the mapped D32 boundary."""
import argparse
from pathlib import Path

from activity import CASES,graph,power,read,require,save,sha


def integer(code):
    return (-1 if code&8 else 1)*(0,1,2,3,4,6,8,12)[code&7]


def rows():
    streams=[]
    for key in range(16):
        k=sum(key<<(4*i) for i in range(32))
        stream=[]
        for index in range(128):
            code=index%16
            mode=index//16
            lanes=[]
            for i in range(32):
                if mode==0:
                    q=code
                elif mode==1:
                    q=code^(8 if i%2 else 0)
                elif mode==2:
                    q=code^(8 if i>=16 else 0)
                elif mode==3:
                    q=code if i in (0,15,16,31) else 8
                elif mode==4:
                    q=7^(8 if code>>(i%4)&1 else 0)
                elif mode==5:
                    q=8 if i%4<3 else code
                elif mode==6:
                    q=(i+code)%16
                else:
                    q=(code+(i//4))%16
                lanes.append(q)
            q=sum(x<<(4*i) for i,x in enumerate(lanes))
            parts=[integer(x)*integer(key) for x in lanes]
            lo,hi=sum(parts[:16]),sum(parts[16:])
            stream.append((q,k,127,127,1,int(any(parts)),lo&8191,hi&8191))
        streams.append(stream)
    require(streams[7][7][6:]==(2304,2304) and streams[7][15][6:]==(5888,5888)
            and streams[7][23][5:]==(1,0,0) and streams[7][39][6:]==(2304,5888)
            and streams[15][8][5:]==(0,0,0),"endpoints, cancellation, signed zero")
    return streams


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","mapped","raw","out"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    lib=power.library(args.root/"20261214-v2-timing-closure/t3-andante-map-a/work")
    report=Path(str(args.mapped)+".reports")/"artifacts/reports"
    cases={}
    for mode,name in CASES.items():
        net=args.raw/(name+".v")
        digest=read(report/name/"local8/buffers.json")["netlist_sha256"]
        require(sha(net)==digest,"graph")
        sim=graph(net.read_text(),lib,mode)
        power.exercise(sim,rows(),mode in (24,25))
        cases[name]=dict(sha256=digest,checked_results=2048,broadcast_pairs=256)
        print("PASS",name,flush=True)
    save(args.out,cases)


if __name__=="__main__":
    main()

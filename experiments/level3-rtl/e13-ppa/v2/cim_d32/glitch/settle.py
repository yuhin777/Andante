"""Construct frozen single-key waveforms with all Q lanes held after read."""
import sys
import json
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"fused"))
import activity
from power import library,pack,ALL
sys.path.insert(0,str(HERE.parent/"reuse"))
from vectors import traces,batch,sweep,raw

MODES = {"held_mask":(2,15),"direct_three":(2,27),"quad_three":(3,26),"held_c12":(3,15)}
N = 16*586
PERIOD = 3333


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def streams(group):
    result=[]
    for q,k,lim,h,full in group:
        rows,stats,_,_=batch(q,k,lim,h,1,full)
        assert len(rows)==586 and stats["live"]==512
        order = iter(list(sweep(h,1))*4)
        query=0
        current=[0]*4
        for sl in range(4):
            result.append([])
        for x,y in rows:
            takes=y["read_o"]
            assert takes==x.get("issue_i",0)
            for sl in range(4):
                load = int(x.get("load_i",0) and x["leg_i"]==sl//2)
                if load:
                    current[sl] = x["payload_i"]>>(128*(sl%2)) & (2**128-1)
                z = ((y.get("partial_o",0)>>(26*sl)&(2**26-1))
                     | ((y.get("active_o",0)>>sl&1)<<26) | (y["valid_o"]<<27))
                result[-4+sl].append([load,takes,current[sl],query>>(128*sl)&(2**128-1),z])
            if takes:
                row,head = next(order)
                query = raw(q[64*row+head])
    assert len(result)==16
    return result


def packed(group):
    ans=[]
    for step in zip(*group):
        a,b,k,q,z=map(lambda t:pack(list(t)),zip(*step))
        v = dict(load_key_i=a[0], read_i=b[0])
        v.update({f"key_i[{i}]":k[i] for i in range(128)})
        v.update({f"response_i[{i}]":q[i] for i in range(128)})
        ans.append((v,z))
    return ans


def run(sim,waves):
    evaluate,pins,ff,loads,nr,ns=sim
    hist={k:[0,0] for k in pins}
    reg={y:ALL for y in ff}
    old=None
    live=0
    for x,z in waves:
        v=dict(x,**reg)
        evaluate(v)
        if z[27]:
            assert z[27]==ALL
            assert [v[f"partial_o[{i}]"] for i in range(26)]+[v["active_o"]]==z[:27]
            live+=16
        for k,h in hist.items():
            h[0]+=v[k].bit_count()
            if old is not None:
                h[1]+=(old[k]^v[k]).bit_count()
        old=v
        reg={y:ALL^v[d] for y,d in ff.items()}
    assert live==8192
    lines=['(SAIFILE','(SAIFVERSION "2.0")','(DIRECTION "backward")','(DESIGN )','(DIVIDER /)',
           '(TIMESCALE 1 ps)',f'(DURATION {N*PERIOD})','(INSTANCE dut','(NET']
    sub=[]
    for name,pin in pins.items():
        ones,tc=hist[name]
        val=f'(T0 {(N-ones)*PERIOD})(T1 {ones*PERIOD})(TX 0)(TC {tc})(IG 0)'
        if "/" in pin:
            inst,p=pin.split("/")
            sub.append(f"(INSTANCE {inst} (NET ({p} {val})))")
        else:
            lines.append(f"({pin} {val})")
    text="\n".join(lines+[")"]+sub+["))",""])
    return text,dict(pins=len(pins),live=live,cycles=N,tc=sum(h[1] for h in hist.values()),
                     primary_load_ff=loads)


def stage(root,dest):
    dest.mkdir()
    src=root/"20261215-v2-cim-macro/mat"
    lib=library(root/"20261214-v2-timing-closure/t3-andante-map-a/work")
    waves={}
    for shape,group in traces(root):
        st=streams(group)
        waves[shape]=packed(st)
        with (dest/(shape+".trace")).open("w") as f:
            for block in st:
                for a,b,k,q,z in block:
                    print(a,b,f"{k:032x}",f"{q:032x}",z,file=f)
    report={}
    for mode,(d,index) in MODES.items():
        source=src/f"dense{d}"
        net=source/(mode+".v")
        assert sha(net)==json.loads((source/"lock.json").read_bytes())[net.name]
        sim=activity.graph(net.read_text(),lib,index)
        for shape,stream in waves.items():
            label=mode+"_"+shape
            text,info=run(sim,stream)
            (dest/(label+".saif")).write_text(text)
            report[label]=dict(info,net=sha(net),saif=sha(dest/(label+".saif")))
            print(label,info["pins"],info["tc"],flush=True)
    (dest/"control.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    stage(*map(Path,sys.argv[1:]))

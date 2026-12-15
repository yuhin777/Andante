"""Reprice one-, two-, four-key scheduled gates with held-word SRAM events."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
import statistics

from ledger import Mat, RAW_FF, get

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"reuse"))
from vectors import traces, batch


def events(streams, m):
    h = Counter()
    active = changed = edges = read = 0
    for q,k,lim,H,full in streams:
        rows, counts, _, _ = batch(q,k,lim,H,m,full)
        assert counts["live"]==512 and len(rows)==586
        for t,(x,y) in enumerate(rows):
            a = x["response_i"]
            b = rows[min(len(rows)-1,t+1)][0]["response_i"]
            r, mask = y["read_o"], y["enable_o"]
            assert r or mask==0
            changed += (a^b).bit_count()
            read += r
            edges += 1
            for j in range(128):
                prev,curr = (a>>(4*j))&15,(b>>(4*j))&15
                enable = (mask>>j)&1
                assert enable or prev==curr
                active += enable
                h[prev,curr,("on" if enable else "skip" if r else "idle")] += 1
    n = 4*4*512
    assert read*4*m==n and sum(h.values())==edges*128
    return h,n,dict(changed=changed,union=active/(32*n),reads_per_d32=read*4/n)


def simulate(h,n,mat,points):
    off = {state:[r["total_fj"] for r in points if r["cfg"][4]==state]
           for state in ("skip","idle")}
    assert all(len(costs)==4 for costs in off.values())
    tails = []
    for r in points:
        _,_,q,old,state,cap = r["cfg"]
        if state=="on" and not cap:
            tails.append(r["total_fj"]-mat.dynamic(q,old))
    assert len(tails)==4
    # Keep the selected bank. Off lanes hold their last value, with local
    # precharge continuing on a masked lane, gated on a no-read cycle.
    cost = Counter()
    for (a,b,state),num in h.items():
        if state=="on":
            nominal = sum(c*.49 for j,c in enumerate(RAW_FF) if ((b & ~a)>>j)&1)
            cost["on"] += num*(mat.dynamic(b,a)-nominal+statistics.mean(tails))/n
        else:
            cost[state] += num*statistics.mean(off[state])/n
    return dict(cost, before_load_fj=sum(cost.values()), tail_samples_fj=tails)


def data(folder):
    return [json.loads(l) for l in (folder/"data.jsonl").read_text().splitlines()]


def main(root):
    e13 = root.parents[1]
    movement = get(root.parent/"reuse/movement-check.json")
    fused = get(root.parent/"integrated/check/comparison.json")["cases"]
    kept, first = data(root/"retention"),data(root/"mat")
    assert len(kept)==176 and len(first)==220
    status = defaultdict(list)
    for r in kept:
        mode,depth,q,a,st,cap=r["cfg"]
        status[f"{mode}_{depth}_{st}_{cap}"].append(r)
    health = {k:dict(valid=sum(x["valid"] for x in v),count=len(v),
                 latest_ps=max(x["settled_at_ps"] for x in v),
                 min_margin_v=min(x["margin_v"] for x in v)) for k,v in status.items()}
    audit = dict(get(root.parent/"reuse/audit-check.json")["power"])
    audit.update(get(root.parent/"integrated/check/audit.json")["power"])
    result = {}
    for shape, streams in traces(e13):
        cases = result[shape] = {}
        for m in (1,2,4):
            h,n,stats = events(streams,m)
            name = f"m{m}_local"
            base = movement[shape][name]
            assert stats["union"]==base["union"] and stats["reads_per_d32"]==base["read"]
            arms = {name:(base["gate"],base["response_external"],base["non_response_external"])}
            if m==1:
                for key,row in fused[shape].items():
                    a = (row["gate"],row["external_q"],row["other_external"])
                    if key==name:
                        assert max(abs(x-y) for x,y in zip(a,arms[name]))<1e-8
                    arms[key]=a
            for mode in ("raw6","raw"):
                # Single 128-row mat. No sector mux, banking or missing standby replicas.
                depth = 128
                rows = [r for r in kept if r["cfg"][:2]==[mode,depth] and not r["cfg"][-1]]
                assert len(rows)==12 and all(r["valid"] for r in rows)
                mat = Mat(first,mode,depth)
                front = simulate(h,n,mat,rows)
                for key,(gate,qcap,other) in arms.items():
                    pins = audit[key+"_"+shape]["inputs"]["response_i"]
                    assert pins["flips"] == stats["changed"]
                    assert abs(pins["pj"]*586/2048-qcap)<1e-8
                    total = gate+qcap+other+front["before_load_fj"]/1000
                    cases[key+"_"+mode] = dict(stats=stats, selected=front, gate_pj=gate,
                            q_receiver_pj=qcap, other_pins_pj=other, total_pj=total,
                            active_TD32_J=1/total)
    print(json.dumps(dict(retention=health,scheduled=result),indent=2,allow_nan=False))


if __name__=="__main__":
    main(Path(sys.argv[1]))

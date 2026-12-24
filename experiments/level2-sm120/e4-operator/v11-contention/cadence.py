"""Post-measurement check of the high-sharing scanner speedup."""

from collections import defaultdict
from pathlib import Path
from statistics import mean,median,stdev
import json
import sys

from design import check, groups, write
from audit import read


def change(x,y):
    return 100*(x/y-1)


def main(raw, data, out):
    out.mkdir(parents=True)
    bench=read(data/"bench.csv")
    by_mode={(r["case"],r["mode"]):r for r in bench}
    trials=defaultdict(dict)
    for r in read(data/"samples.csv"):
        trials[r["case"],r["mode"]][int(r["rep"])]=r
    comparisons,details,warp_rows=[],[],[]
    for r in bench:
        if r["mode"]!="I":
            continue
        case=r["case"]
        solo=trials[case,"I"]
        base_times=[int(t["i_ns"]) for t in solo.values()]
        base_delay=[float(t["mean_slip_ns"]) for t in solo.values()]
        for kind in ("I","IA","AI","joint","plus25","minus25"):
            q=by_mode[case,kind]
            runs=trials[case,kind]
            check(set(runs)==set(solo)==set(range(13)), "Wrong sample count")
            t=[int(z["i_ns"]) for z in runs.values()]
            stats={k:q[k] for k in ("case","profile","length","n_i","policy","fan","mode")}
            comparisons.append(dict(**stats,
                median_i_ns=median(t),min_i_ns=min(t),max_i_ns=max(t),
                cv_pct=100*stdev(t)/mean(t),median_delta_pct=change(median(t),median(base_times)),
                paired_faster=sum(int(runs[j]["i_ns"])<int(solo[j]["i_ns"]) for j in runs),
                all_below_solo=int(max(t)<min(base_times)),
                active_delta_pct=change(float(q["active_i_ns"]),float(r["active_i_ns"])),
                gate_delta_pct=change(float(q["i_gate_span_ns"]),float(r["i_gate_span_ns"])),
                mean_slip_ns=float(q["mean_slip_ns"]),
                slip_delta_pct=change(float(q["mean_slip_ns"]),median(base_delay)),
                clock_mhz=float(q["i_clock_mhz"]),
                clock_change_mhz=float(q["i_clock_mhz"])-float(r["i_clock_mhz"]),
                launch_wait_ns=float(q["i_wait_proxy_ns"]),late_fraction=float(q["late_fraction"]),
                active_overlap_ns=float(q["active_overlap_ns"])))
            if (r["n_i"],r["policy"],r["fan"])!=("64","green","128"):
                continue
            for rep in sorted(runs):
                u,v=runs[rep],solo[rep]
                details.append(dict(**stats,rep=rep,order=u["order"],solo_order=v["order"],
                    i_ns=u["i_ns"],solo_i_ns=v["i_ns"],change_pct=change(int(u["i_ns"]),int(v["i_ns"])),
                    i_gate_span_ns=u["i_gate_span_ns"],i_wait_proxy_ns=u["i_wait_proxy_ns"],
                    mean_slip_ns=u["mean_slip_ns"],max_slip_ns=u["max_slip_ns"],
                    late_fraction=u["late_fraction"],i_clock_mhz=u["i_clock_mhz"],
                    i_sm_count=u["i_sm_count"],overlap_ns=u["overlap_ns"]))
            vector=json.loads((raw/"time"/(case+"-"+kind+".json")).read_bytes())["warps"]
            for m,(x,g) in enumerate(zip(vector,groups(r["profile"],int(r["length"])),strict=True)):
                turns=2*g
                warp_rows.append(dict(**stats,rep=0,warp=m,sm=x[3],halves=turns,
                    intended_gate_ns=8*int(r["p"])*1000/2730,
                    average_gate_spacing_ns=(x[1]-x[0])/(turns-1),
                    cycles_per_half=x[8]/turns,mean_slip_ns=x[5]/turns,
                    peak_slip_ns=x[6],late_fraction=x[7]/turns))
    write(out/"contrasts.csv",comparisons)
    write(out/"rounds.csv",details)
    write(out/"warps.csv",warp_rows)
    print(len(comparisons),"mode comparisons",len(details),"trials",len(warp_rows),"warp records")


if __name__=="__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))

"""Read-energy, write-energy and settling summaries for a single Q bit column."""
from pathlib import Path
from statistics import mean
import json
import sys


def summarize(folder):
    rows = list(map(json.loads,(folder/"data.jsonl").read_text().splitlines()))
    kept = {r["name"]: r for r in rows if "error" not in r}
    assert len(kept)==len(rows)-sum("error" in r for r in rows)
    output={}
    stats={}
    def price(key):
        r=kept[key]
        assert r["valid"] and r["kw"]["full"] and r["kw"].get("cap",2)==2
        return r["without_load_fj"]
    for style in ("sa","full"):
        d=output[style]={}
        for op,verb in (("r","read"),("w","write")):
            d[verb]={pair:price(f"{style}-{op}{pair}") for pair in ("00","01","10","11")}
        d["skip"]={str(q):price(f"{style}-skip{q}") for q in (0,1)}
        for op in ("masked","idle"):
            d[op]=mean(price(f"{style}-{op}{q}") for q in (0,1))
        by_mode={}
        for key,names in (("read",["r00","r01","r10","r11"]),("skip",["skip0","skip1"]),
                          ("masked",["masked0","masked1"]),("idle",["idle0","idle1"]),
                          ("write",["w00","w01","w10","w11"])):
            points=[kept[f"{style}-{n}"] for n in names]
            def avg(f):
                return mean(f(r) for r in points)
            by_mode[key]=dict(device_fj=avg(lambda r:r["without_load_fj"]),
                              control_fj=avg(lambda r:r["source_fj"]),
                              combined_fj=avg(lambda r:r["without_load_fj"]+r["source_fj"]),
                              average_tail_nw=avg(lambda r:r["static_nw"]),
                              input_peak_ff={k:max(r["net_gate_ff"][k] for r in points)
                                             for k in points[0]["net_gate_ff"]},
                              input_mean_ff={k:avg(lambda r:r["net_gate_ff"][k])
                                             for k in points[0]["net_gate_ff"]})
        cnt=kept[style+"-r01"]["counts"]
        tx=sum(cnt.values())
        fin=sum(v*int(k.split("_")[-1]) for k,v in cnt.items())
        stats[style]=dict(events=by_mode,mos_per_column=tx,fins_per_column=fin,
                          codes=cnt,peripheral_mos=tx-768,peripheral_fins=fin-1024)
    if all(f"sa-load{cap}-{q}" in kept for cap in (5,8,11) for q in (0,1)):
        stats["load"]={cap:{("rise" if q else "fall"):
            {key:r[key] for key in ("t50_ps","t80_ps","t90_ps","slew_ps","without_load_fj",
                                    "total_fj","valid","initial_aperture","read_diff","static_nw")}
            for q in (0,1) for r in [kept["sa-"+(f"load{cap}-{q}" if cap!=2 else f"r{1-q}{q}")]]}
            for cap in (2,5,8,11)}
    stats["status"]=dict(n=len(rows),completed=len(kept),
                         incomplete=sorted(set(r["name"] for r in rows)-set(kept)),
                         invalid=[n for n,r in kept.items() if not r["valid"]],
                         errors=[r["name"] for r in rows if "error" in r])
    return output,stats


if __name__=="__main__":
    prices,summary=summarize(Path(sys.argv[1]))
    for dest,values in zip(sys.argv[2:],(prices,summary),strict=True):
        Path(dest).write_text(json.dumps(values,indent=2,sort_keys=True,allow_nan=False)+"\n")

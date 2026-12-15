"""Summarize paired-cycle return windows from nominal and sampled waveforms."""
import json
from pathlib import Path
from statistics import mean
import sys


def summaries(rows):
    archs=sorted(set(r["case"][0] for r in rows))
    out={}
    for arch in archs:
        selected=[r for r in rows if r["case"][0]==arch]
        assert {(r["case"][1],r["case"][2]) for r in selected}=={
            (m,q) for m in ("rr","flip","wr") for q in (0,1)}
        assert len(selected)==6
        passes=[r for r in selected if r["valid"]]
        reads=[x for r in passes for x in r["cycles"] if x["op"]=="r"]
        vals={"passing":len(passes),"failed":[r["tag"] for r in selected if not r["valid"]]}
        if reads:
            vals.update(t50_ps=max(x["t50_ps"] for x in reads),
                        t80_ps=max(x["t80_ps"] for x in reads),
                        slew_ps=max(x["slew_ps"] or 0 for x in reads),
                        min_diff_v=min(x["read_diff"] for x in reads),
                        min_hold_v=min(x["held"] for x in reads),
                        min_cell_v=min(x["store"] for x in reads),
                        min_recovery_v=min(x["recovery"] for x in reads),
                        min_output_v=min(x["level"] for x in reads),
                        min_other_v=min(x["disturb"] for x in reads))
        if len(passes)==6:
            second=[r["cycles"][1] for r in selected if r["case"][1] in ("rr","flip")]
            prices={str(x["old"])+str(x["bit"]):x["without_load_fj"] for x in second}
            assert len(prices)==4
            vals.update(second_read_fj=prices,uniform_fj=mean(prices.values()))
        out[arch]=vals
    return out


if __name__=="__main__":
    rows=list(map(json.loads,Path(sys.argv[1]).read_text().splitlines()))
    print(json.dumps(summaries(rows),indent=2,sort_keys=True,allow_nan=False))

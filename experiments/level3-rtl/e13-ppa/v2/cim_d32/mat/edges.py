"""Bound latch slew under simultaneous scalar load envelopes on all Q outputs."""
import sys
from pathlib import Path
import json
from statistics import mean

if __name__=="__main__":
    root = Path(sys.argv[1])
    rows = list(map(json.loads,(root/"edge/data.jsonl").read_text().splitlines()))
    assert len(rows)==64
    out = {}
    for cap in (0,7.2,8.85,10.1):
        batch = [x for x in rows if x["cfg"][-1]==cap]
        assert len(batch)==16 and {x["cfg"][2] for x in batch}==set(range(16))
        assert all(x["cfg"][2]+x["cfg"][3]==15 for x in batch)
        transitions = [v for x in batch for v in x["slew"]]
        assert len(transitions)==64
        item = dict(passing_920ps=sum(x["valid"] for x in batch),
                    latest_80_ps=max(x["settled_at_ps"] for x in batch),
                    latest_50_ps=max(v["t50_ps"] for v in transitions))
        for edge in (0,1):
            t = [v["slew_10_90_ps"] for v in transitions if v["rise"]==edge]
            assert len(t)==32
            item["rise_ps" if edge else "fall_ps"]=dict(low=min(t),high=max(t),mean=mean(t),
                                                        above_320ps=sum(x>320 for x in t))
        out[cap] = item
    print(json.dumps(out,indent=2,allow_nan=False))

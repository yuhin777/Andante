"""Check pulse ordering and weight read decoder energy by scorer transitions."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"workload"))
from interleave import sweep


def audit(root):
    addresses=[row*64+head for row,head in sweep(64,1)]
    def changes(a,b):
        return sum(bool((a^b)&k) for k in (3,12,112))
    counts=Counter(changes(a,b) for a,b in zip(addresses,addresses[1:]+addresses[:1]))
    assert counts=={1:64,2:32,3:32}
    result=dict(transitions=counts,excluded=[],stress=[],org={})
    for job,folder in (("b","final"),("c","extra"),("d","seeded"),("e","warm")):
        if job in ("d","e") and not (root/folder).is_dir():
            continue
        records=[json.loads(l) for l in (root/folder/"rows.jsonl").read_text().splitlines()]
        cases=json.loads((root/("ob4-d16-decode-1215"+job)/"cases.json").read_text())
        assert [r["cfg"] for r in records]==cases
        for r in records:
            c=r["cfg"]
            if "error" in r:
                result["excluded"].append([job,r["i"],c,r["error"][:120]])
                continue
            assert r["valid"] and r["other_max_v"]<.14
            arch=c["arch"]
            unit=2 if arch=="mirror" else 1
            op=c.get("op","read")
            pc,en,ph,pb=r["controls"]
            def on(x):
                return x["peak"]>.9 and x["width"]>35 and x["at"]>0
            assert all(on(x)==(op=="read" or (op=="write" and x==pc)) for x in (pc,en,ph,pb))
            for wl in r["active"]:
                assert on(wl)==(op!="idle")
                if op!="idle":
                    assert pc["at"]<wl["at"]<wl["at"]+wl["width"]<pc["at"]+pc["width"]
                if op=="read":
                    assert wl["at"]+wl["width"]<en["at"]<min(ph["at"],pb["at"])
                    assert max(x["at"]+x["width"] for x in (ph,pb))<en["at"]+en["width"]
            key=op if op!="read" else str(changes(c["old"],c["new"]))
            item=dict(job=job,index=r["i"],fj=unit*r["total_fj"],
                      far_wl_ps=[k["width"] for k in r["active"]],cfg=c)
            if c.get("warm") or c.get("corner","TT")!="TT":
                result["stress"].append(item)
                continue
            entry=result["org"].setdefault(arch,dict(devices=r["fets"]*unit,fins=r["fins"]*unit,samples={}))
            assert entry["devices"]==r["fets"]*unit
            entry["samples"].setdefault(key,[]).append(item)
    for a,entry in result["org"].items():
        # Use the same transition per class across all three geometries.
        choose=lambda k: next(v for v in entry["samples"][k] if v["cfg"]["old"]!=71)["fj"]
        entry["read_fj"]=sum(choose(str(n))*v/128 for n,v in counts.items())
        for op in ("idle","write"):
            entry[op+"_fj"]=choose(op)
        entry["repeat_delta_fj"]=[x["fj"]-choose("2") for x in entry["samples"]["2"][1:]]
        assert all(abs(v)<.1 for v in entry["repeat_delta_fj"])
        entry["idle_uW"]=entry["idle_fj"]*1000/3333
    assert len(result["org"])==3
    return result


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))

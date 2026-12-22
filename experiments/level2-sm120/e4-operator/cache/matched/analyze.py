"""Replay the matched historical diagnostics without per-client traffic attribution."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"op"))
from observe import LINKS, captures, check, read


def groups(path, digests, profile):
    rows = read(path/("counter.csv" if profile else "time.csv"))
    if profile:
        for r,c in zip(rows, captures(path), strict=True):
            r.update(c)
    data = defaultdict(list)
    for r in rows:
        case, phase = r["case"].split(".")
        name, mask = case.rsplit("_",1)
        mode = {(1,0):"I",(2,0):"A",(3,0):"joint",(3,3000000):"IA",(3,-3000000):"AI"}[
            int(r["mode"]), int(r["lag_ns"])]
        check(int(r["unique_sm"]) == (42 if mode in ("I","A") else 84),"SM split")
        for k in ("i","a"):
            r[k] = int(r[k+"_end"])-int(r[k+"_start"])
            if r[k]:
                val = r[k+"_digest"]
                check(digests.setdefault((case,k),val)==val,"work changed")
        r["overlap"] = max(0,min(int(r[k+"_end"]) for k in "ia")-max(int(r[k+"_start"]) for k in "ia"))
        check((r["overlap"]>0)==(mode=="joint"),"unexpected ordering")
        data[name,mask,phase,mode].append(r)
    check(len(data) == 140,"case count")
    grouped = {}
    for tag, part in data.items():
        check(sorted(int(r["rep"]) for r in part)==list(range(2 if profile else 21)),tag)
        t = {k:median(r[k] for r in part) for k in ("i","a","overlap")}
        if profile:
            for field in LINKS:
                t[field] = mean(r[field] for r in part)
                for r in part:
                    t[field+r["rep"]] = r[field]
            t["dram"] = t["dr"]+t["dw"]
            t["l2"] = t["lr"]+t["lw"]
        grouped[tag] = t
    return grouped


def analyze(root):
    digests = {}
    paths = [root/b/"job/artifacts/output" for b in ("5080","5090")]
    check((paths[0]/"inputs.sha256").read_bytes()==(paths[1]/"inputs.sha256").read_bytes(),"input mismatch")
    src = groups(paths[0],digests,True)
    times = [groups(p,digests,False) for p in paths]
    for a,b,c,m in sorted(src):
        if m!="joint":
            continue
        for order in ("IA","AI"):
            row = dict(profile=a, addresses=b, history=c, order=order)
            def pick(data):
                return [data[a,b,c,v] for v in ("I","A",order,"joint")]
            i,g,s,j = pick(src)
            for f in (*LINKS,"dram","l2","dr0","dr1"):
                total = i[f]+g[f]
                for name,val in (("solo",total), ("serial",s[f]), ("joint",j[f]),
                                 ("history",s[f]-total),("overlap",j[f]-s[f]),("excess",j[f]-total)):
                    row[f+"_"+name] = val
                    if name in ("history","overlap","excess"):
                        row[f+"_"+name+"_pct"] = 100*val/total if total else ""
            for data,board in zip([src,*times],["ncu","5080","5090"],strict=True):
                i,g,s,j = pick(data)
                for k,solo in (("i",i["i"]),("a",g["a"])):
                    row[board+"_"+k+"_ns"] = solo
                    row[board+"_"+k+"_serial"] = s[k]/solo
                    row[board+"_"+k+"_joint"] = j[k]/solo
                row[board+"_overlap_ns"] = j["overlap"]
            yield row


if __name__ == "__main__":
    out = list(analyze(Path(sys.argv[1])))
    w = csv.DictWriter(sys.stdout,fieldnames=out[0],lineterminator="\n")
    w.writeheader()
    w.writerows(out)

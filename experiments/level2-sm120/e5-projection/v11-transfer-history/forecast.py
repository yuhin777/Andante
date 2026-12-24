"""Historical transfer adapter. Only pilot and solo observations enter the engine."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import median
import subprocess

PHASES=("time","repeat")
STATES=("warm_pair","cold_pair","warm_common")
MODES=("joint","plus","minus")
HEADER="key,phase,setup,mode,model,lag_ns,solo_i,solo_a,pred_i,pred_a,pred_elapsed,il,al,id,ad,k_external_fraction,isolated_floor_i,isolated_floor_a,passes,residual"
HERE=Path(__file__).resolve().parent


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def write(p,rows):
    with p.open("x",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok,key):
    if not ok:
        raise ValueError(key)


def assemble(op,original,dest):
    raw=op/"5090-test-d/job/artifacts/output"
    tiles=load(op/"inputs/tiles.json")
    ports=load(op/"ports-5090.json")
    aux={r["profile"]:r for r in read(original/"jobs/v11-fit-1224-a/archive/artifacts/out/calibration.csv")}
    manifest={r["file"]:r for r in read(original/"maps/manifest.csv")}
    records=load(raw/"time-verified.json")
    keys={v["key"] for v in records}
    require(keys==set(load(op/"inputs/design.json")["test"]) and len(keys)==len(records)==17,"design")
    durations=defaultdict(dict)
    for phase in PHASES:
        dev=load(raw/(phase+"-device.json"))
        require(dev["sms"]==170 and "RTX 5090" in dev["gpu"],"target")
        with (raw/(phase+".csv")).open() as f:
            for r in csv.DictReader(f):
                if r["mode"] not in ("I","A"):
                    continue
                k=(r["key"],phase,r["setup"],r["mode"])
                j=int(r["rep"])
                t=int(r["i1"])-int(r["i0"]) if r["mode"]=="I" else int(r["a1"])-int(r["a0"])
                require(j not in durations[k] and t==int(r["elapsed"]) and t>0,k)
                durations[k][j]=t
    require(len(durations)==204,"solo coverage")
    jobs=[]
    table=[]
    expanded=[]
    for v in sorted(records,key=lambda a:a["key"]):
        key=v["key"]
        off,n,p=key.split("/")
        f=f"{p}-{n}-{off}.bin"
        path=original/"maps"/f
        m=manifest[f]
        require(sha(path)==m["sha256"] and m["ids_sha256"]==v["request"]["ids_sha256"]
                and json.loads(m["maps_sha256"])==v["request"]["maps_sha256"],key)
        require(not (off=="200000" and n in ("131072","262144")),"prior calibration overlap")
        q,k,w=(v[z] for z in ("q_bytes","k_bytes","id_write"))
        qc=4297 if q==18432*128 else 7741
        a=[aux[p][k] for k in ("read","write","writeback","cold_read")]
        obj=[[key,q,k,w,round(qc*1000/2730),ports["L2"],ports["DRAM"],*a]]
        payload=tiles[key]
        require(len(payload)==128 and sum(t[2] for t in payload)==q+k and
                w==v["logical"]["ids_bytes"] and w%512==0,"footprint")
        for clock,retire,total in payload:
            amount=total-q//128
            walk=round((clock-qc-118)*1000/2730)
            cooldown=round((retire-852-2*(w//512))*1000/2730)
            require(amount%1088==0 and min(walk,cooldown)>0,"tile")
            obj.append([amount,walk,cooldown])
        for phase in PHASES:
            for setup in STATES:
                def pair(mode):
                    t=durations[key,phase,setup,mode]
                    require(sorted(t)==list(range(-5,21)),key)
                    return tuple(median(t[i] for i in idx) for idx in (range(-5,0),range(21)))
                pi,si=pair("I")
                pa,sa=pair("A")
                plus=round(pi*.3)
                minus=round(-pa*.7)
                obj.append([phase,setup,si,sa,plus,minus])
                table.append(dict(key=key,phase=phase,setup=setup,q=q,k=k,id_write=w,solo_i=si,solo_a=sa,
                                  pilot_i=pi,pilot_a=pa,plus=plus,minus=minus,map_sha256=m["sha256"]))
        content="\n".join(" ".join(map(str,row)) for row in obj)+"\n"
        jobs.append((path,content))
        expanded.append(dict(file=f,text=content))
    write(dest/"solo.csv",table)
    (dest/"input.json").write_text(json.dumps(expanded,indent=2))
    return jobs


def main(args):
    dest=args.out
    dest.mkdir(exist_ok=False)
    jobs=assemble(args.op,args.original,dest)
    def run(job):
        path,body=job
        proc=subprocess.run([args.engine.resolve(),path,str(args.stride)],input=body,text=True,
                            capture_output=True)
        require(proc.returncode==0,(path.name,proc.stderr))
        out=list(csv.DictReader(io.StringIO(HEADER+"\n"+proc.stdout)))
        require(len(out)==54 and all(None not in r and None not in r.values() for r in out),"engine reply")
        print(path.name,"complete",flush=True)
        return out
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=[r for job in pool.map(run,jobs) for r in job]
    write(dest/"forecast.csv",rows)
    files=[args.engine,HERE/"history.cpp",HERE/"forecast.py",dest/"input.json",dest/"solo.csv",dest/"forecast.csv",
           args.original/"jobs/v11-fit-1224-a/archive/artifacts/out/calibration.csv",args.op/"ports-5090.json",
           args.op/"inputs/tiles.json",args.original/"maps/manifest.csv"]
    info=dict(stride=args.stride,workers=args.workers,sha256={p.name:sha(p) for p in files})
    (dest/"inputs.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("op","original","engine","out"):
        ap.add_argument(key,type=Path)
    ap.add_argument("--stride",type=int,default=128)
    ap.add_argument("--workers",type=int,default=2)
    main(ap.parse_args())

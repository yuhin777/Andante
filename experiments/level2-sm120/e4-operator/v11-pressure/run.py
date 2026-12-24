"""Solo first, bind predictions, then timed pairs on the same device. No profiler needed."""
import argparse
import csv
import json
import shutil
import subprocess
import random
import time
from pathlib import Path
from statistics import median
from metrics import digest,check,read,write,score,strong,groups

HERE=Path(__file__).resolve().parent
COLS=("case rep mode lag ib ie ab ae ifirst iend ispan isms imhz icheck "
      "afirst aend aspan asms amhz acheck").split()
UNIT=65536
DEVICES={84:(64,4073.638291335505,911.4752071876343,24),
         170:(96,6241.524,1669.707,48)}


def build(out):
    cuda=Path(shutil.which("nvcc")).resolve().parent.parent
    cmd=["nvcc","-arch=sm_120","-std=c++17","-O3","-Xptxas=-v",
         str(HERE/"pressure.cu"),"-L"+str(cuda/"lib64/stubs"),"-lcuda","-o",str(out/"drive")]
    (out/"build.json").write_text(json.dumps(cmd))
    with (out/"compile.log").open("w") as f:
        subprocess.run(cmd,stdout=f,stderr=f,check=True)


def device(out,sms):
    size,L,D,cut=DEVICES[sms]
    meta={}
    for c in (cut,0):
        s=subprocess.run([out/"drive",str(c),"check","-"],text=True,capture_output=True)
        meta[str(c)]=dict(stdout=s.stdout,stderr=s.stderr,code=s.returncode)
        (out/"probe.json").write_text(json.dumps(meta,indent=2))
        if s.returncode:
            if c:continue
            raise ValueError("SM probe failed")
        _,name,m,cap,_,_=s.stdout.strip().split(",")
        check(int(m)==sms and int(cap)==size*2**20 and
              ("5080" if sms==84 else "5090") in name,"unexpected device")
        return dict(sms=sms,name=name,cache_mib=size,l2=L,dram=D,cut=c,
                    policy="disjoint" if c else "shared_fallback")


def make_plan(dev):
    L,D=dev["l2"],dev["dram"]
    ni=DEVICES[dev["sms"]][3]
    bi=ni*4
    ba=(dev["sms"]-ni)*4
    targets=read(HERE/"targets.csv")
    extra=[]
    for r in targets:
        if int(r["target"]):
            # Unpaced versions test the hardware envelope. Do not count
            # these extrapolations as workload-representative matched points.
            for mode in ("fastA","fastBoth"):
                extra.append(dict(r,case=r["case"]+"_"+mode))
    for r in targets+extra:
        name=r["case"]
        kl,kd,al,ad=[float(r[k]) for k in ("kl","kd","al","ad")]
        fan=max(8,round(1/kd/8)*8)
        unique=max(1,min(16,round(16*ad*D/(al*L))))
        period_i=round(bi*UNIT/(kl*L))
        period_a=round(ba*UNIT/(al*L))
        si=round(1100000/period_i/(fan//8))*(fan//8)
        sa=round(1100000/period_a)
        if "fast" in name:
            period_a=0
        if "fastBoth" in name:
            period_i=0
        yield dict(**r,kind="challenge" if "fast" in name else "trace",
            bi=bi,si=si,fan=fan,pi=period_i,ba=ba,sa=sa,unique=unique,pa=period_a,
            ibytes=si*bi*UNIT,abytes=sa*ba*UNIT)


def schedule(plan,path,mode,reps,lags):
    lines=[]
    sequence=[]
    rng=random.Random({"solo":13071,"paired":33709,"profile":21819}[mode])
    ops={"solo":("I","A"),"paired":("IA","AI","joint","plus25","minus25"),
         "profile":("I","A","IA","joint")}[mode]
    for rep in range(-1,reps):
        group=[(r,op) for r in plan for op in ops]
        rng.shuffle(group)
        for r,op in group:
            name=r["case"]
            lag=lags.get((name,op),0)
            entry=[name,rep,op,lag]+[r[k] for k in "bi si fan pi ba sa unique pa".split()]
            lines.append(" ".join(map(str,entry)))
            sequence.append((name,rep,op,lag))
    path.write_text("\n".join(lines)+"\n")
    return sequence


def collect(root,dev,plan,mode,reps,lags):
    dest=root/(mode+".txt")
    spec=schedule(plan,dest,mode,reps,lags)
    with (root/(mode+".log")).open("x") as g:
        subprocess.run([root/"drive",str(dev["cut"]),mode,dest],check=True,stdout=g)
    return parse(root/(mode+".log"),dev,plan,spec)


def parse(path,dev,plan,spec):
    expected={r["case"]:r for r in plan}
    data=[]
    with path.open() as f:
        device_line=next(f)
        check(device_line.split(",")[1]==dev["name"],"device")
        for ref,row in zip(spec,csv.DictReader(f,fieldnames=COLS),strict=True):
            name=row["case"]
            r=expected[name]
            for k in COLS:
                if k not in ("case","mode"):
                    row[k]=float(row[k]) if 'mhz' in k else int(row[k])
            check(ref==(name,row['rep'],row['mode'],row['lag']),"measurement order")
            if row['rep']<0:continue
            ib,ie,ab,ae=(row[k] for k in ("ib","ie","ab","ae"))
            ov=max(0,min(row["iend"],row["aend"])-max(row["ifirst"],row["afirst"]))
            for arm,on in (("i",ie),("a",ae)):
                if on:
                    check(row[arm+'end']>row[arm+'first'] and row[arm+'sms']>0,"no work")
            check((row["mode"]!="IA" or ie<=ab) and (row["mode"]!="AI" or ae<=ib),"serial order")
            row.update(i_ns=ie-ib,a_ns=ae-ab,wall_ns=max(ie,ae)-(min(ib,ab) if ie and ae else max(ib,ab)),
                       overlap_ns=ov,actual_lag_ns=ab-ib if ie and ae else 0)
            data.append(row)
    return data


def hard(x,y,a,b,ni,na):
    # V11 max-min allocation in L2 units per source. Respect solo service floors.
    if x+a<=1 and y+b<=1:
        return 1.,1.
    di=x/ni
    dm=a/na
    cap=1/max(x/di+a/dm,y/di+b/dm)
    if di<=cap:return 1.,max(0.,min(1.,(1-x)/a,(1-y)/b))
    if dm<=cap:return max(0.,min(1.,(1-a)/x,(1-b)/y)),1.
    return cap/di,cap/dm


def predict(name,ti,ta,lag,r,L,D):
    il,al=float(r["ibytes"]),float(r["abytes"])
    idr,adr=il/int(r["fan"]),al*int(r["unique"])/16
    si,sa=max(0,-lag),max(0,lag)
    ideal=max(ti+si,ta+sa)
    di=max(ti,il/L,idr/D)
    da=max(ta,al/L,adr/D)
    x,y,a,b=il/L/di,idr/D/di,al/L/da,adr/D/da
    if name=="independent":
        return ti,ta,ideal
    f,g=hard(x,y,a,b,int(r["bi"]),int(r["ba"]))
    strength={"M5":0,"dual":.5,"strong":1,"l2only":.5,"dramonly":.5}[name]
    load=(x*a if name=="l2only" else y*b if name=="dramonly" else max(x*a,y*b))
    f,g=min(f,1/(1+strength*load)),min(g,1/(1+strength*load))
    begin=max(si,sa)
    joint=max(0,min((di+si-begin)/f if f else float('inf'),
                    (da+sa-begin)/g if g else float('inf')))
    i,a=di+(1-f)*joint,da+(1-g)*joint
    return i,a,max(i+si,a+sa)


def frozen(plan,dev,samples):
    obs=groups(samples,"case","mode")
    for r in plan:
        name=r["case"]
        ti=median(v["i_ns"] for v in obs[name,"I"])
        ta=median(v["a_ns"] for v in obs[name,"A"])
        il,al=r["ibytes"],r["abytes"]
        x,k,a,b=il/ti/dev['l2'],1/r['fan'],al/ta/dev['l2'],al*r['unique']/16/ta/dev['dram']
        s=int(strong(x,k,a,b))
        for mode,lag in (("joint",0),("plus25",int(ti*.25)),("minus25",-int(ta*.25))):
            for v in ("independent","M5","dual","l2only","dramonly","strong"):
                pi,pa,w=predict(v,ti,ta,lag,r,dev["l2"],dev["dram"])
                yield dict(case=name,mode=mode,variant=v,policy=dev["policy"],scan=r["kind"],
                    lag=lag,target=r["target"],strong=s,kl=x,kd=k,al=a,ad=b,
                    i_ref_ns=ti,a_ref_ns=ta,wall_ref_ns=max(ti+max(0,-lag),ta+max(0,lag)),
                    i_pred_ns=pi,a_pred_ns=pa,wall_pred_ns=w)


def run(out,sms,reps):
    out.mkdir(parents=True)
    build(out)
    dev=device(out,sms)
    (out/"device.json").write_text(json.dumps(dev))
    plan=list(make_plan(dev))
    write(out/"plan.csv",plan)
    solo=collect(out,dev,plan,"solo",reps,{})
    write(out/"solos.csv",solo)
    predictions=list(frozen(plan,dev,solo))
    write(out/"predictions.csv",predictions)
    lock={k:digest(out/k) for k in ["drive","device.json","plan.csv","solos.csv","predictions.csv"]}
    (out/"freeze.json").write_text(json.dumps(dict(time_ns=time.time_ns(),files=lock),indent=2))
    lags={(r['case'],r['mode']):r['lag'] for r in predictions}
    measured=collect(out,dev,plan,"paired",reps,lags)
    write(out/"pairs.csv",measured)
    for item,h in lock.items():check(digest(out/item)==h,"frozen input changed")
    evaluate(out,out)


def evaluate(path,dest):
    lock=json.loads((path/"freeze.json").read_text())["files"]
    for item,h in lock.items():check(digest(path/item)==h,item)
    p=read(path/"predictions.csv")
    s=read(path/"solos.csv")
    m=read(path/"pairs.csv")
    lookup=groups(m,"case","mode")
    for arm in ('i','a'):
        for _,v in groups([r for r in s+m if int(r[arm+"_ns"])],"case").items():
            check(len({r[arm+"check"] for r in v})==1,"checksum")
    for r in p:
        v=lookup[r["case"],r["mode"]]
        check(len(v)==len(lookup[r["case"],"IA"]) and v,"replication")
        for k in ('i_ns','a_ns','wall_ns','overlap_ns','ispan','aspan','isms','asms','actual_lag_ns'):
            r[k]=median(int(y[k]) for y in v)
    score(p,dest)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--sms",required=True,type=int,choices=[84,170])
    ap.add_argument("--reps",type=int,default=21)
    args=ap.parse_args()
    run(args.out.resolve(),args.sms,args.reps)

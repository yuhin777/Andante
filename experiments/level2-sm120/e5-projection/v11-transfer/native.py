"""Portable solo-conditioned native replay and post-freeze score."""
import argparse
import os
import shlex
import subprocess
import json
from pathlib import Path
from types import SimpleNamespace
from metrics import groups,read,write,digest,check,strong,score

ROOT=Path(__file__).resolve().parent
# Historical sustained link rates in bytes/ns, independent of target measurements.
DEVICES={84:(64,4073.638291335505,911.4752071876343),170:(96,6241.524,1669.707)}


def predict(args):
    from forecast import prepare,VARIANTS
    from real_predict import get_times
    solo=args.solo
    design=read(solo/'design.csv')
    sms=max(int(r["n_a"]) for r in design)
    size,l2,dram=DEVICES[sms]
    check(sms==args.sms,"wrong board")
    conf=groups(design,"case")
    check({int(r["n_a"]) for r in design if r["policy"]=="shared"}=={sms},"placement")
    check(all(int(r["n_a"])+int(r["n_i"])==sms for r in design if r["policy"]=="green"),"split")
    priors=get_times(solo/"solos.csv",{k[0]:v for k,v in conf.items()})
    dest=args.out
    dest.mkdir(parents=True,exist_ok=False)
    cmd=shlex.split(os.environ.get("CXX","g++"))+shlex.split(os.environ.get("CXXFLAGS",""))
    subprocess.run([*cmd,"-std=c++17","-O3","-Wall","-Wextra","-Werror",
        f"-DTRANSFER_MIB={size}",f"-DTRANSFER_SMS={sms}",ROOT/"proxy.cpp","-o",dest/"proxy"],check=True)
    files=read(solo/"solos.csv")
    check(len(files)==len(conf)*3,"solo coverage")
    prepare(SimpleNamespace(design=solo,solos=solo/"solos.csv",priors=ROOT,rates=[l2,dram],
        sms=sms,jobs=args.jobs,out=dest/"raw.csv",maps=args.maps,engine=dest/"proxy",variants=VARIANTS))
    predictions=read(dest/"raw.csv")
    lookup={(r["case"],r["mode"],r["variant"]):r for r in predictions}
    check(len(predictions)==len(lookup)==len(design)*len(VARIANTS),"coverage")
    rows=[]
    splits={(r["profile"],r["n_i"],r["fan"]) for r in design if r["policy"]=="green"}
    for p in predictions:
        c=p["case"]
        d=conf[c,][0]
        t=priors[c]
        i,a=lookup[c,"I","M5"],lookup[c,"A","M5"]
        kl=float(i["k_lr"])/t["I"]/l2
        kd=float(i["k_dr"])/float(i["k_lr"])
        al=(float(a["lr"])+float(a["lw"]))/t["A"]/l2
        ad=(float(a["dr"])+float(a["dw"]))/t["A"]/dram
        ok=(d["profile"],d["n_i"],d["fan"]) in splits
        rows.append(dict(**p,kl=kl,kd=kd,al=al,ad=ad,strong=int(strong(kl,kd,al,ad)),
                         target=int(d["fan"]=="128" and d["profile"] in ("kimi","mistral")),
                         service="partition" if ok else "linear_fallback"))
    write(dest/"predictions.csv",rows)
    (dest/"manifest.json").write_text(json.dumps(dict(sms=sms,l2=l2,dram=dram,cache=size,
        design=digest(solo/"design.csv"),solos=digest(solo/"solos.csv"),
        sources=digest(solo/"sources.json"),predictions=digest(dest/"predictions.csv")),indent=2))


def evaluate(args):
    b=read(args.bench)
    pp=read(args.pred/"predictions.csv")
    meta=json.loads((args.pred/"manifest.json").read_text())
    check(digest(args.pred/"predictions.csv")==meta["predictions"],"prediction hash")
    check(digest(args.solo/"solos.csv")==meta["solos"] and
          digest(args.solo/"design.csv")==meta["design"],"input hashes")
    rows={(r["case"],r["mode"]):r for r in b}
    check(len(rows)==len(b) and len(pp)==len(b)*7,"coverage")
    result=[]
    for p in pp:
        case,mode=p["case"],p["mode"]
        ctl=mode.startswith("control_")
        if mode.removeprefix("control_") not in ("joint","plus25","minus25"):
            continue
        r=rows[case,mode]
        lag=int(p["lag_ns"])
        check(float(r["lag_ns"])==lag, "commanded lag")
        ti=float(rows[case,"control_I" if ctl else "I"]["i_ns"])
        ta=float(rows[case,"A"]["a_ns"])
        ideal=max(ti+max(0,-lag),ta+max(0,lag))
        row=dict(case=case,mode=mode,policy=r["policy"],profile=r["profile"],n_i=r["n_i"],
             fan=r["fan"],scan="control" if ctl else "real",i_ref_ns=ti,a_ref_ns=ta,wall_ref_ns=ideal,
             i_ns=float(r["i_ns"]),a_ns=float(r["a_ns"]),wall_ns=float(r["elapsed_ns"]),
             strong=p["strong"],target=p["target"],service=p["service"])
        if p["variant"]=="M5":
            result.append(dict(**row,variant="independent",i_pred_ns=ti,a_pred_ns=ta,wall_pred_ns=ideal))
        result.append(dict(**row,variant=p["variant"],i_pred_ns=p["i_ns"],
                           a_pred_ns=p["a_ns"],wall_pred_ns=p["elapsed_ns"]))
    args.out.mkdir(parents=True,exist_ok=False)
    score(result,args.out)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="action",required=True)
    a=sub.add_parser("predict")
    a.add_argument("--maps",type=Path,required=True)
    a.add_argument("--jobs",type=int,default=6)
    a.add_argument("--sms",type=int,required=True,choices=list(DEVICES))
    b=sub.add_parser("score")
    b.add_argument("--bench",type=Path,required=True)
    b.add_argument("--pred",type=Path,required=True)
    for x in [a,b]:
        x.add_argument("--solo",type=Path,required=True)
        x.add_argument("--out",type=Path,required=True)
    opts=ap.parse_args()
    (predict if opts.action=="predict" else evaluate)(opts)

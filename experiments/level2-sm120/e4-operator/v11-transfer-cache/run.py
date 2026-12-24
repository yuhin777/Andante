"""Compile and collect timing-only cache probes in an empty directory."""
import argparse
import datetime
import gzip
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def run():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--expect",default="RTX")
    p.add_argument("--repeats",type=int,default=7)
    p.add_argument("--quick",action="store_true")
    args=p.parse_args()
    if args.repeats<3 or args.device<0:
        p.error("require at least three rounds and a nonnegative device ordinal")
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    for name in ("run.py","cache.cu"):
        shutil.copy(Path(__file__).with_name(name),root/name)
    commands=[["nvcc","--version"],
              ["nvcc","-O3","-std=c++17","-arch=sm_120","-Xptxas=-v","cache.cu","-o","cache"],
              ["./cache",str(args.device),args.expect,str(args.repeats),str(int(args.quick))]]
    record=dict(commands=commands,platform=platform.platform(),python=sys.version,
                start_utc=now(),repeats=args.repeats,quick=args.quick)
    for cmd,name in zip(commands,("compiler","build","runtime")):
        with (root/(name+".log")).open("wb") as log:
            if name=="runtime":
                record["timing_start_utc"]=now()
                with (root/"raw.csv").open("xb") as fp:
                    subprocess.run(cmd,cwd=root,stderr=log,stdout=fp,check=True)
                record["timing_end_utc"]=now()
            else:
                subprocess.run(cmd,cwd=root,stderr=log,stdout=log,check=True)
    with (root/"raw.csv").open("rb") as f,gzip.GzipFile(filename=str(root/"samples.csv.gz"),mode="xb",mtime=0) as dest:
        shutil.copyfileobj(f,dest)
    (root/"raw.csv").unlink()
    record["end_utc"]=now()
    record["sha256"]={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in root.iterdir() if f.is_file()}
    (root/"manifest.json").write_text(json.dumps(record,indent=2)+"\n")
    print((root/"runtime.log").read_text(),record["start_utc"],record["end_utc"])


if __name__=="__main__":
    run()

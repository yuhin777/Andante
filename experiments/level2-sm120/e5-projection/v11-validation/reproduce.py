"""Rebuild forecasts into a fresh directory. No GPU, profiler or network needed."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import shlex

from diagnose import PANELS
from score import read

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[3]


def invoke(*args):
    print(shlex.join([str(a) for a in args]),flush=True)
    subprocess.run(args,check=True)


def py(file,*args):
    invoke(sys.executable,"-B",HERE/file,*args)


def compile_one(src,engine):
    cxx=shlex.split(os.environ.get("CXX","c++"))
    flags=shlex.split(os.environ.get("CXXFLAGS",""))
    invoke(*cxx,*flags,"-std=c++17","-Wall","-Wextra","-Werror","-O3",
           "-I",HERE,src,"-o",engine)


def scanner(a,f,tmp,jobs,which):
    out=tmp/"scan"
    compile_one(HERE/"scan.cpp",out)
    def replay(source,dest,opts=(),engine=out):
        py("scan_predict.py","--engine",engine,"--sources",a/"scan"/source,
           "--out",f/dest,"--workers",jobs,*opts)
    if which=="scan":
        replay("design/sources.csv","freeze/prior.csv")
        for key in ("observed","profile"):
            replay("summary/"+key+"_sources.csv","diagnostic/"+key+".csv",("--diagnostic",))
    else:
        replay("extra-design/sources.csv","extra/prior.csv")
        compile_one(HERE/"scan_extra.cpp",tmp/"tree")
        replay("extra-design/sources.csv","extra/tree.csv",("--mode","M5"),tmp/"tree")


def native(a,f,tmp,maps,jobs,which):
    panel,sub=PANELS[which]
    src=tmp/panel
    src.mkdir()
    dest=f/sub
    dest.mkdir()
    design=a/"real"/("design" if which=="real" else which+"-design")
    if which=="real":
        for filename in ("real.cpp","real_predict.py"):
            shutil.copyfile(HERE/filename,src/filename)
    else:
        py("geometry.py","wide" if which=="wide" else "split",src)
    for filename in ("direction.cpp","direction.py"):
        shutil.copyfile(HERE/filename,src/filename)
    common=("--maps",maps,"--calibration",f/"freeze/calibration.csv",
            "--design",design,"--solos",a/"real"/panel/"solos.csv","--workers",jobs)
    compile_one(src/"real.cpp",src/"pair")
    pair=("--ports",f/"freeze/ports.csv","--engine",src/"pair")
    py(src/"real_predict.py",*common,*pair,"--out",dest/"predict.csv")
    compile_one(src/"direction.cpp",src/"condition")
    py(src/"direction.py",*common,"--engine",src/"condition","--out",dest/"direction.csv")
    py("boundary.py","stage",src,f/"freeze/solo-kernels.json")
    py(src/"admission.py",*common,*pair,"--models","M5","--out",dest/"raw-admission.csv")
    py("boundary.py","convert",dest/"raw-admission.csv",dest/"predict.csv",dest/"admission.csv")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurements",type=Path)
    p.add_argument("original",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("--panels",nargs="+",choices=["scan","extra",*PANELS],
                   default=["scan","extra",*PANELS])
    p.add_argument("--jobs",type=int,default=6)
    p.add_argument("--score-only",action="store_true")
    opt=p.parse_args()
    a,ref,f=[x.resolve() for x in (opt.measurements,opt.original,opt.destination)]
    maps=ref.with_name("20261224-v11")/"maps"
    f.mkdir(parents=True,exist_ok=False)
    for sub in ("build","freeze","diagnostic","extra"):
        (f/sub).mkdir()
    for file in ("calibration.csv","ports.csv","solo-kernels.json"):
        shutil.copyfile(ref/"freeze"/file,f/"freeze"/file)
    for panel in opt.panels:
        if opt.score_only:
            files={"scan":["freeze/prior.csv","diagnostic/observed.csv","diagnostic/profile.csv"],
                   "extra":["extra/prior.csv","extra/tree.csv"]}
            if panel in PANELS:
                files[panel]=[PANELS[panel][1]+"/"+s+".csv" for s in
                              ("predict","direction","admission")]
            for path in files[panel]:
                (f/path).parent.mkdir(exist_ok=True)
                shutil.copyfile(ref/path,f/path)
        elif panel in PANELS:
            native(a,f,f/"build",maps,str(opt.jobs),panel)
        else:
            scanner(a,f,f/"build",str(opt.jobs),panel)
        py("score.py","--measurements",a,"--forecasts",f,"--panels",panel)
        if panel in PANELS:
            py("diagnose.py",a,f,panel)

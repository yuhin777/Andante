"""Two separate acquisition processes, with a mandatory forecast file between them."""

import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from design import check,sha
from freeze import doc,require

root=Path(__file__).resolve().parent


def run(phase,out,reps,solo,cut,predictions,expect_sms,shared_only):
    paths=[x.resolve() if x else None for x in (out,solo,cut,predictions)]
    out,solo,cut,predictions=paths
    os.chdir(root)
    check(__debug__,"Python optimization disables validation")
    files=doc(root/"manifest.json")
    for rel,digest in files.items():
        check(sha(root/rel)==digest,f"Package file mismatch {rel}")
    if phase=="joint":
        check(all((solo,cut,predictions)),"Specify --solo, --cut and --predictions")
        require(solo,predictions,cut)
        check(sha(root/"manifest.json")==sha(solo/"manifest.json"),"Package changed")
        reps=doc(solo/"device.json")["reps"]
    else:
        check(not any((solo,cut,predictions)),"Solo cannot read a forecast")
        check(reps in (5,21),"Use five development or 21 formal repeats")
    out.mkdir(parents=True)
    cfg=dict(phase=phase,reps=reps,expect_sms=expect_sms,shared_only=shared_only,
             solo=str(solo) if solo else None,started=datetime.now(timezone.utc).isoformat())
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    for f in ("manifest.json","sources.json"):
        shutil.copyfile(root/f,out/f)
    if cut:
        shutil.copyfile(cut,out/"cut.json")
    rc=1
    try:
        home=Path(shutil.which("nvcc")).resolve().parents[1]
        flag=f"-L{home/'lib64/stubs'}"
        cmd=["nvcc","-std=c++17","-O3","--shared","-Xcompiler","-fPIC","-arch=sm_120"]
        with (out/"build.log").open("w") as log:
            def compile_part(args):
                return subprocess.run(cmd+args,stdout=log,stderr=subprocess.STDOUT)
            subprocess.run(["nvcc","--version"],check=True,stdout=log)
            compile_part(["-DPROBE_ONLY","green.cu","-o",out/"probe.so"]).check_returncode()
            if not shared_only:
                compile_part([flag,"green.cu","-lcuda","-o",out/"green.so"])
            for n in (8,64):
                compile_part([f"-DGRID={n}","-Xptxas=-v","reader.cu","-o",
                              out/f"reader{n}.so"]).check_returncode()
        with (out/"gpu.txt").open("w") as log:
            subprocess.run(["nvidia-smi"],stdout=log,check=True)
        subprocess.run([sys.executable,"-B","-u","measure.py",out],check=True)
        if cut:
            require(solo,predictions,cut)
        rc=0
    finally:
        (out/"finished.utc").write_text(datetime.now(timezone.utc).isoformat()+"\n")
        (out/"exit").write_text(str(rc)+"\n")
        ledger={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
        (out/"files.json").write_text(json.dumps(ledger,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("solo","joint"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reps",type=int,default=21)
    for field in ("solo","cut","predictions"):
        p.add_argument("--"+field,type=Path)
    p.add_argument("--expect-sms",type=int,choices=(84,170))
    p.add_argument("--shared-only",action="store_true")
    run(**vars(p.parse_args()))

"""Isolated D32 post-read reductions with unchanged synchronous result latency."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DIGITAL = HERE.parent/"digital"
sys.path.insert(0,str(DIGITAL))
import held
from screen import read,require,save,sha

CASES = {15:"held_mask",20:"quad",21:"direct",22:"quad_late",23:"direct_late",
         24:"quad_pp",25:"direct_pp",26:"quad_three",27:"direct_three"}


def runner():
    s = held.runner()
    for a,b in ((repr(tuple(held.CASES.values())),repr(tuple(CASES.values()))),
                (repr(tuple(held.CASES)),repr(tuple(CASES))),
                ('sources=["d32.sv"]','sources=["d32.sv" if mode==15 else "fused.sv"]'),
                ('(224,130,27,64) if mode in (4,13) else (128,130,27,32 if mode in (6,15,19) else 1)',
                 '(224,130,27,64) if mode in (24,25) else (128,130,27,32)')):
        s = held.once(s,a,b)
    return s


def stage(results,out):
    held.stage(results,out)
    shutil.copyfile(HERE/"fused.sv",out/"design/fused.sv")
    shutil.copyfile(HERE/"experiment.py",out/"experiment.py")
    (out/"fused_run.py").write_text(runner())
    job = read(out/"job.json")
    job.update(schema="D32-fused-v1",modes=list(CASES.values()),cases=list(CASES),
               files={str(f.relative_to(out)):sha(f) for f in sorted(out.rglob("*"))
                      if f.is_file() and f.name!="job.json"})
    save(out/"job.json",job)
    print("Final fused cases",CASES)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    stage(args.results,args.out)

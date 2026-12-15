"""Stage compact post-CTS waveform jobs, then run them in the reserved environment."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile

MODELS={"nominal":(60,100),"aligned":(0,100),"spread":(180,100),
        "strong":(60,150),"weak":(60,50)}
MODES=("direct_three","quad_three","held_mask","held_c12")
SHAPES=("csa","dots3")


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def stage(root,dest):
    dest.mkdir()
    for name in ("run.py","wave.cpp"):
        shutil.copyfile(Path(__file__).resolve().parent/name,dest/name)
    for shape in SHAPES:
        f=shape+".trace"
        with gzip.GzipFile(dest/(f+".gz"),"wb",mtime=0) as z:
            z.write((root/"settled"/f).read_bytes())
    for mode in MODES:
        f=mode+".graph.gz"
        shutil.copyfile(root/"placed"/f,dest/f)
    (dest/"lock.json").write_text(json.dumps({p.name:sha(p) for p in dest.iterdir()},sort_keys=True))


def solve(task):
    mode,shape,model=task
    label=mode+"_"+shape+"_"+model
    output=Path(label+".csv")
    cmd=["./wave",mode+".graph",shape+".trace",output,*map(str,MODELS[model])]
    ret=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    assert ret.returncode==0 and ret.stdout=="8192 live\n",(label,ret.returncode,ret.stdout)
    with gzip.GzipFile(Path("raw")/(label+".csv.gz"),"wb",mtime=0) as z:
        z.write(output.read_bytes())
    print(label,sha(output),flush=True)


def run(cpu):
    for d in ("raw","reports"):
        Path(d).mkdir()
    assert all(sha(Path(k))==v for k,v in json.loads(Path("lock.json").read_bytes()).items())
    for p in Path(".").glob("*.gz"):
        p.with_suffix("").write_bytes(gzip.decompress(p.read_bytes()))
    Path("reports/compiler.log").write_bytes(subprocess.check_output(["g++","--version"]))
    subprocess.run(["g++","-std=c++17","-O3","-Wall","-Wextra","wave.cpp","-o","wave"],check=True)
    shutil.copyfile("lock.json","reports/lock.json")
    jobs=[(m,w,s) for s in MODELS for w in SHAPES for m in MODES]
    with ThreadPoolExecutor(cpu) as pool:
        list(pool.map(solve,jobs))
    with tarfile.open("reports/activity.tar","x") as tar:
        for p in sorted(Path("raw").glob("*.csv.gz")):
            tar.add(p,arcname=p.name)


if __name__=="__main__":
    if len(sys.argv)==3:
        stage(*map(Path,sys.argv[1:]))
    else:
        run(int(sys.argv[1]))

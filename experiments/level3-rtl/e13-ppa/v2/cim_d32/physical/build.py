"""Pack and price a synchronous D32 receiver after placement and CTS."""
from pathlib import Path
import hashlib
import json
import os
import sys
import shutil
import gzip
import subprocess
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
MODES = ("direct_three","quad_three","held_mask","held_c12")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stage(src, dest, styles, modes):
    dest.mkdir()
    for f in (HERE/"build.py", HERE/"floor.tcl", src/"dense3/technology.py", src/"dense3/reference.json"):
        shutil.copyfile(f,dest/f.name)
    for name in modes:
        assert name in MODES
        f, = [k for k in src.glob("dense?/"+name+".v")]
        with gzip.open(dest/(name+".v.gz"),"wb") as s:
            s.write(f.read_bytes())
    (dest/"cases").write_text(json.dumps([(a,b) for a in modes for b in styles]))
    (dest/"lock.json").write_text(json.dumps({p.name:sha(p) for p in dest.iterdir()}))


def solve(pair):
    from technology import STA
    a,b = pair
    p = Path("raw")/(a+"-"+b)
    p.mkdir()
    with (p/"openroad.log").open("w") as log:
        ret = subprocess.run([STA.with_name("openroad"),"-threads","1","-no_init","-exit","floor.tcl"],
                             stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,ARCH=a,STYLE=b))
    text = (p/"openroad.log").read_text()
    ok = ret.returncode == 0 and "FINISHED" in text
    print(pair,ok,text[-520:],flush=True)
    if ok:
        for name in ("placed.v","placed.def","placed.sdf","gr.spef"):
            src = p/name
            if name=="placed.def" or (b!="mono" and name=="placed.sdf"):
                # Keep digital connectivity, wire parasitics and the mono SDF.
                src.unlink()
                continue
            with gzip.open(str(src)+".gz","wb",compresslevel=4) as stream:
                stream.write(src.read_bytes())
            src.unlink()
    return ok


def run(n):
    from technology import audit, same_technology
    p = Path("raw")
    p.mkdir()
    work = Path("work")
    work.mkdir()
    assert all(sha(Path(k))==v for k,v in json.loads(Path("lock.json").read_bytes()).items())
    shutil.copy("lock.json",p)
    assert same_technology(audit(p,work),json.loads(Path("reference.json").read_bytes()))
    for f in Path(".").glob("*.v.gz"):
        f.with_suffix("").write_bytes(gzip.decompress(f.read_bytes()))
    with ThreadPoolExecutor(n) as pool:
        if not all(list(pool.map(solve,json.loads(Path("cases").read_bytes())))):
            (p/"failed").touch()


if __name__=="__main__":
    if len(sys.argv)==2:
        run(int(sys.argv[1]))
    else:
        stage(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3].split(","),sys.argv[4:] or MODES)

"""Repeat selected RCX layouts under both receiver timing assumptions."""
from pathlib import Path
import gzip
import sys
import subprocess
import tarfile
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from rcx import stage,generate,replay,power,sha,SHAPES,WAVES,HERE


def setup(root,dest,variants):
    stage(root,dest,variants,True)
    if not variants:
        # Only the two D16 bus designs use generated-name escaping.
        for p in dest.glob("held*"):
            p.unlink()
        (dest/"labels.json").write_text(json.dumps(["direct_three-mono","quad_three-mono"]))
    shutil.copy(HERE/"paired.py",dest)
    (dest/"lock.json").write_text(json.dumps({p.name:sha(p) for p in dest.iterdir() if p.name!="lock.json"}))


def run(n):
    from technology import audit,same_technology
    assert all(sha(Path(k))==v for k,v in json.loads(Path("lock.json").read_bytes()).items())
    for d in ("work","reports"):
        Path(d).mkdir()
    for p in Path(".").glob("*.gz"):
        p.with_suffix("").write_bytes(gzip.decompress(p.read_bytes()))
    subprocess.run(["g++","-std=c++17","-O3","-Wall","-Wextra","wave.cpp","-o","wave"],check=True)
    labels=json.loads(Path("labels.json").read_bytes())
    for l in labels:
        for ext in (".times",".slew"):
            Path(l+ext).rename(l+ext+".save")
    with ThreadPoolExecutor(n) as pool:
        for phase,waves in (("fixed",("placed",*WAVES)),("loaded",("placed","nominal","strong","weak"))):
            raw=Path("raw")
            raw.mkdir()
            if phase=="fixed":
                assert same_technology(audit(raw,Path("work")),json.loads(Path("reference.json").read_bytes()))
            else:
                for l in labels:
                    for ext in (".times",".slew"):
                        Path(l+ext+".save").rename(l+ext)
            shutil.copy("lock.json",raw)
            list(pool.map(generate,labels))
            cases=list(pool.map(replay,[(m,w,p) for m in labels for w in SHAPES for p in waves]))
            assert all(list(pool.map(power,cases)))
            for f in raw.glob("*/cells.rpt"):
                if "-nominal-" not in f.parent.name:
                    f.unlink()
            raw.rename(phase)
    with tarfile.open("reports/paired.tgz","w:gz") as t:
        for phase in ("fixed","loaded"):
            t.add(phase)


if __name__=="__main__":
    if len(sys.argv)==2:
        run(int(sys.argv[1]))
    else:
        setup(Path(sys.argv[1]),Path(sys.argv[2]),"variants" in sys.argv[3:])

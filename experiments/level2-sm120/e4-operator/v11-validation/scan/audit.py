"""Recheck remote records and reconstruct scanner tables locally."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def equal(a,b):
    def data(p):
        if p.suffix==".gz":
            with gzip.open(p,"rb") as f:
                return f.read()
        return p.read_bytes()
    if data(a)!=data(b):
        raise ValueError((str(a),str(b)))


def command(*args):
    subprocess.run([sys.executable,"-B",*map(str,args)],check=True)


def verify(root,panel,run):
    config={"smoke":("smoke-design","smoke"),"test":("design","summary"),
            "extra":("extra-design","extra-summary")}
    design,summary=(root/p for p in config[panel])
    job=root/run
    meta=json.loads((job/"run.json").read_text())
    if meta["state"]!="succeeded" or meta["archive"]["status"]!="verified":
        raise ValueError("failed or unverified remote capture")
    for group,folder in (("files","artifacts"),("logs","logs")):
        for name,info in meta["archive"][group].items():
            path=job/folder/name
            if hashlib.sha256(path.read_bytes()).hexdigest()!=info["sha256"]:
                raise ValueError(str(path))
    raw=job/"artifacts/output"
    src=Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        temp=Path(tmp)
        bench=src
        if panel=="extra":
            bench=temp/"extra-source"
            command(src/"extra.py",bench)
        # The same original design.py serves the developer run and test.
        label="smoke" if panel=="smoke" else "test"
        command(bench/"design.py",label,temp/"design")
        for name in ("scan.cu","run.sh","design.py"):
            equal(raw/name,bench/name)
        for name in ("cases.csv","sources.csv","launch.txt"):
            equal(raw/"design"/name,design/name)
            equal(temp/"design"/name,design/name)
        out=temp/"summary"
        command(bench/"reduce.py",raw,out)
        command(src/"gates.py",design,out)
        for file in out.iterdir():
            equal(file,summary/file.name)
        if panel!="smoke":
            for name in ("scan.csv","observed_sources.csv","profile_sources.csv"):
                equal(out/name,job/"artifacts/brief"/name)
    print(run,"managed hashes, sources, generated design, range counters and timing tables agree")


if __name__=="__main__":
    verify(Path(sys.argv[1]),sys.argv[2],sys.argv[3])

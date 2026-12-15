"""Check immutable jobs, re-create decks, and integrate retained waveforms locally."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile


def sha(b):
    return hashlib.sha256(b).hexdigest()


def verify(root, key, label, count):
    src = root/("ob4-cim-"+key)
    folder = root/label
    bundle = src.with_suffix(".reports")
    job = json.loads((bundle/"run.json").read_bytes())
    assert job["state"]=="succeeded"
    assert job["environment"]["image_id"]=="sha256:e4e71714221bbabba09242c03d3c093af07f6231d4a76de17ecc6408061c6802"
    manifest = json.loads((bundle/"artifact-manifest.json").read_bytes())
    assert manifest["status"]=="verified"
    for name,spec in manifest["files"].items():
        p = bundle/"artifacts"/name
        assert sha(p.read_bytes())==spec["sha256"]
        with tarfile.open(p) as tar:
            for member in tar:
                if member.isfile():
                    assert (folder/member.name).read_bytes()==tar.extractfile(member).read()
    for line in (folder/"input.sha256").read_text().splitlines():
        h,k = line.split()
        assert sha((src/k).read_bytes())==h
    assert sha((src/"env.tgz").read_bytes())=="238db53eb4d02a0e30612e0970aa69f751c78cc1831ed45b5a757e599c6a2abc"
    os.chdir(src)
    sys.path.insert(0,str(src))
    for name in ("cards","lane","sweep","retention"):
        sys.modules.pop(name,None)
    if label=="mat":
        from lane import deck
        from sweep import measure
    else:
        from retention import emit
    rows = list(map(json.loads,(folder/"data.jsonl").read_text().splitlines()))
    assert len(rows)==len(set(r["key"] for r in rows))==count
    replay = 0
    for row in rows:
        cfg = row["cfg"]
        d = folder/row["key"]
        text = (deck(**cfg) if label=="mat" else emit(*cfg)[0]).replace(str(src),"/work")
        assert sha(text.encode())==row["sha256"]
        if (d/"sample").is_file():
            assert (d/"deck.sp").read_text()==text
            replay += 1
            if label=="mat":
                for k,v in measure(d,**cfg).items():
                    assert row[k]==v
            else:
                with (d/"sample").open() as f:
                    w = dict(zip(next(f).split(),zip(*[list(map(float,l.split())) for l in f])))
                for k,energy in row["rail_fj"].items():
                    i = w["i(v"+k+")"]
                    t = w["time"]
                    calc = -.35e15*sum((x-y)*(a+b) for x,y,a,b in zip(t[1:],t,i[1:],i))
                    assert abs(calc-energy)<1e-7
    sys.path.pop(0)
    os.chdir(root)
    return dict(n=count,passed=sum(r["valid"] for r in rows),replayed=replay)


if __name__=="__main__":
    root = Path(sys.argv[1]).resolve()
    jobs = (("mat-1215a","mat",220),("hold-1215a","retention",176),("edge-1215b","edge",64))
    print(json.dumps({k:verify(root,k,l,n) for k,l,n in jobs},indent=2))

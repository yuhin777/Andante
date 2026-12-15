"""Reconstruct staged decks and re-integrate retained waveforms from verified jobs."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import sys
import tarfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def within(src):
    old=Path.cwd()
    prior=sys.path[:]
    os.chdir(src)
    sys.path.insert(0,str(src))
    for k in ("column","measure","cards","suite","chain","replay"):
        sys.modules.pop(k,None)
    try:
        yield
    finally:
        os.chdir(old)
        sys.path[:]=prior


def check(root, suffix, label):
    stage=root/f"ob4-d16-col-1215{suffix}"
    bundle=stage.with_suffix(".reports")
    raw=root/label
    job=json.loads((bundle/"run.json").read_bytes())
    assert job["state"]=="succeeded"
    assert job["environment"]["image_id"]=="sha256:e4e71714221bbabba09242c03d3c093af07f6231d4a76de17ecc6408061c6802"
    manifest=json.loads((bundle/"artifact-manifest.json").read_bytes())
    assert manifest["status"]=="verified"
    for name,info in manifest["files"].items():
        file=bundle/"artifacts"/name
        assert sha(file.read_bytes())==info["sha256"]
        with tarfile.open(file) as src:
            for obj in src:
                if obj.isfile():
                    assert (raw/obj.name).read_bytes()==src.extractfile(obj).read()
    for line in (raw/"input.sha256").read_text().splitlines():
        h,k=line.split()
        assert sha((stage/k).read_bytes())==h
    assert sha((stage/"env.tgz").read_bytes())=="238db53eb4d02a0e30612e0970aa69f751c78cc1831ed45b5a757e599c6a2abc"
    rows=list(map(json.loads,(raw/"data.jsonl").read_text().splitlines()))
    assert rows
    rebuilt=wave=valid=errors=0
    with within(stage):
        from column import deck
        if suffix=="e":
            from chain import build,score
            import replay
            controls=json.loads(Path("controls.json").read_bytes())
            decoder=root.parent/"decoder"
            pilot=decoder/"ob4-d16-decode-1215b.reports"
            meta=json.loads((pilot/"artifact-manifest.json").read_bytes())
            assert meta["status"]=="verified"
            tarball=pilot/"artifacts/reports/decode.tgz"
            assert sha(tarball.read_bytes())==meta["files"]["reports/decode.tgz"]["sha256"]
            with tarfile.open(tarball) as raw_traces:
                for i in range(3):
                    short=decoder/"interim"/str(i)/"short"
                    assert raw_traces.extractfile(f"./{i}/short").read()==short.read_bytes()
            regenerated={"reference":replay.reference()}
            regenerated.update(replay.build(decoder/"interim",root/"select.json"))
            assert controls==json.loads(json.dumps(regenerated))
        else:
            from measure import measure
        for r in rows:
            if suffix=="e":
                s=build(controls,r["case"],r["solver"],r["step"])
                path=raw/(r["tag"]+"-"+str(r["attempt"]))
            else:
                s,pins,counts=deck(**r["kw"])
                assert {"_".join(map(str,k)):v for k,v in counts.items()}==r["counts"]
                path=raw/(r["name"]+(f'-a{r["attempt"]}' if "attempt" in r else ""))
            s=s.replace(str(stage),"/work")
            assert sha(s.encode())==r["sha"]
            rebuilt+=1
            if "error" in r:
                errors+=1
                assert "Timestep too small" in r["error"]
                continue
            if (path/"sample.gz").is_file():
                assert (path/"deck.sp").read_text()==s
                wave+=1
                if suffix=="e":
                    assert score(path/"sample.gz",r["case"])==r["cycles"]
                else:
                    result=measure(path/"sample.gz",r["kw"],pins)
                    if suffix=="a":
                        r.update(result)
                    else:
                        assert all(r[k]==v for k,v in result.items())
            valid+=r["valid"]
    return dict(rebuilt=rebuilt,retained=wave,valid=valid,numerical_failures=errors)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    labels={"a":"pilot","b":"pilotb","c":"matrix","e":"chain"}
    print(json.dumps({k:check(root,k,labels[k]) for k in sys.argv[2]},indent=2))

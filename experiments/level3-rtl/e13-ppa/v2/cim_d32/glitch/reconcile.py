"""Audit physical switching deltas against every delayed output's independent load."""
from pathlib import Path
import json
import sys
import tarfile
from charge import load,pins,wire_cost,sha,SHAPES,MODES
from prepare import counts

FACTOR = 3333*586/512*1000


def extract(blob):
    files={}
    with tarfile.open(blob) as f:
        for m in f:
            if not m.isfile() or not m.name.endswith(("power.rpt","cells.rpt","sta.log")):
                continue
            case,key=m.name.split("/")[-2:]
            files.setdefault(case,{})[key]=f.extractfile(m).read().decode()
    return files


def groups(archive):
    files=extract(archive)
    result={}
    for name,data in files.items():
        mode,placement,model,shape=name.split("-")
        assert placement=="mono"
        assert "POWER_DONE" in data["sta.log"]
        unknown=[l for l in data["sta.log"].splitlines()
                 if l.startswith(("Warning","Error")) and not "1212:" in l]
        power=next(line for line in data["power.rpt"].splitlines() if line.startswith("Total"))
        watts=[float(x)*FACTOR for x in power.split()[1:5]]
        cells={}
        for line in data["cells.rpt"].splitlines()[3:]:
            v=line.split()
            if not v:
                continue
            cells[v[-1]]=float(v[1])*FACTOR
        result[mode,shape,model]=(cells,watts,unknown)
    return result


def main(e13,root,job):
    parent=root.parent/"physical"
    ref=load(root/"placed/identity.json")
    pin=pins(e13/"20261214-v2-timing-closure/t3-andante-map-a/work",ref)
    source=parent/(job+".reports")
    manifest=load(source/"artifact-manifest.json")
    tgz=source/"artifacts/reports/power.tgz"
    assert sha(tgz)==manifest["files"]["reports/power.tgz"]["sha256"]
    data=groups(tgz)
    result={}
    for mode in MODES:
        wire=wire_cost(parent/"mono"/(mode+"-mono")/"gr.spef.gz",pin)
        for shape in SHAPES:
            case=mode+"_"+shape
            cells0,w0,errors0=data[mode,shape,"placed"]
            assert not errors0
            ref_tc=counts(root/"placed"/(case+".saif"))
            for model in ("nominal","weak","strong"):
                cells,w,errors=data[mode,shape,model]
                hist=counts(root/model/(case+".saif"))
                assert set(cells)==set(cells0)
                diffs={}
                for driver,(bus,load_ff) in wire.items():
                    if "/" not in driver:
                        continue
                    inst=driver.split("/")[0]
                    predicted=(hist[driver][1]-ref_tc[driver][1])*.245*(bus+load_ff)/8192
                    observed=cells[inst]-cells0[inst]
                    diffs[inst]=observed-predicted
                d=[a-b for a,b in zip(w,w0)]
                result[case+"_"+model]=dict(settled_fj=w0,total_fj=w,delta=d,
                    mismatches=sum(abs(x)>1e-5 for x in diffs.values()),
                    drivers=len(diffs),max_abs_fj=max(map(abs,diffs.values())),
                    l1_fj=sum(map(abs,diffs.values())),warnings=len(errors),
                    sample=errors[:2])
    assert all(not (v["mismatches"] or v["warnings"]) for v in result.values())
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])

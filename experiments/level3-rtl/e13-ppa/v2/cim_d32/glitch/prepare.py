"""Check SDF connectivity and replay pre-CTS settled activity through hold buffers."""
from pathlib import Path
from graph import assemble,loadlib,PI
from settle import sha,MODES,N,PERIOD
import sys
import gzip
import json
import re


def counts(path):
    full=path.read_text()
    assert int(re.search(r"\(DURATION (\d+)\)",full)[1])==N*PERIOD
    tc={}
    for line in full.splitlines():
        if "(TC " not in line:
            continue
        name = (line.split()[1]+"/"+line.split()[3][1:] if line.startswith("(INSTANCE")
                else line.split()[0][1:])
        assert name not in tc
        tc[name] = tuple(int(re.search(r"\("+key+r" (\d+)\)",line)[1]) for key in ("T1","TC"))
    return tc


def saif(hist):
    lines=['(SAIFILE','(SAIFVERSION "2.0")','(DIRECTION "backward")','(DESIGN )','(DIVIDER /)',
           '(TIMESCALE 1 ps)',f'(DURATION {N*PERIOD})','(INSTANCE dut','(NET']
    sub=[]
    for pin,(t1,tc) in hist.items():
        assert 0<=t1<=N*PERIOD
        val=f'(T0 {N*PERIOD-t1})(T1 {t1})(TX 0)(TC {tc})(IG 0)'
        if "/" in pin:
            inst,p=pin.split("/")
            sub.append(f"(INSTANCE {inst} (NET ({p} {val})))")
        else:
            lines.append(f"({pin} {val})")
    return "\n".join(lines+[")"]+sub+["))",""])


def main(root,dest):
    libdir=root/"20261214-v2-timing-closure/t3-andante-map-a/work"
    lib=loadlib(libdir)
    report={}
    inputs=dest.parent/"physical/mono"
    for mode in MODES:
        src=inputs/(mode+"-mono")
        sdf=src/"placed.sdf.gz"
        graph,stats=assemble(sdf,lib)
        report[mode]=dict(stats,sdf=sha(sdf),net=sha(src/"placed.v.gz"))
        with gzip.GzipFile(dest/"placed"/(mode+".graph.gz"),"wb",mtime=0) as f:
            f.write(graph.encode())
        for work in ("csa","dots3"):
            label=mode+"_"+work
            hist=counts(dest/"settled"/(label+".saif"))
            out={}
            names=[]
            for line in graph.splitlines()[2:]:
                fields=line.split()
                pin=fields[0]
                if pin not in hist:
                    assert pin.startswith("hold") and fields[1:3]==["1","2"],fields
                    out[pin]=out[names[int(fields[3])]]
                else:
                    out[pin]=hist[pin]
                names.append(pin)
            assert set(hist)<=set(out) and len(out)==stats["pins"]
            (dest/"placed"/(label+".saif")).write_text(saif(out))
        print(mode,stats,flush=True)
    report["lib"]={name:sha(libdir/(name+".lib")) for name in ("AO","SEQ","INVBUF","OA","SIMPLE")}
    (dest/"placed/identity.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    root,dest=map(Path,sys.argv[1:])
    (dest/"placed").mkdir(exist_ok=True)
    main(root,dest)

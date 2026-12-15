"""Repeat event generation on detailed parasitics. Check every settled count."""
from pathlib import Path
import sys
import re
import gzip
import subprocess
import json
import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor
from price import MODES, adopt, sha, power, PERIOD, N

HERE=Path(__file__).resolve().parent
SHAPES=("csa","dots3")
WAVES={"nominal":(60,100),"strong":(60,150),"weak":(60,50),
       "aligned":(0,100),"spread":(180,100)}


def nets(text):
    assert '"PIN_CAP NONE"' in text and "*C_UNIT 1 PF" in text
    header,*parts=text.split("\n*D_NET ")
    names=dict(re.findall(r"^(\*\d+) (\S+)$",header,re.M))
    for part in parts:
        name,pf=part.splitlines()[0].split()
        name=names.get(name,name)
        lines=part.split("*CAP\n")[1].split("*RES")[0].strip().splitlines()
        assert abs(sum(float(l.split()[-1]) for l in lines)-float(pf))<1e-7
        yield name,1000*float(pf),part


def stage(root,dest,variants=False,loads=False,light=False):
    dest.mkdir()
    g=root.parent/"glitch"
    for f in (HERE/"rcx.py", HERE/"floor.tcl", HERE/"price.py",
              HERE.parent/"glitch/graph.py",HERE.parent/"glitch/wave.cpp",
              root/"ob4-d16-cts-1215a/technology.py",root/"ob4-d16-cts-1215a/reference.json"):
        shutil.copy(f,dest)
    for shape in SHAPES:
        shutil.copy(g/"settled"/(shape+".trace"),dest)
    labels=(["quad_three-"+k for k in ("twin","mirror","separate")] if variants else
            [m+"-mono" for m in MODES])
    (dest/"labels.json").write_text(json.dumps(labels))
    for label in labels:
        mode=label.split("-")[0]
        d=root/("variants" if variants else "detail")/label
        for f in ("drc.rpt","rcx_electric.rpt"):
            assert (d/f).read_bytes()==b""
        assert "RCX_OK" in (d/"route.log").read_text()
        net=gzip.decompress((d/"final.v.gz").read_bytes()).decode()
        assert len(net)>1000
        shutil.copy(d/"final.v.gz",dest/(label+".v.gz"))
        shutil.copy(d/"detail.spef.gz",dest/(label+".spef.gz"))
        for shape in SHAPES:
            base=adopt(net,g/"placed"/(mode+"_"+shape+".saif"),False)
            (dest/(label+"-placed-"+shape+".saif.gz")).write_bytes(gzip.compress(base.encode()))
    if loads:
        from loaded import profile
        profile(root,dest,labels,variants,light)
    (dest/"lock.json").write_text(json.dumps({p.name:sha(p) for p in dest.iterdir()}))


def generate(label):
    from technology import STA
    import graph
    out=Path("raw")/label
    out.mkdir()
    caps={k:c for k,c,_ in nets(Path(label+".spef").read_text())}
    Path(label+".json").write_text(json.dumps(caps))
    template = Path("floor.tcl").read_text()
    s = "foreach group {AO INVBUF OA SIMPLE SEQ} {read_liberty work/$group.lib}\n"
    s += f"read_verilog {label}.v\nlink_design d32\n"
    s += template.split("link_design d32\n")[1].split("initialize_floorplan")[0]
    if Path(label+".slew").exists():
        s+=Path(label+".slew").read_text()
    s += f"""set_propagated_clock [all_clocks]
read_spef {label}.spef
report_parasitic_annotation -report_unannotated > {out}/annotation.rpt
report_worst_slack -max
report_worst_slack -min
report_check_types -max_slew -max_capacitance -violators > {out}/electrical.rpt
report_checks -path_delay min -digits 5 -format full_clock_expanded -fields {{slew cap}} > {out}/hold.rpt
report_checks -path_delay min -from [all_registers] -digits 5 > {out}/reg.rpt
report_checks -path_delay min -from [get_ports {{key_i* load_key_i read_i}}] -digits 5 > {out}/command.rpt
write_sdf -digits 5 {label}.sdf
exit
"""
    tcl=Path(label+".tcl")
    tcl.write_text(s)
    log=out/"sta.log"
    with log.open("w") as f:
        res=subprocess.run([STA,"-threads","1","-no_init","-exit",tcl],stdout=f,stderr=subprocess.STDOUT)
    print(label,log.read_text()[-260:],flush=True)
    assert not res.returncode
    sdf=out/"rcx.sdf.gz"
    sdf.write_bytes(gzip.compress(Path(label+".sdf").read_bytes()))
    lines,meta=graph.assemble(sdf,graph.loadlib(Path("work")))
    Path(label+".graph").write_text(lines)
    (out/"identity.json").write_text(json.dumps(meta))
    print(label,meta,flush=True)


def replay(args):
    label,shape,wave=args
    key=label+"-"+wave+"-"+shape
    base=Path(label+"-placed-"+shape+".saif").read_text()
    if wave=="placed":
        return label,key,base.count("(TC ")
    f=key+".csv"
    p=subprocess.run(["./wave",label+".graph",shape+".trace",f,*map(str,WAVES[wave]),*([label+".times"] if Path(label+".times").exists() else [])],
                     capture_output=True,text=True)
    assert p.returncode==0 and p.stdout=="8192 live\n",(key,p.stdout,p.stderr)
    hist={}
    for line in Path(f).read_text().splitlines():
        name,*values=line.split()
        stable,ones,total,duration,_,last,*bins=map(int,values)
        assert name not in hist and last<PERIOD*100
        assert total==stable+2*sum(bins) and 0<=duration<=N*PERIOD*100
        if "/" not in name or name.endswith("/QN"):
            assert total==stable
        hist[name]=(stable,ones,total,round(duration/100))
    result=[]
    for line in base.splitlines():
        if "(TC " in line:
            v=line.split()
            name=v[1]+"/"+v[3][1:] if v[0]=="(INSTANCE" else v[0][1:]
            tc,ones,total,t1=hist.pop(name)
            assert f"(T1 {ones*PERIOD})(TX 0)(TC {tc})" in line
            line=re.sub(r"\(T0 \d+\)\(T1 \d+\)\(TX 0\)\(TC \d+\)",
                        f"(T0 {N*PERIOD-t1})(T1 {t1})(TX 0)(TC {total})",line)
        result.append(line)
    assert not hist
    dest=Path(key+".saif")
    dest.write_text("\n".join(result)+"\n")
    if wave=="nominal":
        (Path("raw")/(key+".saif.gz")).write_bytes(gzip.compress(dest.read_bytes()))
    return label,key,base.count("(TC ")


def run(n):
    from technology import audit, same_technology
    for k in ("raw","reports","work"):
        Path(k).mkdir()
    assert all(sha(Path(k))==v for k,v in json.loads(Path("lock.json").read_text()).items())
    shutil.copy("lock.json","raw")
    assert same_technology(audit(Path("raw"),Path("work")),json.loads(Path("reference.json").read_bytes()))
    for p in Path(".").glob("*.gz"):
        p.with_suffix("").write_bytes(gzip.decompress(p.read_bytes()))
    subprocess.run(["g++","-std=c++17","-O3","-Wall","-Wextra","wave.cpp","-o","wave"],check=True)
    with ThreadPoolExecutor(n) as pool:
        labels=json.loads(Path("labels.json").read_bytes())
        list(pool.map(generate,labels))
        waves=("placed","strong","nominal","weak") if Path("profile.json").exists() else ("placed",*WAVES)
        cases=list(pool.map(replay,[(m,w,p) for m in labels for w in SHAPES for p in waves]))
        assert all(list(pool.map(power,cases)))
    for f in Path("raw").glob("*/cells.rpt"):
        if "-nominal-" not in f.parent.name:
            f.unlink()
    with tarfile.open("reports/rcx.tgz","w:gz") as t:
        t.add("raw")


if __name__=="__main__":
    if len(sys.argv)==2:
        run(int(sys.argv[1]))
    else:
        stage(Path(sys.argv[1]),Path(sys.argv[2]),"variants" in sys.argv[3:],"loads" in sys.argv[3:],"light" in sys.argv[3:])

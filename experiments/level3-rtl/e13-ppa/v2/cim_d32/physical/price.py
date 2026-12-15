"""Price clocked post-route graphs with explicit total ground capacitances."""
from pathlib import Path
import hashlib
import json
import gzip
import re
from concurrent.futures import ThreadPoolExecutor
import sys
import shutil
import subprocess
import tarfile
import io

HERE = Path(__file__).resolve().parent
MODES = ("direct_three","quad_three","held_c12","held_mask")
PERIOD = 3333
N = 16*586


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def saif(path):
    s = path.read_text()
    assert f"(DURATION {PERIOD*N})" in s
    count = {}
    for line in s.splitlines():
        if "(TC " not in line:
            continue
        v = line.split()
        key = v[1]+"/"+v[3][1:] if v[0]=="(INSTANCE" else v[0][1:]
        assert key not in count
        count[key]=line
    return count


def connections(net):
    cells = {}
    for typ,inst,body in re.findall(r"^ (\w+_ASAP7_75t_R) (\w+) \((.*?)\);",net,re.S|re.M):
        ports = dict(re.findall(r"\.(\w+)\(([^)]+)\)",body))
        assert inst not in cells
        cells[inst]=(typ,ports)
    assert len(cells)==net.count("_ASAP7_75t_R ")
    return cells


def adopt(text, template, local):
    cells = connections(text)
    pins = saif(template)
    origin = {}
    buf = {}
    keep = set()
    for inst,(typ,ports) in cells.items():
        if inst.startswith(("clkbuf","clkload")):
            continue
        y = "QN" if "QN" in ports else "Y"
        name = inst+"/"+y
        assert ports[y] not in origin
        origin[ports[y]] = name
        if inst.startswith(("hold","wire","load_slew")):
            assert typ.startswith(("HB","BUF"))
            buf[name] = ports["A"]
        else:
            keep.add(name)
    assert keep=={k for k in pins if "/" in k and not k.startswith("hold")}
    extra = []
    for b,p in buf.items():
        start = origin.get(p,p)
        while start in buf:
            start=origin.get(buf[start],buf[start])
        assert start in pins
        extra.append("(INSTANCE "+b.split("/")[0]+" (NET (Y (T0 "+pins[start].split("(T0 ",1)[1].split("(IG",1)[0]+"(IG 0))))")
    lines = template.read_text().splitlines()
    assert lines[-1]=="))"
    res = [l for l in lines[:-1] if not l.startswith("(INSTANCE hold")]
    return "\n".join([*res,*extra,"))",""]) if not local else template.read_text()


def caps(path):
    data = gzip.decompress(path.read_bytes()).decode()
    assert '"PIN_CAP NONE"' in data and "*C_UNIT 1 FF" in data
    pairs = re.findall(r"^\*D_NET (\S+) (\S+)",data,re.M)
    assert len(dict(pairs))==len(pairs)
    return {k:float(c) for k,c in pairs}


def stage(root, dest, waves, geometry, modes):
    dest.mkdir()
    for f in (HERE/"price.py",HERE/"floor.tcl",root/"ob4-d16-cts-1215a/technology.py",
              root/"ob4-d16-cts-1215a/reference.json"):
        shutil.copy(f,dest)
    cases = []
    with tarfile.open(dest/"inputs.tgz","w:gz",compresslevel=5) as t:
        def add(k,v):
            data=v.encode()
            info=tarfile.TarInfo(k)
            info.size=len(data)
            t.addfile(info,io.BytesIO(data))
        for name in modes:
            for style in geometry:
                label = name+"-"+style
                p = root/("mono" if style=="mono" else "splits")/label
                net = gzip.decompress((p/"placed.v.gz").read_bytes()).decode()
                add(label+".v",net)
                add(label+".json",json.dumps(caps(p/"gr.spef.gz")))
                for a in waves:
                    for w in ("csa","dots3"):
                        key = label+"-"+a+"-"+w
                        src = root.parent/"glitch"/a/(name+"_"+w+".saif")
                        act = adopt(net,src,style=="mono")
                        add(key+".saif",act)
                        cases.append((label,key,act.count("(TC ")))
        add("cases",json.dumps(cases))
    (dest/"lock.json").write_text(json.dumps({p.name:sha(p) for p in dest.iterdir()}))


def power(case):
    from technology import STA
    label,key,n = case
    out = Path("raw")/key
    out.mkdir()
    netcap=json.loads(Path(label+".json").read_text())
    template = Path("floor.tcl").read_text()
    s = "foreach group {AO INVBUF OA SIMPLE SEQ} {read_liberty work/$group.lib}\n"
    s += f"read_verilog {label}.v\nlink_design d32\n"
    s += template.split("link_design d32\n")[1].split("initialize_floorplan")[0]
    if Path(label+".slew").exists():
        s+=Path(label+".slew").read_text()
    s += "set_propagated_clock [all_clocks]\n"
    # External output pin loads are paid in addition to the routed net itself.
    for net,cap in netcap.items():
        # OpenRCX escapes hierarchy dots. OpenSTA expects literal dots
        # and still needs the escaped brackets on generate indices.
        net=net.replace(r"\.",".")
        if net.startswith(("response_i","key_i")) or net in ("clk","read_i","load_key_i"):
            continue
        if net.startswith(("active_o","partial_o","steer_o")):
            s += f"set_load {cap+3.898} [get_ports {{{net}}}]\n"
        else:
            s += f"set_load {cap} [get_nets {{{net}}}]\n"
    s += f"""read_saif -scope dut {key}.saif
report_activity_annotation > {out}/coverage.rpt
report_power -digits 10 > {out}/power.rpt
report_power -instances [get_cells *] -digits 9 > {out}/cells.rpt
report_checks -from [get_ports response_i*] -fields {{cap slew}} -digits 4 > {out}/sample.rpt
puts POWER_DONE
"""
    f=Path(key+".tcl")
    f.write_text(s)
    with (out/"sta.log").open("w") as log:
        res=subprocess.run([STA,"-no_init","-threads","1","-exit",f],stdout=log,stderr=subprocess.STDOUT)
    txt = (out/"sta.log").read_text()
    good = res.returncode==0 and "not found" not in txt and "POWER_DONE" in txt and n==int((out/"coverage.rpt").read_text().split()[1])
    print(key,good, txt[-220:],flush=True)
    return good


def run(n):
    from technology import audit,same_technology
    for d in ("raw","work","reports"):
        Path(d).mkdir()
    assert all(sha(Path(k))==v for k,v in json.loads(Path("lock.json").read_text()).items())
    shutil.copy("lock.json","raw")
    with tarfile.open("inputs.tgz") as t:
        assert all(v.isfile() and v.name==Path(v.name).name for v in t)
        t.extractall()
    assert same_technology(audit(Path("raw"),Path("work")),json.loads(Path("reference.json").read_bytes()))
    with ThreadPoolExecutor(n) as pool:
        if not all(list(pool.map(power,json.loads(Path("cases").read_text())))):
            (Path("raw")/"failed").touch()
    with tarfile.open("reports/power.tgz","w:gz") as t:
        t.add("raw")


if __name__=="__main__":
    if len(sys.argv)==2:
        run(int(sys.argv[1]))
    else:
        stage(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3].split(","),
              sys.argv[4].split(","),sys.argv[5:] or MODES)

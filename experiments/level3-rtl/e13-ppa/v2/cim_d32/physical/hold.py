"""Diagnose hold paths without changing any min-delay assumptions."""
from pathlib import Path
import gzip
import sys
import shutil
import subprocess
import json
import tarfile
from price import sha,MODES


def stage(base,dest):
    dest.mkdir()
    for k in ("hold.py","floor.tcl","price.py"):
        shutil.copy(Path(__file__).resolve().parent/k,dest)
    for k in ("reference.json","technology.py"):
        shutil.copy(base/k,dest)
    with tarfile.open(dest/"src.tar.xz","w:xz",preset=3) as t:
        for label in MODES:
            for ext in (".v.gz",".spef.gz",".slew"):
                f=base/(label+"-mono"+ext)
                p=dest/(label+ext.removesuffix(".gz"))
                p.write_bytes(gzip.decompress(f.read_bytes()) if ext.endswith(".gz") else f.read_bytes())
                t.add(p,arcname=p.name)
                p.unlink()
    (dest/"lock.json").write_text(json.dumps({f.name:sha(f) for f in dest.iterdir()}))


def run():
    from technology import STA,audit,same_technology
    out=Path("reports")
    out.mkdir()
    Path("work").mkdir()
    assert all(sha(Path(k))==v for k,v in json.loads(Path("lock.json").read_bytes()).items())
    assert same_technology(audit(out,Path("work")),json.loads(Path("reference.json").read_bytes()))
    with tarfile.open("src.tar.xz") as t:
        assert all(p.isfile() and p.name==Path(p.name).name for p in t)
        t.extractall()
    for m in MODES:
        d=out/m
        d.mkdir()
        f=Path("floor.tcl").read_text()
        s="foreach group {AO INVBUF OA SIMPLE SEQ} {read_liberty work/$group.lib}\n"
        s+=f"read_verilog {m}.v\nlink_design d32\n"
        s+=f.split("link_design d32\n")[1].split("initialize_floorplan")[0]
        s+=Path(m+".slew").read_text()
        s+=f"""set_propagated_clock [all_clocks]
read_spef {m}.spef
report_worst_slack -max
report_worst_slack -min
report_check_types -max_slew -max_capacitance -violators > {d}/electrical.rpt
report_checks -path_delay min -fields {{slew cap}} -format full_clock_expanded -digits 5 > {d}/worst.rpt
report_checks -path_delay min -from [get_ports response_i*] -digits 5 > {d}/q.rpt
report_checks -path_delay min -from [get_ports {{key_i* load_key_i read_i}}] -digits 5 > {d}/other.rpt
report_checks -path_delay min -from [all_registers] -digits 5 > {d}/register.rpt
report_checks -path_delay min -slack_max 0 -group_path_count 80 -digits 5 > {d}/negative.rpt
exit
"""
        Path("check.tcl").write_text(s)
        with (d/"sta.log").open("w") as log:
            subprocess.run([STA,"-no_init","-threads","1","-exit","check.tcl"],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        print(m,(d/"sta.log").read_text()[-90:],flush=True)


if __name__=="__main__":
    if len(sys.argv)==1:
        run()
    else:
        stage(*map(Path,sys.argv[1:]))

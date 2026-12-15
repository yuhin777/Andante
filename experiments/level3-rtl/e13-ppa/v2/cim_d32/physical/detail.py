"""Local detailed-routing and OpenRCX cross-check for the mono pin boundary."""
from pathlib import Path
import os
import hashlib
import json
import shutil
import gzip
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
MODES = ("direct_three","quad_three","held_mask","held_c12")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(base,out,modes):
    out.mkdir()
    for f in (HERE/"detail.py", HERE/"floor.tcl",base/"technology.py",base/"reference.json"):
        shutil.copy(f,out)
    for name in modes:
        source=name.split("-")[0]
        shutil.copy(base/(source+".v.gz"),out/(name+".v.gz"))
    (out/"lock.json").write_text(json.dumps({f.name:digest(f) for f in out.iterdir()}))


def run(name):
    from technology import STA
    arch,_,style=name.partition("-")
    style=style or "mono"
    assert style in ("mono","twin","mirror","separate")
    h = Path("raw")/(arch+"-"+style)
    h.mkdir()
    Path(name+".v").write_bytes(gzip.decompress(Path(name+".v.gz").read_bytes()))
    s = Path("floor.tcl").read_text()
    s=s.replace("read_verilog $arch.v",f"read_verilog {name}.v")
    # Pin rectangles extend inward across several access points. Align
    # centers to the actual platform routing tracks before legalizing.
    before, rest=s.split('    place_pin -pin_name')
    _, after=rest.split('\n',1)
    s=before+"""    if {$layer eq "M5"} {
        set x [expr {0.012+0.048*round(($x-0.012)/0.048)}]
        set y [expr {$y<18.0 ? 0.120 : 35.880}]
        set sz {0.024 0.240}
    } else {
        set y [expr {0.012+0.048*round(($y-0.012)/0.048)}]
        set x [expr {$x<18.0 ? 0.120 : 35.880}]
        set sz {0.240 0.024}
    }
    place_pin -pin_name $name -layer $layer -location [list $x $y] -pin_size $sz
"""+after
    # The archived term-register control violates slew. Try a design repair
    # before CTS, retaining the unrepaired graph for the paired comparison.
    if arch=="held_mask":
        s = s.replace("clock_tree_synthesis","repair_design -slew_margin 15 -cap_margin 10\ndetailed_placement\nclock_tree_synthesis")
    s=s.split("write_sdf")[0]+"""write_verilog $out/final.v
# The reader creates constant nets even when there are no loads.
foreach net [[ord::get_db_block] getNets] {
    if {[$net getSigType] in {POWER GROUND}} {
        set cnt [expr {[llength [$net getITerms]]+[llength [$net getBTerms]]}]
        puts "Supply [$net getName] endpoints $cnt"
        if {$cnt != 0} {error "Connected power terminals need a physical network"}
        $net setSpecial
    }
}
detailed_route -output_drc $out/drc.rpt -droute_end_iter 16 -verbose 0
write_def $out/routed.def
puts DETAIL_OK
extract_parasitics -ext_model_file $platform/rcx_patterns.rules
write_spef $out/detail.spef
read_spef $out/detail.spef
report_worst_slack -max
report_worst_slack -min
report_check_types -max_slew -max_capacitance -violators > $out/rcx_electric.rpt
report_checks -from [get_ports response_i*] -format full_clock_expanded -fields {cap slew fanout} -digits 4 > $out/rcx_q.rpt
puts RCX_OK
exit
"""
    tcl = Path(name+".tcl")
    tcl.write_text(s)
    with (h/"route.log").open("w") as f:
        p = subprocess.run([STA.with_name("openroad"),"-no_init","-threads","1","-exit",tcl],
                stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,ARCH=arch,STYLE=style),timeout=900)
    log = (h/"route.log").read_text()
    print(name,p.returncode,log[-500:],flush=True)
    for f in (h/"gr.spef",h/"detail.spef",h/"routed.def",h/"final.v"):
        if f.exists():
            with gzip.open(str(f)+".gz","wb",compresslevel=6) as stream:
                stream.write(f.read_bytes())
            f.unlink()
    return p.returncode==0 and "RCX_OK" in log


if __name__=="__main__":
    if len(sys.argv)==2:
        from technology import audit, same_technology
        Path("raw").mkdir()
        Path("work").mkdir()
        assert all(digest(Path(k))==v for k,v in json.loads(Path("lock.json").read_text()).items())
        shutil.copy("lock.json","raw")
        assert same_technology(audit(Path("raw"),Path("work")),json.loads(Path("reference.json").read_bytes()))
        with ThreadPoolExecutor(int(sys.argv[1])) as pool:
            if not all(list(pool.map(run,[f.name.split(".")[0] for f in Path(".").glob("*.v.gz")]))):
                Path("raw/incomplete").touch()
    else:
        stage(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:] or MODES)

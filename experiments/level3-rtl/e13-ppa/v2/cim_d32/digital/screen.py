"""Stage a C12 D32 matched digital screen. Run only in a reserved ORFS container."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

HERE = Path(__file__).resolve().parent
RTL = "rtl/openbpu4/folded/openbpu4_fold_score.sv"
SCORE = "9e91af06d8f1567ca09ca668344fc1e8719c70711caff573af2a086f372a2dad"
SEAL = "1f3d10329159b346ed10ab2919458af7db4b1a1e61a5b9f39c8b5c08b2919942"
TECH = "76cc1e13a10f71f56b6c8bef1f482b12bdde0988156124b46ec0e3a4e275d94a"
BANK = "e3aa3bf945dfa766c62ae962e73cf62a7cbc48ce16a551bb45c1b84388d1976b"
MODES = ("c12", "factored", "three", "defer", "pp", "pp_defer", "mask_factored", "mask_three", "mask_defer")
TOP = "d32"
PERIOD = 3333


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def save(file,data):
    file.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")


def read(file):
    return json.loads(file.read_text())


def extract(source,folder):
    require(sha(source) == SCORE,"Expected frozen C12 scorer")
    text = source.read_text()
    ref, = re.findall(r"module openbpu4_fold_score_slice \(.*?endmodule",text,re.S)
    prod, = re.findall(r"  function automatic logic signed \[8:0\] product.*?endfunction",ref,re.S)
    (folder/"reference.sv").write_text(ref+"\n")
    (folder/"production.svh").write_text(prod+"\n")


def stage(results,dest):
    base = results/"20261214-v2-c12-integration"
    helper = base/"cluster-c12"
    ref = base/"driver-followup/ob4-c12-root-andante-1215a/reference"
    lock = helper/"SHA256SUMS"
    require(sha(lock)==SEAL and sha(ref/"technology.json")==TECH and sha(ref/"interface.lib")==BANK,
            "C12 helper, technology or memory evidence changed")
    files = {n:h for h,n in (line.split(maxsplit=1) for line in lock.read_text().splitlines())}
    dest.mkdir()
    for file in ("technology.py","loads.py","release.py","flow.py","graph.py","timing.tcl"):
        require(sha(helper/file)==files[file],file)
        shutil.copyfile(helper/file,dest/file)
    shutil.copyfile(HERE/"screen.py",dest/"screen.py")
    shutil.copyfile(ref/"technology.json",dest/"reference.json")
    design = dest/"design"
    design.mkdir()
    extract(helper/"design"/RTL,design)
    shutil.copyfile(HERE/"d32.sv",design/"d32.sv")
    cell = (ref/"interface.lib").read_text().split("cell (OB4RAM_query) {")[1].split("  cell (")[0]
    def scalar(kind):
        value, = re.findall(kind+r' \(scalar\) \{ values \("([.\d]+)"\);',cell)
        return float(value)
    require(scalar("cell_rise")==scalar("cell_fall") and
            scalar("rise_transition")==scalar("fall_transition")==20, "Review bank interface")
    save(dest/"job.json",dict(schema="C12-D32-v1",modes=MODES,period_ps=PERIOD,query_cq_ps=scalar("cell_rise"),
         reference_sha256=SCORE,bank_sha256=BANK,helpers=SEAL,
         files={str(f.relative_to(dest)):sha(f) for f in sorted(dest.rglob("*")) if f.is_file()}))
    print(dest, "staged", MODES)


TCL = """foreach group {AO INVBUF OA SIMPLE SEQ} {read_liberty work/$group.lib}
report_units
read_verilog work/netlist.v
link_design d32
create_clock -name core -period @PERIOD@ [get_ports clk]
set_clock_transition 20 [get_clocks core]
set_clock_uncertainty -setup 50 [get_clocks core]
report_clock_properties
set r [get_ports response_i*]
set k [get_ports {key_i* read_i}]
set p [get_ports {active_o partial_o*}]
set s [get_ports steer_o*]
puts "PORTS [llength $r] [llength $k] [llength $p] [llength $s]"
set_input_transition 20 [all_inputs -no_clock]
set_input_delay -min 0 -clock core [all_inputs -no_clock]
set_input_delay -max @CQ@ -clock core $r
set_input_delay -max 100 -clock core $k
set_output_delay -min 0 -clock core [all_outputs]
set_output_delay -max 100 -clock core [all_outputs]
set_load 3.898 [all_outputs]
check_setup -verbose > @OUT@/setup.rpt
foreach side {min max} {
    report_worst_slack -$side -digits 6
    report_tns -$side -digits 6
    set fmt {-digits 4 -fields {slew cap fanout input_pin}}
    report_checks -path_delay $side {*}$fmt -group_path_count 8 > @OUT@/global_${side}.rpt
    report_checks -path_delay $side -from $r {*}$fmt > @OUT@/response_${side}.rpt
    report_checks -path_delay $side -from $k -to [all_registers -data_pins] {*}$fmt > @OUT@/key_${side}.rpt
    report_checks -path_delay $side -from [all_registers -clock_pins] -to [all_registers -data_pins] {*}$fmt > @OUT@/reg_${side}.rpt
    report_checks -path_delay $side -to $p {*}$fmt > @OUT@/partials_${side}.rpt
    report_checks -path_delay $side -to $s {*}$fmt > @OUT@/steer_${side}.rpt
}
report_check_types -max_slew -max_capacitance -max_fanout -violators -digits 5 > @OUT@/electrical.rpt
puts "D32_DONE"
"""


def measure(mode,out,work,tech,job):
    from flow import mapping, area_ledger, run
    from loads import build
    from technology import SLANG, STA, YOSYS
    start = time.monotonic()
    out.mkdir()
    release = dict(top=TOP,parameters=dict(MODE=mode),sources=["d32.sv"],defines=["SYNTHESIS"],
                   include_dirs=["."],git_sha="6a7785951f34d6fd123b3b878e759b75332fd267",
                   scope="C12 parent with isolated experimental arithmetic",mode=mode)
    save(out/"release.json",release)
    ys = out/"map.ys"
    ys.write_text(mapping(release).replace("reports/",str(out)+"/"))
    run([YOSYS,"-Q","-m",SLANG,"-s",ys],out/"map.log")
    net = work/"netlist.v"
    census = area_ledger(read(out/"area.json"),tech,TOP)
    require(not any(name.startswith(("FAx","HAx")) for name in census["cell_counts"]),"Review SIMPLE arcs")
    census.update(git_sha=release["git_sha"],netlist_sha256=sha(net))
    save(out/"logic.json",census)
    with gzip.open(out/"netlist.v.gz","wb") as archive:
        archive.write(net.read_bytes())
    net.unlink()
    buffered = build(out,out/"local8",work,tech)
    require(sha(net)==buffered["netlist_sha256"],"Buffer digest")
    arrival = job["query_cq_ps"]
    script = out/"screen.tcl"
    script.write_text(TCL.replace("@CQ@",str(arrival)).replace("@OUT@",str(out)).replace("@PERIOD@",str(PERIOD)))
    run([STA,"-no_init","-threads","1","-exit",script],out/"sta.log",dict(os.environ,TOP=TOP))
    log = (out/"sta.log").read_text()
    ports = (224,129,27,64) if mode in (4,5) else (128,129,27,32 if mode>=6 else 1)
    require("D32_DONE" in log and "Error" not in log and "PORTS "+" ".join(map(str,ports)) in log,
            "Check tool, ports and scope")
    require(re.search(r"^core\s+3333\.00\s+0\.00\s+1666\.50\s*$",log,re.M),"Clock")
    require(not (out/"setup.rpt").read_text().strip(),"Unconstrained signals")
    slack = {}
    for name in ("response","key","reg","partials","steer"):
        for side in ("min","max"):
            key = f"{name}_{side}"
            report = (out/(key+".rpt")).read_text()
            values = re.findall(r"^\s*([-\d.]+)\s+slack \((?:MET|VIOLATED)\)",report,re.M)
            # A wire alias between the ordinary read qualifier and its output
            # need not be materialized as a separate timing path.
            if not values and name=="steer" and mode<4 and "No paths found" in report:
                continue
            require(len(values)==1, key)
            slack[key] = float(values[0])
    count = (out/"electrical.rpt").read_text().count("VIOLATED")
    summary = dict(mode=mode,ports=ports,flops=census["flops"],flop_um2=census["flop_um2"],
                   raw_um2=census["area_um2"],area_um2=buffered["area_um2"],buffers=buffered["buffers"],
                   slack_ps=slack,violations=count,response_deadline_ps=arrival+slack["response_max"],
                   elapsed_s=round(time.monotonic()-start,2),screen_sha256=sha(script))
    save(out/"summary.json",summary)
    net.unlink()
    print(out,summary,flush=True)
    return summary


def run_all():
    from technology import audit, same_technology
    job = read(Path("job.json"))
    require(job["modes"]==list(MODES) and job["period_ps"]==PERIOD and
            all(sha(Path(f))==v for f,v in job["files"].items()),"Stage identity")
    reports,work = Path("reports"),Path("work")
    reports.mkdir()
    work.mkdir()
    shutil.copyfile("job.json",reports/"job.json")
    tech = audit(reports,work)
    require(same_technology(tech,read(Path("reference.json"))),"Different technology")
    result = {}
    for mode,name in enumerate(MODES):
        result[name] = measure(mode,reports/name,work,tech,job)
        save(reports/"results.json",result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    menu = parser.add_subparsers(dest="action",required=True)
    setup = menu.add_parser("stage")
    setup.add_argument("results",type=Path)
    setup.add_argument("out",type=Path)
    menu.add_parser("run")
    args = parser.parse_args()
    if args.action=="stage":
        stage(args.results,args.out)
    else:
        run_all()

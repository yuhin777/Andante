"""Test the same six scheduled activity ledgers across Q slew table points."""
from pathlib import Path
import sys
import shutil
import zlib
import json
import re
from ledger import get, digest

POINTS = (20,40,80,160,320)


def stage(root, dest):
    src = root.parent/"integrated/ob4-cim-joint-power-1215a"
    ctrl = root.parent/"reuse/ob4-cim-reuse-power-1215b"
    for base in (src,ctrl):
        assert all(digest(base/k)==v for k,v in get(base/"lock.json").items())
    spec = get(src/"samples.json")
    ref = get(ctrl/"samples.json")
    assert spec["pi"]==ref["pi"]
    spec["cases"]["m1_local"]=ref["cases"]["m1_local"]
    dest.mkdir()
    for file in ("power.py","reference.json","technology.py"):
        assert digest(src/file)==digest(ctrl/file)
        shutil.copyfile(src/file,dest/file)
    for mode,group in spec["cases"].items():
        base = ctrl if mode=="m1_local" else src
        shutil.copy(base/(mode+".v.gz"),dest)
        spec["cases"][mode] = {}
        for lab in group:
            original = (base/(lab+".tcl")).read_text().split("read_saif")[0]
            for ps in POINTS:
                case = f"{lab}_{ps}"
                path = "reports/"+case+"/"
                spec["cases"][mode][case] = group[lab]
                shutil.copyfile(base/(lab+".bin"),dest/(case+".bin"))
                script = original + f"""set_input_transition {ps} $r
read_saif -scope dut work/signals.saif
report_activity_annotation > {path}coverage.rpt
report_checks -from $r -path_delay max -digits 5 > {path}path.rpt
report_power -digits 9 > {path}power.rpt
report_check_types -max_slew -max_capacitance -violators > {path}elec.rpt
"""
                (dest/(case+".tcl")).write_text(script)
    (dest/"samples.json").write_text(json.dumps(spec))
    (dest/"lock.json").write_text(json.dumps({p.name:digest(p) for p in dest.iterdir()}))


def audit(root):
    from route import verify_bundle
    out = verify_bundle(root/"ob4-cim-slew-1215b.reports")
    control = get(root.parent/"integrated/check/comparison.json")["cases"]
    result = {}
    for shape, cases in control.items():
        for name, case in cases.items():
            for ps in POINTS:
                lab = name+"_"+shape
                folder = out/f"{lab}_{ps}"
                events = (root/"ob4-cim-slew-1215b"/(folder.name+".bin")).read_bytes()
                assert len(zlib.decompress(events))==4*int((folder/"coverage.rpt").read_text().split()[1])
                lines = (folder/"power.rpt").read_text().splitlines()
                base = float(next(l for l in lines if l.startswith("Total")).split()[4])
                gate = base*3333*586/2048+case["clock"]
                if ps==20:
                    assert abs(gate-case["gate"])<1e-7
                path = (folder/"path.rpt").read_text()
                slack = float(re.search(r"([\d.-]+)\s+slack \(",path)[1])
                result.setdefault(lab,{})[ps] = dict(gate_pj=gate,setup_ps=slack,
                    violations=(folder/"elec.rpt").read_text().count("VIOLATED"))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    root = Path(sys.argv[1])
    if len(sys.argv)>2:
        stage(root,Path(sys.argv[2]))
    else:
        audit(root)

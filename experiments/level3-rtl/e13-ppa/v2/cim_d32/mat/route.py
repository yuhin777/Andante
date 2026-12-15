"""Audit OpenROAD global-route signal-capacitance estimates against settled activity."""
from collections import Counter
from pathlib import Path
import gzip
import json
import re
import sys

from ledger import get, digest
from wires import counts, evaluate


def verify_bundle(bundle):
    manifest = get(bundle/"artifact-manifest.json")
    assert manifest["status"]=="verified" and get(bundle/"run.json")["state"]=="succeeded"
    assert all(digest(bundle/"artifacts"/k)==v["sha256"] for k,v in manifest["files"].items())
    out = bundle/"artifacts/reports"
    src = bundle.with_suffix("")
    assert get(out/"lock.json")==get(src/"lock.json")
    assert all(digest(src/k)==v for k,v in get(src/"lock.json").items())
    assert not (out/"incomplete").exists()
    return out


def nets(src):
    spef = gzip.decompress(src.read_bytes()).decode()
    assert "*C_UNIT 1 FF" in spef and '"PIN_CAP NONE"' in spef
    result, listed = {}, {}
    for segment in spef.split("\n*D_NET ")[1:]:
        name, cap = segment.splitlines()[0].split()
        cap = float(cap)
        block = segment.split("*CAP\n")[1].split("*RES\n")[0]
        # Some pin endpoints do not have explicit *CAP rows. Keep both totals.
        listed_cap = sum(float(l.split()[2]) for l in block.splitlines())
        assert 0 <= listed_cap <= cap+1e-4
        pin, = [v[1].replace(":","/") for v in map(str.split,segment.splitlines()) if v
                if (v[0]=="*I" and v[2]=="O") or (v[0]=="*P" and v[2]=="I")]
        assert pin not in result
        result[pin] = cap
        listed[pin] = listed_cap
    return result,listed


def report(folder, src):
    text = (folder/"place.log").read_text()
    assert re.search(r"^Total\s+\d+\s+\d+\s+\S+%\s+0 /  0 /  0", text, re.M)
    values,listed = nets(folder/"gr.spef.gz")
    out = evaluate(folder, {})
    out["gr_length_um"] = float(re.search(r"Total wirelength: (\S+) um",text)[1])
    out["ideal_clk_wire_fj"] = .49*values.pop("clk")
    out["listed_clk_wire_fj"] = .49*listed.pop("clk")
    label = folder.name.split("-")[0]
    for shape in ("csa","dots3"):
        for option in ("h1","h2","h4","u1","p1"):
            source = src/(label+"_"+shape+"_"+option)
            if not source.with_suffix(".saif").is_file():
                continue
            n,tc = counts(source.with_suffix(".saif"))
            assert set(tc)==set(values)
            subtotal = Counter()
            for port,c in values.items():
                group = ("response" if port.startswith("response_i") else
                         "key" if port.startswith("key_i") else "other")
                subtotal[group] += .245*c*tc[port]/n
            out[shape+"_"+option] = dict(subtotal, signal_fj=sum(subtotal.values()),
                listed_signal_fj=sum(.245*c*tc[p]/n for p,c in listed.items()))
    caps = get(src/(label+"_csa_h1.json"))["loads_ff"]
    out["peak_q_load_ff"] = max(c+values[f"response_i[{i}]"] for i,c in enumerate(caps))
    return out


if __name__=="__main__":
    root = Path(sys.argv[1])
    for job in ("ob4-cim-place-1215a","ob4-cim-place-1215b"):
        verify_bundle(root/(job+".reports"))
    run = verify_bundle(root/"ob4-cim-gr-1215b.reports")
    rows = {d.name:report(d,root/("dense2" if d.name.startswith("direct") else "dense3"))
            for d in run.iterdir() if d.is_dir()}
    assert len(rows)==6
    print(json.dumps(rows,sort_keys=True,indent=2,allow_nan=False))

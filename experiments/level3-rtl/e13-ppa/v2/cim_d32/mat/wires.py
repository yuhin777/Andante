"""Geometry and settled signal-activity sensitivity from legalized DEF files."""
from collections import Counter
from pathlib import Path
import gzip
import json
import re
import sys

SIGNAL_FF_UM = .173323


def parts(text, name):
    block = text.split("\n"+name+" ")[1].split("\nEND "+name)[0]
    items = block.split("\n    - ")
    assert int(items[0].split()[0]) == len(items)-1
    return items[1:]


def net_geometry(path):
    text = gzip.decompress(path.read_bytes()).decode()
    assert "UNITS DISTANCE MICRONS 1000" in text
    xy = {}
    for section in ("PINS","COMPONENTS"):
        for part in parts(text,section):
            i = re.search(r"\+ (?:PLACED|FIXED) \( (\d+) (\d+) \)",part)
            xy[part.split()[0]] = tuple(map(int,i.groups()))
    pins = [xy[p] for p in xy if not p.startswith("_")]
    assert len(pins) == len(set(pins)) == 318
    nets = []
    for part in parts(text,"NETS"):
        name = part.split()[0]
        ends = re.findall(r"\( (\S+) (\S+) \)",part)
        if not ends:
            continue  # Unconnected net names preserved by the mapper.
        pos = [xy[b if a == "PIN" else a] for a,b in ends]
        hp = sum(max(s)-min(s) for s in zip(*pos))/1000
        if name == "clk":
            continue
        roots = [a+"/"+b if a != "PIN" else b for a,b in ends
                 if (a=="PIN" and b.startswith(("key_i","response_i","read_i","load_key_i")))
                 or (a!="PIN" and b in ("Y","QN"))]
        assert len(roots)==1, (name,roots)
        category = ("q" if name.startswith("response_i") else
                    "key" if name.startswith("key_i") else "other")
        nets.append((roots[0],hp,category))
    return nets


def counts(path):
    saif = path.read_text()
    cycles = int(re.search(r"\(DURATION (\d+)\)",saif)[1])/3333
    tc = {}
    for line in saif.splitlines():
        if "(TC " not in line:
            continue
        key = (line.split()[1]+"/"+line.split()[3][1:] if line.startswith("(INSTANCE")
               else line.split()[0][1:])
        tc[key] = int(re.search(r"\(TC (\d+)\)",line)[1])
    return cycles,tc


def evaluate(folder, sources):
    text = (folder/"place.log").read_text()
    assert "PLACED" in text and "Design area" in text
    nets = net_geometry(folder/"placed.def.gz")
    result = dict(units="um, ps, fJ per D32", pin_origin_um=sum(h for p,h,c in nets),
                  legalized_um=float(re.search(r"legalized HPWL\s+(\S+)",text)[1]),
                  signal_nets=len(nets),
                  electrical_bytes=(folder/"electrical.rpt").stat().st_size)
    for a in ("max","min"):
        result[a+"_slack_ps"] = float(re.search("worst slack "+a+r" (\S+)",text)[1])
    for name,p in sources.items():
        n,tc = counts(p)
        assert set(tc)==set(net for net,h,c in nets)
        charge = Counter()
        for driver,hp,cat in nets:
            charge[cat] += .5*.7**2*SIGNAL_FF_UM*hp*tc[driver]/n
        result[name] = dict(charge,total=sum(charge.values()))
    return result


def main(root):
    cases = {}
    for bundle in sorted(root.glob("ob4-cim-place-*.reports")):
        folder = bundle/"artifacts/reports"
        assert (folder/"lock.json").exists() and not (folder/"incomplete").exists()
        for f in folder.glob("*/placed.def.gz"):
            lab = f.parent.name.split("-")[0]
            sources = {w:root.parent/"fused"/"ob4-cim-fused-pwr-1215a"/f"{lab}_{w}.saif"
                       for w in ("csa","dots3")}
            for d in ("dense1","dense2","dense3"):
                for w in ("csa","dots3"):
                    for option in ("h1","p1","h2","h4","u1"):
                        p = root/d/f"{lab}_{w}_{option}.saif"
                        if p.exists():
                            sources[w+"_"+option] = p
            cases[f.parent.name] = evaluate(f.parent,sources)
    assert len(cases) == 12
    print(json.dumps(cases, indent=2, sort_keys=True))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

"""Apply slower issue gates to the split schedule without changing K addresses."""

import json
from pathlib import Path
import shutil
import sys

import design
import split

PERIOD = 128


def rows(panel):
    design.check(panel == "paced", "Wrong issue schedule")
    for p in split.rows("split"):
        if p["fan"] in (8, 128):
            yield dict(p, p=PERIOD)


def geometry(name, length):
    local, ratio, _, stride = design.geometry(name, length)
    return local, ratio, PERIOD, stride


def stage(base, out):
    split.stage(base, out)
    source = out / "measure.py"
    text = source.read_text()
    old = "geometry, groups\nfrom split import rows"
    design.check(text.count(old) == 1, "Unknown timing interface")
    source.write_text(text.replace(old, "groups\nfrom paced import geometry, rows"))
    shutil.copyfile(__file__, out / "paced.py")


def emit(design_dir, out):
    out.mkdir(parents=True)
    plan = list(rows("paced"))
    sources = json.loads((design_dir / "sources.json").read_bytes())
    keys = {v["key"] for v in plan}
    design.check(len(keys) == 5 and len(plan) == 150, "Unregistered paced panel")
    design.write(out / "design.csv", plan)
    data = {k: v for k, v in sources.items() if k in keys}
    (out / "sources.json").write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    mode, origin, out = sys.argv[1:]
    {"design": emit, "stage": stage}[mode](Path(origin), Path(out))

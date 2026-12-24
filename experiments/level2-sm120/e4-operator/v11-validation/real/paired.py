"""Supplementary matched-buffer check for the AX split/pace comparison."""

import json
from pathlib import Path
import shutil
import sys

import design
import paced


def rows(panel):
    design.check(panel == "paired", "Unknown AX sensitivity panel")
    for p in paced.rows("paced"):
        if p["profile"] == "ax":
            yield p


def stage(base, out):
    paced.stage(base, out)
    source = out / "measure.py"
    text = source.read_text()
    old = 'min(v[0]["fan"] for v in cases[key].values())'
    design.check(text.count(old) == 1, "Unexpected allocation")
    text = text.replace(old, "2")
    text = text.replace("from paced import geometry, rows",
                        "from paced import geometry\nfrom paired import rows")
    source.write_text(text)
    shutil.copyfile(__file__, out / "paired.py")


def emit(design_dir, out):
    out.mkdir(parents=True)
    plan = list(rows("paired"))
    sources = json.loads((design_dir / "sources.json").read_bytes())
    keys = {v["key"] for v in plan}
    design.check(len(keys) == 1 and len(plan) == 30, "Incomplete AX comparison")
    design.write(out / "design.csv", plan)
    data = {k: v for k, v in sources.items() if k in keys}
    (out / "sources.json").write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    mode, origin, out = sys.argv[1:]
    {"design": emit, "stage": stage}[mode](Path(origin), Path(out))

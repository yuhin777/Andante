"""Generate a separate 64 CTA x 2 warp acquisition from the immutable 8 x 16 one."""

from pathlib import Path
import shutil
import sys

import design


def rows(panel):
    design.check(panel == "wide", "Wrong geometry")
    for p in design.rows("test"):
        if p["deep"] and p["state"] == "cold":
            yield dict(p, n_i=64, warps=2)


def stage(base, out):
    """Keep kernel work, order, instrumentation and deadlines identical per warp."""
    out.mkdir(parents=True)
    recipes = {
        "measure.py": ("7694cf9331207980cb59ca7d41fb6f1e82bf9e5c45c1440817377913254b8473", (
            ("geometry, groups, rows", "geometry, groups\nfrom wide import rows"),
            ("raw[t//16*16]", "raw[t//2*2]"), ("raw[::16]", "raw[::2]"))),
        "proxy.cu": ("d22a2446aeb18a98e45e12743878e449b984afe06edee8efb8eda5168c4e1bc5", (
            ("sixteen such", "two such"), ("__launch_bounds__(512)", "__launch_bounds__(64)"),
            ("blockIdx.x*16", "blockIdx.x*2"), ("index_reader,512,0", "index_reader,64,0"),
            ("index_reader<<<8,512", "index_reader<<<64,64"))),
    }
    for name, (digest, changes) in recipes.items():
        design.check(design.sha(base / name) == digest, "Unexpected source version")
        text = (base / name).read_text()
        for old, new in changes:
            design.check(text.count(old) == 1, "Ambiguous geometry edit")
            text = text.replace(old, new)
        (out / name).write_text(text)
    for name in ("consumer.py", "design.py", "run.sh"):
        shutil.copyfile(base / name, out / name)
    shutil.copyfile(__file__, out / "wide.py")
    shutil.copytree(base / "bundle", out / "bundle")


def emit(design_dir, out):
    import json
    out.mkdir(parents=True)
    plan = list(rows("wide"))
    sources = json.loads((design_dir / "sources.json").read_bytes())
    keys = {v["key"] for v in plan}
    design.check(len(keys) == 5 and len(plan) == 225, "Unregistered wide panel")
    design.write(out / "design.csv", plan)
    data = {k: v for k, v in sources.items() if k in keys}
    (out / "sources.json").write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    mode, origin, out = sys.argv[1:]
    {"design": emit, "stage": stage}[mode](Path(origin), Path(out))

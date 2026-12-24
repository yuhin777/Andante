"""Two waves of interleaved histories on the original scanner resources."""

import json
from pathlib import Path
import shutil
import sys

import design


def rows(panel):
    design.check(panel == "split", "Wrong issue order")
    for p in design.rows("test"):
        if p["deep"] and p["state"] == "cold":
            delay = (p["length"] // p["ratio"] // 16) * 512 * 1000 // 2730
            yield dict(p, split_delay_ns=delay)


def stage(base, out):
    """Raw warp order remains the census order. Only K reads get a second wave."""
    out.mkdir(parents=True)
    recipes = {
        "measure.py": ("7694cf9331207980cb59ca7d41fb6f1e82bf9e5c45c1440817377913254b8473", (
            ("geometry, groups, rows", "geometry, groups\nfrom split import rows"),)),
        "proxy.cu": ("d22a2446aeb18a98e45e12743878e449b984afe06edee8efb8eda5168c4e1bc5", (
            ("unsigned t=blockIdx.x*16 + threadIdx.x/32, lane=threadIdx.x%32;",
             "unsigned raw_t=blockIdx.x*16 + threadIdx.x/32, lane=threadIdx.x%32;\n"
             "  unsigned t=2*(raw_t%64)+raw_t/64;"),
            ("ns begin=now_ns();",
             "if (!math_ns && raw_t>=64) {\n"
             "    ns delay=ns(length/ratio/16)*512*1000/2730;\n"
             "    wait_ns(now_ns()+delay);\n"
             "  }\n"
             "  ns begin=now_ns();"),
            ("trace+8*t", "trace+8*raw_t"))),
    }
    for name, (digest, changes) in recipes.items():
        design.check(design.sha(base / name) == digest, "Unexpected source version")
        text = (base / name).read_text()
        for old, new in changes:
            design.check(text.count(old) == 1, "Ambiguous issue edit")
            text = text.replace(old, new)
        (out / name).write_text(text)
    for name in ("consumer.py", "design.py", "run.sh"):
        shutil.copyfile(base / name, out / name)
    shutil.copyfile(__file__, out / "split.py")
    shutil.copytree(base / "bundle", out / "bundle")


def emit(design_dir, out):
    out.mkdir(parents=True)
    plan = list(rows("split"))
    sources = json.loads((design_dir / "sources.json").read_bytes())
    keys = {v["key"] for v in plan}
    design.check(len(keys) == 5 and len(plan) == 225, "Unregistered split panel")
    design.write(out / "design.csv", plan)
    data = {k: v for k, v in sources.items() if k in keys}
    (out / "sources.json").write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    mode, origin, out = sys.argv[1:]
    {"design": emit, "stage": stage}[mode](Path(origin), Path(out))

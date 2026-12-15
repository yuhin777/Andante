"""Stage and run an ASAP7 floorplan sensitivity screen."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
GROUPS = {"first": ("held_mask", "quad", "direct"), "selected": ("direct_three", "quad_three")}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stage(src, dest, group, route):
    assert group in GROUPS
    dest.mkdir()
    for p in (HERE/"place.py", HERE/"place.tcl", src/"technology.py", src/"reference.json"):
        shutil.copy(p, dest)
    (dest/"group").write_text(group)
    if route:
        (dest/"route").write_text("1")
    for name in GROUPS[group]:
        net = Path(str(src)+".reports")/"artifacts/reports"/name/"local8/netlist.v.gz"
        shutil.copyfile(net, dest/(name+".v.gz"))
    (dest/"lock.json").write_text(json.dumps({p.name:sha(p) for p in dest.iterdir()}))


def run():
    from technology import audit, same_technology, STA
    out = Path("reports")
    out.mkdir()
    assert all(sha(Path(k)) == v for k,v in json.loads(Path("lock.json").read_bytes()).items())
    shutil.copy("lock.json", out)
    work = Path("work")
    work.mkdir()
    assert same_technology(audit(out,work), json.loads(Path("reference.json").read_bytes()))
    group = Path("group").read_text()
    route = Path("route").is_file()
    for name in GROUPS[group]:
        Path(name+".v").write_bytes(gzip.decompress(Path(name+".v.gz").read_bytes()))
        for style in (("opposite", "beside") if group=="first" else ("opposite","beside","mirror")):
            f = out/(name+"-"+style)
            f.mkdir()
            log = f/"place.log"
            with log.open("w") as s:
                p = subprocess.run([STA.with_name("openroad"), "-no_init", "-threads", "2",
                                    "-exit", "place.tcl"], stdout=s, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, ARCH=name, STYLE=style, ROUTE_STUDY=str(int(route))))
            print(name, style, p.returncode, log.read_text()[-600:], flush=True)
            if p.returncode or "PLACED" not in log.read_text():
                (out/"incomplete").write_text(str(f))
                raise RuntimeError(f"Placement failed at {f}")
            if route:
                with gzip.open(f/"gr.spef.gz", "wb") as stream:
                    stream.write((f/"gr.spef").read_bytes())
                (f/"gr.spef").unlink()
            with gzip.open(f/"placed.def.gz","wb") as stream:
                stream.write((f/"placed.def").read_bytes())
            (f/"placed.def").unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("args", type=Path, nargs="*")
    p.add_argument("--group", choices=GROUPS, default="first")
    p.add_argument("--route", action="store_true")
    a = p.parse_args()
    if a.args:
        stage(*a.args, a.group, a.route)
    else:
        run()

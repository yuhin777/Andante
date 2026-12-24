"""Create a throwaway V11 build. Reject unexpected originals and never edit tracked files."""
from pathlib import Path
import argparse
import hashlib
import shutil

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]


def once(s, before, after):
    if s.count(before)!=1:
        raise ValueError(before)
    return s.replace(before,after)


def grid(out):
    # Include this model only in an isolated build. Preserve the original
    # per-step scheduling, store reservation, accounting and cache replay.
    runtime=out/"sm120/model/runtime"
    path=runtime/"grid.hpp"
    text=(ROOT/"sm120/model/runtime/grid.hpp").read_text()
    text=once(text, "struct GridService {", """struct GridService {
  double cross=0, stalled=0, dram_boost=0, slow_i=0, slow_a=0;
  int port=0;
  double common_cycles=0;
""")
    text=once(text,"const double b = base + extra;",
              """const double b = (base + extra) * (overlap ? 1 + dram_boost : 1);
    const double joint_y=y * (overlap ? 1 + dram_boost : 1);""")
    text=once(text,"const auto [f, g] = private_ports",
              "const auto hard = private_ports")
    text=once(text,"grants(x / (load.l2 - w), y / (load.dram - w)",
              "grants(x / (load.l2 - w), joint_y / (load.dram - w)")
    text=once(text,"    require(f >= 0 && g >= 0", """    auto [f,g]=Coincidence::bound(hard,x/(load.l2-w),joint_y/(load.dram-w),
                                     a/(load.l2-w),b/(load.dram-w),cross,port);
    if (overlap && !private_ports) {
      f*=1-stalled-slow_i; g*=1-stalled-slow_a;
    }
    require(f >= 0 && g >= 0""")
    text=once(text,"require(std::isfinite(dt) && dt >= 0);",
              "require(std::isfinite(dt) && dt >= 0);\n    if(overlap) common_cycles+=dt;")
    text=text.replace("y * f + b * g","joint_y * f + b * g")
    text=once(text,"scan_dram += dt * y * f;","scan_dram += dt * joint_y * f;")
    if "joint_y * f + b * g" not in text:
        raise ValueError("Missing accounting")
    path.write_text('#include "coincidence.hpp"\n'+text)
    shutil.copyfile(HERE/"coincidence.hpp",runtime/"coincidence.hpp")


def stage(dest):
    dest.mkdir(parents=True,exist_ok=False)
    for sub in ("runtime","v11"):
        source=ROOT/"sm120/model"/sub
        block=dest/"sm120/model"/sub
        block.mkdir(parents=True)
        for header in source.glob("*.hpp"):
            shutil.copyfile(header,block/header.name)
    grid(dest)
    shutil.copyfile(HERE/"project.cpp",dest/"project.cpp")
    files=sorted(f for f in dest.rglob("*") if f.is_file())
    with (dest/"inputs.sha256").open("x") as g:
        for f in files:
            print(hashlib.sha256(f.read_bytes()).hexdigest(),"",f.relative_to(dest),file=g)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("destination",type=Path)
    stage(ap.parse_args().destination)

"""Check the production D32 slice in isolation."""
import argparse
import json
from pathlib import Path
import subprocess

from quad_vectors import require, sha, slices

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
RTL = REPO / "openbpu4/rtl"
D32 = RTL / "folded/openbpu4_cim_d32.sv"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def check(out):
    out.mkdir(parents=True)

    def run(name, args, expect=None):
        with (out / (name + ".log")).open("w") as log:
            subprocess.run(args, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
        if expect:
            lines = (out / (name + ".log")).read_text().splitlines()
            require(expect in lines, name + " missing complete result")
            print(expect, flush=True)

    counts = slices(out)
    save(out / "slice.json", dict(rtl=sha(D32), counts=counts))
    run("compile_slice", ["iverilog", "-g2012", "-s", "tb_quad", "-o", "quad.vvp",
                          D32, HERE / "tb_quad.sv"])
    run("slice", ["vvp", "quad.vvp"],
        f"PASS quad cycles={counts['cycles']} live={counts['observed']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new build directory")
    check(parser.parse_args().out.resolve())

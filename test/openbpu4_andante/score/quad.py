"""Check the production slice alone or compare two scorers on frozen E12 data."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "experiments/level3-rtl/e13-ppa/v2/cim_d32/macro"))
from prepare import FPU, RTL, SCORE, require, save, sha
from stimulus import scorer, slices


def check(out, e13, jobs):
    out.mkdir(parents=True)

    def run(name, args, expect=None):
        with (out / (name + ".log")).open("w") as log:
            subprocess.run(args, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
        if expect:
            lines = (out / (name + ".log")).read_text().splitlines()
            require(expect in lines, name + " missing complete result")
            print(expect, flush=True)

    source = REPO / RTL
    text = source.read_text()
    # Icarus can compile the real slice without parsing the Vortex packages.
    start = text.index("module openbpu4_fold_score_slice ")
    end = text.index("endmodule", start) + len("endmodule")
    (out / "slice.sv").write_text(text[start:end] + "\n")
    counts = slices(out)
    save(out / "slice.json", dict(rtl=sha(source), counts=counts))
    run("compile_slice", ["iverilog", "-g2012", "-s", "tb_quad", "-o", "quad.vvp",
                          "slice.sv", HERE / "tb_quad.sv"])
    run("slice", ["vvp", "quad.vvp"],
        f"PASS quad cycles={counts['cycles']} live={counts['observed']}")
    if e13 is None:
        return

    design = e13 / "20261214-v2-c12-integration/cluster-c12/design"
    frozen = design / RTL
    fpu = design / "VortexFPU.sv"
    require(sha(frozen) == SCORE and sha(fpu) == FPU, "Frozen scorer or FPU changed")
    # Rename all three reference modules together, including their instances.
    old = frozen.read_text().replace("openbpu4_fold_score", "frozen_fold_score")
    (out / "reference.sv").write_text(old)
    stats = scorer(e13, out)
    save(out / "pair.json", dict(rtl=sha(source), frozen=SCORE, fpu=FPU, counts=stats))
    run("compile_pair", ["verilator", "--binary", "--assert", "--timing", "-j", str(jobs),
                         "--top-module", "tb_pair", fpu, "reference.sv", source, HERE / "tb_pair.sv"])
    run("pair", ["./obj_dir/Vtb_pair"], f"PASS paired score cycles={stats['cycles']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new build directory")
    parser.add_argument("--e13", type=Path, help="E13 results root for the additional paired run")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    check(args.out.resolve(), args.e13.resolve() if args.e13 else None, args.jobs)

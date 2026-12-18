"""Check the production slice alone or compare two scorers on frozen E12 data."""
import argparse
import json
from pathlib import Path
import subprocess

from quad_inputs import require, sha
from quad_vectors import scorer, slices

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
RTL = REPO / "openbpu4/rtl"
D32 = RTL / "folded/openbpu4_cim_d32.sv"
# Pin the reference design only. The candidate is always built from this checkout.
SCORE = "9e91af06d8f1567ca09ca668344fc1e8719c70711caff573af2a086f372a2dad"
FPU = "d361da140e43d13ab5a58ab79be93aa14f89909684ef1b3c143a046b3d206cb8"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def check(out, e13, jobs):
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
    if e13 is None:
        return

    design = e13 / "20261214-v2-c12-integration/cluster-c12/design"
    frozen = design / "rtl/openbpu4/folded/openbpu4_fold_score.sv"
    fpu = design / "VortexFPU.sv"
    require(sha(frozen) == SCORE and sha(fpu) == FPU, "Frozen scorer or FPU changed")
    # Rename all three reference modules together, including their instances.
    old = frozen.read_text().replace("openbpu4_fold_score", "frozen_fold_score")
    (out / "reference.sv").write_text(old)
    stats = scorer(e13, out)
    source = RTL / "folded/openbpu4_fold_score.sv"
    deps = [RTL / "core/openbpu4_pkg.sv", RTL / "allegro/dot/blackwell_dot_fp32_pack.sv",
            RTL / "allegro/dot/blackwell_dot_signed_reduce_tree.sv", D32,
            RTL / "folded/openbpu4_cim_k64.sv"]
    save(out / "pair.json", dict(rtl=sha(source), frozen=SCORE, fpu=FPU, counts=stats,
                                 dependencies={p.name: sha(p) for p in deps}))
    run("compile_pair", ["verilator", "--binary", "--assert", "--timing", "-j", str(jobs),
                         "--top-module", "tb_pair", fpu, "reference.sv", *deps,
                         source, HERE / "tb_pair.sv"])
    run("pair", ["./obj_dir/Vtb_pair"], f"PASS paired score cycles={stats['cycles']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new build directory")
    parser.add_argument("--e13", type=Path, help="E13 results root for the additional paired run")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    check(args.out.resolve(), args.e13.resolve() if args.e13 else None, args.jobs)

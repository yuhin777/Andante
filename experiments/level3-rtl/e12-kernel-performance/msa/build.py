"""Build MSA replay tools and bind their input files to the resulting executable."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
RTL = "rtl/openbpu4/baseline/files.f"
FPU_SCRIPT = "integration/openbpu4/baseline/prepare-fpu.sh"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def inputs(kind):
    names = ["msa.h", "build.py"]
    if kind == "fixture":
        names += ["fixture.cpp", "attention_ref.h"]
        paths = ["integration/vortex/msa/stable_exp.h"]
    else:
        names += ["tb_msa.sv", "sim.cpp"]
        paths = [RTL, *Path(REPO / RTL).read_text().split()]
    return {str(p.relative_to(REPO)): sha(p) for p in
            [*(HERE / name for name in names), *(REPO / name for name in paths)]}


def version(executable):
    return subprocess.check_output([executable, "--version"], text=True).splitlines()[0]


def build(kind, output, cores=None, idx=None):
    output.mkdir(exist_ok=True, parents=True)
    cc = os.environ.get("CXX", "g++")
    source = inputs(kind)
    common = dict(inputs=source, compiler=version(cc), host=platform.node())
    with tempfile.TemporaryDirectory(dir=output) as staging:
        tmp = Path(staging)
        if kind == "fixture":
            flags = ["-std=c++17", "-O3", "-march=native", "-ffp-contract=off",
                     "-Wall", "-Wextra", "-Werror"]
            product = tmp / "fixture"
            subprocess.run([cc, *flags, HERE / "fixture.cpp", "-o", product], check=True)
            common["flags"] = flags
            receipt = dict(common=common)
            dest = output / "fixture"
        else:
            subprocess.run([REPO / FPU_SCRIPT, "--if-needed"], env={**os.environ, "OB4_BUILD": str(output)},
                           cwd=REPO, check=True)
            fpu = output / "VortexFPU.sv"
            p, l2 = (2, 131072) if cores == 2 else (4, 262144)
            flags = ["--cc", "--assert", "-O3", "--output-split", "20000",
                     "--output-split-cfuncs", "400", "--top-module", "tb_msa"]
            common.update(fpu=sha(fpu), verilator=version("verilator"), flags=flags,
                          cflags=["-std=c++17", "-march=native"], opt_fast="-O3")
            cflags = " ".join([*common["cflags"], f"-DCORES={cores}", f"-DIDX={idx}"])
            # A clean object directory ties this receipt to this compilation even
            # when the destination held an older binary or backdated sources.
            subprocess.run(["verilator", *flags, "--Mdir", tmp, f"-GNUM_CORES={cores}",
                            f"-GDOT_P={p}", f"-GL2_BYTES={l2}", f"-GENABLE_IDX=1'b{idx}",
                            fpu, "-f", RTL, HERE / "tb_msa.sv", "--exe", HERE / "sim.cpp",
                            "-CFLAGS", cflags], cwd=REPO, check=True)
            subprocess.run(["make", "-C", tmp, "-f", "Vtb_msa.mk", "-j", os.environ.get("JOBS", "8"),
                            f"CXX={cc}", f"LINK={cc}", "OPT_FAST=-O3", "Vtb_msa"], check=True)
            if sha(fpu) != common["fpu"]:
                raise ValueError("packaged FPU changed during compilation")
            product = tmp / "Vtb_msa"
            dest = output / "obj/Vtb_msa"
            receipt = dict(common=common, config=f"c{cores}i{idx}", dot_p=p, l2_bytes=l2)
        if source != inputs(kind):
            raise ValueError(f"{kind} inputs changed during compilation")
        receipt["executable"] = sha(product)
        record = tmp / "receipt.json"
        record.write_text(json.dumps(receipt, indent=2) + "\n")
        dest.parent.mkdir(exist_ok=True)
        product.replace(dest)
        record.replace(output / f"{kind}.json")


def records(build_dir, config):
    """Authenticate the binaries before running them against the current checkout."""
    result = {}
    for kind, path, binary in (
        ("fixture", build_dir / "fixture.json", build_dir / "fixture"),
        ("simulator", build_dir / config / "simulator.json", build_dir / config / "obj/Vtb_msa"),
    ):
        if not path.is_file():
            raise ValueError(f"missing compile-time record {path}; rebuild the {kind}")
        record = json.loads(path.read_text())
        if sha(binary) != record["executable"] or inputs(kind) != record["common"]["inputs"]:
            raise ValueError(f"stale {kind} binary or source inputs: {binary}")
        if kind == "simulator" and record["config"] != config:
            raise ValueError(f"wrong simulator configuration for {binary}")
        result[kind] = record
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    kinds = parser.add_subparsers(dest="kind", required=True)
    kinds.add_parser("fixture").add_argument("output", type=Path)
    sim = kinds.add_parser("simulator")
    sim.add_argument("output", type=Path)
    sim.add_argument("cores", choices=(1, 2, 4), type=int)
    sim.add_argument("idx", choices=(0, 1), type=int)
    args = parser.parse_args()
    build(args.kind, args.output.resolve(), getattr(args, "cores", None), getattr(args, "idx", None))


if __name__ == "__main__":
    main()

"""Stage the C12 and Quad alternatives under one controller and engine boundary."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "openbpu4/asic"))
import flow


def legacy_adapter(source, current):
    """Substitute the current SRAM adapters while keeping both C12 K stages."""

    def splice(text, left, right, replacement):
        start = text.index(left)
        end = text.index(right, start + len(left))
        return text[:start] + replacement + text[end:]

    def extract(left, right):
        start = current.index(left)
        return current[start : current.index(right, start + len(left))]

    source = splice(
        source,
        "  logic [63:0] metadata",
        "  logic [31:0] ks_q",
        extract("  logic [63:0] meta_q", "  logic [31:0] ks_q"),
    )
    source = splice(
        source,
        "    if (scale_wr_i) metadata",
        "    weight_q <=",
        extract("    if (!meta_wr && live_o) ks_q", "    weight_q <="),
    )
    source = splice(
        source,
        "  logic [127:0] rows",
        "  logic signed [8:0] term_q",
        extract("  logic [127:0] resident_q, key_q", "  wire signed [8:0] term"),
    )
    return splice(
        source,
        "    if (write_i) rows[addr_i]",
        "    for (int i = 0; i < 32; i++)",
        "    if (!write_i && read_i) key_q <= key_i;\n",
    )


def stage(out, fpu, sha256, banks):
    if flow.digest(fpu) != sha256:
        raise ValueError("Incorrect FPU digest")
    old = subprocess.check_output(
        ["git", "show", "openbpu4/c12:rtl/openbpu4/folded/openbpu4_fold_score.sv"],
        cwd=ROOT,
    ).decode()
    out = out.resolve()
    out.mkdir()
    shutil.copyfile(HERE / "map_pair.py", out / "map_pair.py")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        rtl = root / "openbpu4/rtl"
        shutil.copytree(ROOT / "openbpu4/rtl", rtl)
        shutil.copytree(ROOT / "openbpu4/tools", root / "openbpu4/tools")
        score = rtl / "folded/openbpu4_fold_score.sv"
        quad = score.read_text()
        boundary = "openbpu4_fold_boundary.sv"
        shutil.copyfile(HERE / "trace" / boundary, score.parent / boundary)
        manifest = rtl / "files.f"
        manifest.write_text(
            manifest.read_text().rstrip() + "\nopenbpu4/rtl/folded/" + boundary + "\n"
        )
        normal = flow.overlay
        adapted = legacy_adapter(old, normal(score))
        original = flow.TARGETS["engine"]
        try:
            flow.TARGETS["engine"] = ("fold_boundary", {}, flow.PRIVATE)
            for arm in ("c12", "quad"):
                score.write_text(old if arm == "c12" else quad)
                flow.overlay = lambda path: (
                    adapted if arm == "c12" and path == score else normal(path)
                )
                flow.stage(
                    out / arm,
                    "engine",
                    "andante",
                    fpu,
                    banks,
                    "nominal",
                    3333,
                    True,
                    sha256,
                    root,
                )
        finally:
            flow.overlay = normal
            flow.TARGETS["engine"] = original
    a, b = [
        json.loads((out / arm / "inputs.json").read_bytes()) for arm in ("c12", "quad")
    ]
    if a.keys() != b.keys() or {k for k in a if a[k] != b[k]} != {
        "build.json",
        "bound/openbpu4_fold_score.sv",
    }:
        raise ValueError("The two mapping inputs differ beyond the scorer")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("fpu", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("banks", type=Path)
    stage(**vars(parser.parse_args()))

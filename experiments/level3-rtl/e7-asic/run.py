"""Stage both current OpenBPU4 clusters and screen their pre-layout cost."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from paired import ARMS, ROOT, digest, fresh, load, provenance, require, rtl_hashes, run, save, table

ASIC = ROOT / "openbpu4/asic"
sys.path.insert(0, str(ASIC))
import flow
import memory

PERIOD = 3333
PY = sys.executable


def stage(output, banks, fpu=None, fpu_sha256=None):
    model = load(banks)
    memory.validate(model)
    if (fpu is None) != (fpu_sha256 is None):
        raise ValueError("Supply a prepared FPU and its trusted SHA-256 together")
    out = fresh(output)
    provenance(out)
    for arm in ARMS:
        # Generate the FPU once when a verified copy was not supplied.
        job = out / arm
        flow.stage(job, "cluster", arm, fpu, banks, "nominal", PERIOD, True, fpu_sha256)
        fpu = job / "VortexFPU.sv"
        fpu_sha256 = digest(fpu)
    catalog = out / "native/bound/banks.json"
    require(load(catalog) == model, "Changed SRAM catalog")
    save(out / "pair.json", dict(fpu=fpu_sha256, banks=digest(catalog),
                                  inputs={a: digest(out / a / "inputs.json") for a in ARMS}))
    check(out)
    return out


def check(out):
    """Check original and bound sources before invoking a staged tool."""
    rtl = rtl_hashes()
    require(load(out / "source.json")["rtl"] == rtl, "Different RTL inventory or content")
    pair = load(out / "pair.json")
    for arm in ARMS:
        job = out / arm
        require(digest(job / "inputs.json") == pair["inputs"][arm], "Changed input inventory")
        build = load(job / "build.json")
        require(build["arm"] == arm and build["target"] == "cluster" and
                build["period_ps"] == PERIOD and build["case"] == "nominal" and build["buffered"] and
                build["banks"] == flow.profile("cluster", arm)["banks"], f"Wrong {arm} profile")
        require(digest(job / "VortexFPU.sv") == pair["fpu"] and
                digest(job / "bound/banks.json") == pair["banks"], "Unmatched FPU or SRAM model")
        require(build["filelist_sha256"] == rtl["openbpu4/rtl/files.f"], "Different file list")
        for src, sha in rtl.items():
            if src.endswith("files.f"):
                continue
            overlay = build["overlays"].get(Path(src).stem)
            if overlay:
                require(overlay["path"] == src and overlay["original"] == sha and
                        digest(job / "bound" / Path(src).name) == overlay["bound"], src)
            else:
                require(digest(job / src) == sha, src)
        run(PY, "flow.py", "verify", cwd=job)


def screen(out):
    rows = []
    for arm, title in ARMS.items():
        job = out / arm
        final = job / "closed"
        run(PY, "flow.py", "run", cwd=job)
        run(PY, "flow.py", "close", final, cwd=job)
        area = load(final / "reports/summary.json")
        closure = load(final / "reports/closure.json")
        after = closure["after"]
        netlist = digest(final / "work/netlist.v")
        require(netlist == closure["netlist_sha256"] == area["netlist_sha256"] and
                after["period_ps"] == PERIOD and after["passed"] and
                area["banks"] == load(job / "build.json")["banks"], f"Invalid {arm} closure")
        timing = after["timing_ps"]
        rows.append(dict(architecture=title, netlist_sha256=netlist, period_ps=PERIOD,
                         area_mm2=area["combined_um2"] / 1e6, banks=sum(area["banks"].values()),
                         setup_ps=timing["worst_slack_max"], hold_ps=timing["worst_slack_min"]))
    table(out / "summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("check", help="Recheck a staged pair without synthesis").add_argument("pair", type=Path)
    for name in ("stage", "run"):
        p = actions.add_parser(name, help="Prepare fresh jobs" if name == "stage" else
                               "Stage, map and time both arms on an ASIC host")
        p.add_argument("output", type=Path)
        p.add_argument("--banks", type=Path, required=True)
        p.add_argument("--fpu", type=Path)
        p.add_argument("--fpu-sha256")
    args = parser.parse_args()
    if args.action == "check":
        check(args.pair)
    else:
        path = stage(args.output, args.banks, args.fpu, args.fpu_sha256)
        if args.action == "run":
            screen(path)

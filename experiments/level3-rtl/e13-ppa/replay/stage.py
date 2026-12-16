"""Stage an isolated Folded gate replay from the original paired mappings."""

import argparse
import gzip
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "openbpu4/asic"))
from technology import LIBRARIES


def check_interface(folder, summary):
    views = summary["views"]
    tech = json.loads((folder / "reports/technology.json").read_bytes())
    # The technology audit identifies original files, including compressed ones.
    # The summary views instead hash the decompressed Liberty text.
    if sorted(tech["sha256"].values()) != sorted(LIBRARIES.values()):
        raise ValueError("Incompatible cell libraries")
    path = "reports/interface.lib"
    raw = (folder / path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != views[path]:
        raise ValueError("Unverified SRAM interface")
    text = raw.decode()
    pins = [s.strip() for s in text.splitlines() if "direction : input;" in s]
    if (
        "capacitive_load_unit (1, ff);" not in text
        or not pins
        or set(pins) != {"direction : input; capacitance : 1;"}
    ):
        raise ValueError("This replay requires the 1 fF bank input model")
    if summary["bank_service_over_period"]:
        raise ValueError("SRAM service exceeds the mapped period")


def stage(mapping, traces, dest, cases, seeds):
    if len(set(cases)) != len(cases) or len(set(seeds)) != len(seeds):
        raise ValueError("Repeated case or initialization")
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", label) for label in cases):
        raise ValueError("Invalid trace label")
    dest.mkdir(parents=True)
    for file in (
        HERE / "gates.cpp",
        HERE / "evaluate.py",
        ROOT / "openbpu4/asic/technology.py",
    ):
        shutil.copyfile(file, dest / file.name)
    runs = {}
    for arm in ("c12", "quad"):
        folder = mapping / arm
        summary = json.loads((folder / "reports/summary.json").read_bytes())
        check_interface(folder, summary)
        netlist = folder / "netlist.v.gz"
        raw = gzip.decompress(netlist.read_bytes())
        if hashlib.sha256(raw).hexdigest() != summary["netlist_sha256"]:
            raise ValueError(f"{arm} mapping digest mismatch")
        shutil.copyfile(netlist, dest / (arm + ".v.gz"))
        runs[arm] = {
            key: summary[key]
            for key in ("netlist_sha256", "banks", "buffers", "buffers_um2", "bank_um2")
        }
        runs[arm].update(
            {key: summary["logic"][key] for key in ("area_um2", "flops", "cells")}
        )
    for case in cases:
        meta = json.loads((traces / (case + ".json")).read_bytes())
        if (
            meta["name"] != case
            or not 0 < meta["begin"] < meta["end"] <= meta["samples"]
        ):
            raise ValueError("Trace identity or window mismatch")
        raw = (traces / (case + ".hex")).read_bytes()
        if raw.count(b"\n") != meta["samples"]:
            raise ValueError("trace length")
        (dest / (case + ".hex.gz")).write_bytes(
            gzip.compress(raw, compresslevel=3, mtime=0)
        )
        if meta["sha256"] != hashlib.sha256(raw).hexdigest():
            raise ValueError("trace digest mismatch")
        (dest / (case + ".json")).write_text(json.dumps(meta, indent=2) + "\n")
    (dest / "job.json").write_text(
        json.dumps(dict(runs=runs, cases=cases, seeds=seeds), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mapping", type=Path)
    p.add_argument("traces", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--cases",
        nargs="+",
        help="Trace basenames in TRACES, for example tiny merge full-csa idle",
        default=["tiny", "merge"],
    )
    p.add_argument("--seeds", nargs="+", type=int, choices=(0, 1), default=[0])
    stage(**vars(p.parse_args()))

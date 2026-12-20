"""Prepare, verify and time the full cluster on one common clock."""


import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ASIC = HERE.parent
sys.path.insert(0, str(ASIC))

from graph import require, source
import repair
from technology import IMAGE_ROOT, LIBRARIES, NLDM, ORFS, STA, digest, libraries, save
import c2


PERIOD = 3333
SEPARATOR = b"\nendmodule\n"


def read(path):
    return json.loads(path.read_bytes())


def fragments(stream):
    """Bound memory to one large module plus a read block, preserving all bytes."""
    pending = b""
    for data in iter(lambda:stream.read(4 << 20), b""):
        blocks = (pending + data).split(SEPARATOR)
        pending = blocks.pop()
        for raw in blocks:
            yield raw + SEPARATOR
    yield pending


def design(reports, arm=None):
    ref = read(reports/"summary.json")
    closure = read(reports/"closure.json")
    tech = read(reports/"technology.json")
    require(closure["netlist_sha256"] == ref["netlist_sha256"] and
            closure["parent_sha256"] == ref["parent_sha256"], "Stale cluster repair")
    require(closure["after"]["passed"] and closure["after"]["period_ps"] == PERIOD
            and not ref["bank_service_over_period"],
            "Unexpected cluster or SRAM timing contract")
    require(set(tech["sha256"].values()) == set(LIBRARIES.values()), "Wrong ASAP7 views")
    paired = bool(ref["banks"].get("query"))
    require(c2.TOP in ref["logic"]["hierarchy"] and
            ref["banks"].get("query", 0) == (8 if paired else 0) and
            (arm is None or paired == (arm == "andante")), "Wrong cluster arm")
    for counts in (ref["logic"]["cell_counts"], ref["repair_cells"]):
        require(not any(k.startswith("ICG") and n for k, n in counts.items()),
                "Expected a common-clock parent")
    return ref, tech, paired


def convert(stream, paired, *, sink=None, reverse=None):
    """Map into sink, or undo logged edits and rederive them from the parent."""
    require((sink is None) != (reverse is None), "Choose map or verify")
    logged = defaultdict(list)
    for edit in reverse or ():
        logged[edit[0]].append(edit)
    parent, replay = sha256(), sha256()
    edits = []
    scorers, slices = set(), set()
    for part in fragments(stream):
        before = after = part
        match = c2.TAG.search(part)
        if match:
            name = match[1].decode()
            require(paired and name not in scorers | slices, f"Unexpected scorer {name}")
            if c2.SCORER.fullmatch(name):
                scorers.add(name)
            else:
                require(c2.SLICE.fullmatch(name), "Unexpected D32 path "+name)
                slices.add(name)
            raw = part.decode()
            if reverse is not None:
                raw = c2.resize(raw, logged[name], reverse=True)
            tuned, changes = c2.select(raw, name)
            before, after = raw.encode(), tuned.encode()
            if reverse is None:
                require(c2.resize(tuned, changes, reverse=True) == raw, "Non-sizing change")
            else:
                require(after == part, "Unexpected selector sizing")
            edits.extend(changes)
        parent.update(before)
        replay.update(after)
        if sink is not None:
            sink.write(after)
    require((len(scorers), len(slices)) == ((2, 8) if paired else (0, 0)),
            "Incomplete scorer coverage")
    return dict(parent_sha256=parent.hexdigest(), replay_sha256=replay.hexdigest(),
                changes=[list(row) for row in edits])


def prepare(args):
    ref, tech, paired = design(args.reports, args.arm)
    args.out.mkdir(parents=True)
    with source(args.netlist) as stream, gzip.GzipFile(
            args.out/"replay.v.gz", "wb", 1, mtime=0) as sink:
        record = convert(stream, paired, sink=sink)
    require(record["parent_sha256"] == ref["netlist_sha256"], "Unrecognized repair netlist")
    summary = c2.bill(ref, tech, record["changes"], record["replay_sha256"])
    save(args.out/"selector.json", record)
    save(args.out/"summary.json", summary)
    print(args.arm, len(record["changes"]), "cell edits", record["replay_sha256"], flush=True)


def check(out, reports):
    ref, tech, paired = design(reports)
    record = read(out/"selector.json")
    with gzip.open(out/"replay.v.gz", "rb") as stream:
        actual = convert(stream, paired, reverse=record["changes"])
    require(actual == record, "Wrong netlist digest or selector edits")
    require(actual["parent_sha256"] == ref["netlist_sha256"], "Restoration failed")
    expected = c2.bill(ref, tech, actual["changes"], actual["replay_sha256"])
    require(read(out/"summary.json") == expected, "Wrong cell bill")
    print("Verified cluster", actual["replay_sha256"], flush=True)
    return actual["replay_sha256"]


def qualification(args, root, mode):
    """The same parent Liberty, I/O budgets and full screening as generic repair."""
    reports = root/"reports"
    dest = args.out/mode
    dest.mkdir()
    reports.mkdir()
    for file in ("banks.tcl","interface.lib","technology.json"):
        shutil.copyfile(args.reports/file, reports/file)
    shutil.copyfile(args.out/"summary.json", reports/"summary.json")
    summary = read(reports/"summary.json")
    for name, value in summary["views"].items():
        require(digest(root/name) == value, "Changed STA view "+name)
    for name in ("constraints.tcl", "read.tcl", "timing.tcl"):
        shutil.copyfile(ASIC/name, root/name)
    if mode == "propagated":
        with (root/"constraints.tcl").open("a") as f:
            f.write("\nset_input_transition 20 [get_ports clk]\n"
                    "set_propagated_clock [get_clocks core]\n")
    for script in root.glob("*.tcl"):
        shutil.copyfile(script, dest/script.name)
    exe = digest(STA)
    require(exe == read(reports/"technology.json")["tools"][str(IMAGE_ROOT/STA.relative_to(ORFS))],
            "OpenSTA build mismatch")
    env = dict(os.environ, TOP=c2.TOP, HAS_BANKS="1", PERIOD_PS=str(PERIOD))
    try:
        with (reports/"sta.log").open("w") as log:
            subprocess.run([STA, "-no_init", "-exit", "timing.tcl"], cwd=root, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        screen, _, _, _ = repair.screen(reports, PERIOD, repair.limits(root/"work"))
        save(reports/"sta.json", repair.receipt(reports))
        data = dict(mode=mode, netlist_sha256=summary["netlist_sha256"],
                    sta_sha256=exe, screening=screen,
                    scripts={f.name:digest(f) for f in dest.glob("*.tcl")},
                    reports={f.name:digest(f) for f in reports.iterdir()})
        save(dest/"sta.json", data)
        print(mode, screen["timing_ps"], flush=True)
        return data
    finally:
        shutil.move(str(reports), str(dest/"reports"))


def analyze(args):
    verified = check(args.out, args.reports)
    modes = ("ideal", "propagated") if args.mode == "both" else (args.mode,)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        work = root/"work"
        work.mkdir()
        libraries(NLDM, work)
        with gzip.open(args.out/"replay.v.gz", "rb") as src, (work/"netlist.v").open("wb") as f:
            shutil.copyfileobj(src, f)
        require(digest(work/"netlist.v") == verified, "Stale cluster design")
        results = {k:qualification(args, root, k) for k in modes}
    require(all(r["screening"]["passed"] for r in results.values()), "Inspect residual timing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    mapper, verify, sta = (sub.add_parser(k) for k in ("map", "verify", "sta"))
    for cmd in (mapper, verify, sta):
        cmd.add_argument("--reports", type=Path, required=True)
        cmd.add_argument("--out", type=Path, required=True)
    mapper.add_argument("--netlist", type=Path, required=True)
    mapper.add_argument("--arm", choices=("native", "andante"), required=True)
    sta.add_argument("--mode", choices=("ideal", "propagated", "both"), default="both")
    args = parser.parse_args()
    if args.step == "map":
        prepare(args)
    elif args.step == "verify":
        check(args.out, args.reports)
    else:
        analyze(args)


if __name__ == "__main__":
    main()

"""Reproduce the two-core ASIC comparison from a sealed set of workload inputs."""

import argparse
import csv
import gzip
import math
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tarfile

HERE = Path(__file__).resolve().parent
REPLAY = HERE.parent / "e13-ppa/replay"
sys.path[:0] = [str(HERE.parent), str(REPLAY / "cluster")]
from paired import ARMS, ROOT, digest, fresh, load, provenance, require, run, save, table, tools
from actb import READY_PERIOD
import compare
import windows
from tables import technology

ASIC = ROOT / "openbpu4/asic"
PY = sys.executable
with (HERE / "inputs.tsv").open() as manifest:
    INPUTS = {row["name"]: (row["sha256"], row["source"])
              for row in csv.DictReader(manifest, delimiter="\t")}
CAPTURE = {"native": ("U", "resident", 22), "andante": ("O", "mixed", 17)}


def pack(results, output):
    """Copy the exact input allowlist. Nothing in the archive is executed or modified."""
    for sha, source in INPUTS.values():
        require(digest(results / source) == sha, f"Changed input: {source}")
    kit = fresh(output)
    for name, (_, source) in INPUTS.items():
        shutil.copyfile(results / source, kit / name)
    check(kit)


def check(kit):
    """Check both capture builds against this checkout before running any tools."""
    for name, (sha, _) in INPUTS.items():
        require(digest(kit / name) == sha, f"Invalid E7 input: {name}")
    manifest = "openbpu4/rtl/files.f"
    rtl = {manifest, *(ROOT / manifest).read_text().splitlines()}
    controls = []
    for arm, (label, _, _) in CAPTURE.items():
        with tarfile.open(kit / f"{arm}.tgz") as bundle:
            def read(name):
                return bundle.extractfile(name).read()

            require({n for n in bundle.getnames() if n.startswith("openbpu4/rtl/")} == rtl,
                    f"{arm}: different RTL inventory")
            for name in rtl:
                require(read(name) == (ROOT / name).read_bytes(), f"{arm}: incompatible {name}")
            require(read("VortexFPU.sv") == (kit / "VortexFPU.sv").read_bytes(), "Different FPU")
            ref = json.loads(read("reference.json"))
            require(ref["arm"] == label, "Wrong capture arm")
            for key, path in (("input", "input.bin"), ("service", "openbpu4/sim/absolute_service.h")):
                require(sha256(read(path)).hexdigest() == ref[key], f"{arm}: {key}")
            mains = {read(n) for n in bundle.getnames() if n.endswith("/main.bin")}
            require(len(mains) == 1 and all(mains), "Different Main binaries")
            controls.append((ref["active_revision"], ref["input"], ref["service"], mains.pop()))
    require(controls[0] == controls[1], "Unmatched captures")
    print("Verified both E7 inputs and RTL", controls[0][0])
    return controls[0][0]


def stage(kit, output):
    """Stage the two common-clock designs without starting a workload."""
    revision = check(kit)
    out = fresh(output)
    provenance(out)
    shutil.copyfile(HERE / "inputs.tsv", out / "inputs.tsv")
    for arm in ARMS:
        work = out / arm
        capture = work / "capture"
        capture.mkdir(parents=True)
        shutil.copyfile(kit / f"{arm}.tgz", capture / "pair.tgz")
        shutil.copyfile(kit / "launch.sh", capture / "launch.sh")
        job = work / "map"
        run(PY, ASIC / "flow.py", "stage", job, "cluster", arm,
            "--banks", kit / "banks.json", "--period-ps", "3333",
            "--fpu", kit / "VortexFPU.sv", "--fpu-sha256", INPUTS["VortexFPU.sv"][0])
        run(PY, "flow.py", "verify", cwd=job)
        save(work / "identity.json", dict(arm=arm, revision=revision))
        shutil.copyfile(kit / "physical.py", work / "physical.py")
    return out


def capture_pair(out, jobs):
    controls = []
    for arm, (label, mode, expected) in CAPTURE.items():
        folder = out / arm / "capture"
        require(digest(folder / "pair.tgz") == INPUTS[arm + ".tgz"][0] and
                digest(folder / "launch.sh") == INPUTS["launch.sh"][0], "Capture changed")
        run("bash", "launch.sh", str(jobs), cwd=folder)
        ev = folder / "evidence"
        ledger = load(ev / "ledger.json")
        require(ledger["arm"] == label and ledger["outputs_verified"] == expected and
                (ev / "oracle.log").read_text().splitlines()[-1].startswith(f"PASS {mode} "),
                f"{arm}: incomplete paired capture")
        controls.append(windows.definition(ev)["control"])
    require(controls[0] == controls[1], "Mismatched workload or service")


def map_cluster(work):
    job, repaired, physical = work / "map", work / "repaired", work / "physical"
    run(PY, "flow.py", "run", cwd=job)
    run(PY, "flow.py", "close", repaired, cwd=job)
    reports = repaired / "reports"
    require(load(reports / "closure.json")["after"]["passed"], "Cluster repair failed")
    clock = ASIC / "frozen/clock.py"
    args = ("--out", physical, "--reports", reports)
    run(PY, clock, "map", *args, "--arm", work.name, "--netlist", repaired / "work/netlist.v")
    run(PY, clock, "sta", *args, "--mode", "both")
    # Preserve the repaired map, the physical graph and the verified activity view.
    mapped = work / "mapped"
    (mapped / "reports").mkdir(parents=True)
    (mapped / "work").mkdir()
    (mapped / "bound").mkdir()
    for name in ("inputs.json", "build.json", "bound/banks.json", "reports/repair.json"):
        shutil.copyfile(repaired / name, mapped / name)
    shutil.copyfile(physical / "summary.json", mapped / "reports/summary.json")
    with gzip.open(physical / "replay.v.gz", "rb") as src, (mapped / "work/netlist.v").open("xb") as dst:
        shutil.copyfileobj(src, dst)
    require(digest(mapped / "work/netlist.v") == load(physical / "summary.json")["netlist_sha256"],
            "The timing and activity views must be identical")


def activity(work):
    src, ev = REPLAY / "cluster", work / "capture/evidence"
    events, mapped = work / "events", work / "mapped"
    run(PY, src / "actb.py", ev, mapped, events, cwd=work)
    banks = runpy.run_path(str(work / "physical.py"))["check"]
    banks((ev / "host.log").read_text(), CAPTURE[work.name][0],
          (events / "pair/banks.tsv").read_text(), "cluster")
    raw, evidence = work / "raw", work / "evidence"
    raw.mkdir()
    (evidence / "prices").mkdir(parents=True)
    net = mapped / "work/netlist.v"
    shutil.copyfile(mapped / "bound/banks.json", work / "banks.json")
    sta = load(work / "physical/propagated/sta.json")["sta_sha256"]
    require(sta == digest(technology.STA), "STA binary changed before pricing")
    for window in ("pair", "stage", "idle"):
        stats = events / window
        trace = stats / "activity.tc"
        run(PY, src / "price.py", events / "pins.json", work / "banks.json", net, trace,
            stats / "measure.json", raw / window, "--sta-sha256", sta, "--width", "@3520000", cwd=work)
        energy = raw / window / "energy.json"
        if window == "pair":
            run(PY, src / "ff_timing.py", net, events / "tables", trace, energy,
                evidence / "timing", cwd=work)
        run(PY, src / "ff_power.py", energy, trace, evidence / "timing", raw / "pair/work/SEQ.lib",
            evidence / "prices" / window, "--window", window, "--detail", cwd=work)
    data = compare.read_arm(work.name, events, evidence / "prices", work / "banks.json")
    save(evidence / "physical.json", data)


def summarize(arm, name, area, sta, data):
    """Use each complete design's own parked clock rate over the full pair."""
    ledger = data["ledgers"]["pair"]
    idle = data["ledgers"]["idle"]
    physical = area["netlist_sha256"]
    require(not any(k.startswith("ICG") for k in
                    (*area["logic"]["cell_counts"], *area.get("repair_cells", {}))),
            "E7 requires an ungated cluster")
    require(data["windows"]["arm"] == arm and
            area["banks"].get("query", 0) == (8 if arm == "andante" else 0) and
            sta["mode"] == "propagated" and sta["netlist_sha256"] == physical and
            sta["screening"]["passed"] and
            all(sta["screening"]["timing_ps"][f"worst_slack_{k}"] >= 0 and
                sta["screening"]["timing_ps"][f"tns_{k}"] == 0 for k in ("min", "max")) and
            ledger["requests"] == 2 and idle["requests"] == 0 and
            idle["steps"] == READY_PERIOD and data["ledgers"]["stage"]["steps"] == data["windows"]["steps"] and
            ledger["period_ps"] == sta["screening"]["period_ps"] == 3333 and
            ledger["steps"] == data["windows"]["total_steps"], "Unmatched pair or timing")
    for phase in ("pair", "stage", "idle"):
        record = data["ledgers"][phase]
        require(record["arm"] == arm and record["window"] == phase and
                record["netlist"] == record.get("physical_netlist", physical) == physical and
                record["pricing"]["sta_sha256"] == sta["sta_sha256"] and
                record["pricing"] == ledger["pricing"] and
                record["graph"] == ledger["graph"] and record["period_ps"] == 3333,
                f"{arm} {phase} uses another graph, clock or corner")
        require(math.isclose(record["time_ms"], record["steps"] * 3333e-9) and
                math.isclose(record["total_mW"] * record["time_ms"], record["total_uJ"]) and
                math.isclose(math.fsum(record["terms_uJ"].values()), record["total_uJ"]),
                f"Inconsistent energy for {arm} {phase}")
    active = ledger["total_mW"] - idle["total_mW"]
    per_request = ledger["time_ms"] / ledger["requests"]
    timing = sta["screening"]["timing_ps"]
    return dict(architecture=name, area_mm2=area["combined_um2"] / 1e6,
                setup_ps=timing["worst_slack_max"], hold_ps=timing["worst_slack_min"],
                pair_cycles=ledger["steps"], active_mW=active,
                active_uJ_per_request=active * per_request,
                total_mW=ledger["total_mW"], idle_mW=idle["total_mW"],
                total_uJ_per_request=ledger["total_uJ"] / ledger["requests"],
                idle_uJ_per_request=idle["total_mW"] * per_request,
                pair_ms=ledger["time_ms"], pair_total_uJ=ledger["total_uJ"],
                pair_active_uJ=active * ledger["time_ms"], netlist_sha256=physical)


def report(out, dest):
    arms, rows = {}, []
    for arm, name in ARMS.items():
        work = out / arm
        physical = work / "physical"
        area = load(physical / "summary.json")
        sta = load(physical / "propagated/sta.json")
        data = load(work / "evidence/physical.json")
        rows.append(summarize(arm, name, area, sta, data))
        arms[arm] = data
    compare.write(dest / "analysis", arms)
    table(dest / "summary.csv", rows)


def execute(kit, output, jobs):
    tools("bash", "python3", "sha256sum", "verilator", "make", "g++", "c++", "gzip", "tar")
    require(sys.platform == "linux" and 0 < jobs <= len(os.sched_getaffinity(0)), "Check Linux CPU allocation")
    for path in (technology.YOSYS, technology.YOSYS.with_name("yosys-abc"), technology.SLANG, technology.STA):
        require(path.is_file(), f"Missing ASIC tool: {path}")
    technology.libraries(technology.NLDM)
    os.environ["OMP_NUM_THREADS"] = "1"
    out = stage(kit, output)
    capture_pair(out, jobs)
    for arm in ARMS:
        map_cluster(out / arm)
        activity(out / arm)
    report(out, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("pack", help="Copy the pinned inputs from the archived e13-ppa/results directory")
    export.add_argument("results", type=Path)
    export.add_argument("kit", type=Path)
    for action, help_text in [
        ("check", "Verify inputs, matching RTL, Main and service"),
        ("stage", "Check inputs and prepare both clusters without simulation or synthesis"),
        ("run", "Capture, map, time and price both clusters on a reserved ASIC host"),
    ]:
        cmd = sub.add_parser(action, help=help_text)
        cmd.add_argument("kit", type=Path)
        if action != "check":
            cmd.add_argument("output", type=Path)
        if action == "run":
            cmd.add_argument("--jobs", type=int, default=1, help="Reserved build CPUs")
    summary = sub.add_parser("report", help="Recompute the common-clock summary from completed evidence")
    summary.add_argument("evidence", type=Path)
    summary.add_argument("destination", type=Path)
    args = parser.parse_args()
    require(__debug__ and not os.environ.get("PYTHONOPTIMIZE"), "Enable Python assertions")
    if args.action == "report":
        report(args.evidence.resolve(), fresh(args.destination))
    elif args.action == "pack":
        pack(args.results, args.kit)
    elif args.action == "check":
        check(args.kit)
    elif args.action == "stage":
        stage(args.kit.resolve(), args.output)
    else:
        execute(args.kit.resolve(), args.output, args.jobs)

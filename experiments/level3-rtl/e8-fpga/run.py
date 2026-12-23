"""Build U250 images, prepare full-head inputs, or run a reserved board explicitly."""

import argparse
import math
import os
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
STREAM = HERE.parent / "e14-fpga/stream"
GEN = HERE.parent / "e12-kernel-performance/stream"
sys.path[:0] = [str(HERE.parent), str(STREAM)]
from paired import ARMS, ROOT, digest, fresh, load, provenance, require, rtl_hashes, run, save, table, tools
from compare import collect
from fixtures import PROFILES, verify

FPGA = ROOT / "openbpu4/fpga"
FAMILIES = {"csa": "csa", "glm": "fp8", "mistral": "fp8", "axk2": "fp8",
            "ernie": "token", "kimi": "token", "dots3": "token"}
CASES = {"csa-88": 2, "kimi-8": 1, "dots3-8": 1}
CASES.update({f"{profile}-{ki}": 6 for ki in (128, 256, 512) for profile in FAMILIES})
MODES = {"native": "native", "serial": "andante", "mixed": "andante"}
SCHEDULES = {"native": "Native", "serial": "Andante Serial", "mixed": "Andante Async"}
MANIFESTS = ("inputs.sha256", "images.json", "host.sha256", "fixture.json")


def resources(path):
    """Sum the four SLR usage columns of the routed, shell-inclusive Vivado report."""
    names = {"CLB LUTs": "luts", "CLB Registers": "registers", "Block RAM Tile": "bram_tiles",
             "URAM": "uram", "DSPs": "dsps"}
    text = path.read_text()
    require(re.search(r"Design State\s*:\s*Routed", text), "Expected routed utilization")
    data = {}
    for line in text.splitlines():
        fields = [s.strip() for s in line.strip("|").split("|")]
        if fields[0] not in names:
            continue
        key = names[fields[0]]
        require(key not in data and len(fields) == 9, "Unexpected SLR table")
        values = list(map(float, fields[1:5]))
        require(all(math.isfinite(x) and x >= 0 for x in values), "Invalid resource count")
        data[key] = sum(values)
    require(len(data) == len(names), "Incomplete SLR utilization")
    return data


def implementation(device):
    rtl = rtl_hashes()
    require(load(device / "source.json")["rtl"] == rtl, "Different checkout and device RTL")
    rows = []
    inputs = []
    for arm, name in ARMS.items():
        root = device / "u250" / arm
        run("sha256sum", "--strict", "--quiet", "-c", "verified.sha256", "route.sha256",
            "xo.sha256", "image.sha256", cwd=root)
        entries = (root / "sources.sha256").read_text().splitlines()
        sources = {path: sha for sha, path in (line.split("  ", 1) for line in entries)}
        require(rtl.items() <= sources.items(), "Image built from different RTL")
        image = load(root / "image.json")
        require(image["verified"] is True and image["arm"] == arm and image["mhz"] == 40
                and image["bank"] == 0 and image["sha256"] == digest(root / "openbpu4.xclbin")
                and image["routed"] == digest(root / "route/routed.dcp"), "Unmatched U250 image")
        inputs.append((image["interface"], digest(root / "sources.sha256"), digest(root / "scripts.sha256")))
        route = root / "route"
        facts = dict(line.split("\t", 1) for line in (route / "clocks.tsv").read_text().splitlines())
        setup, hold = (float(facts["KERNEL_" + key]) for key in ("SETUP", "HOLD"))
        require(facts["DCP_SHA256"] == image["routed"] and facts["CU_TIMED_CORES"] == "0 1" and
                float(facts["KERNEL_PERIOD"]) == 25 and facts["KERNEL_PROVEN"] == "1" and
                all(0 <= x < math.inf for x in (setup, hold)), "Unqualified CU timing")
        rows.append(dict(architecture=name, image_uuid=image["uuid"], cu_mhz=image["mhz"],
                         setup_ns=setup, hold_ns=hold, **resources(route / "routed-slr.rpt")))
    require(inputs[0] == inputs[1] and rows[0]["image_uuid"] != rows[1]["image_uuid"],
            "Expected two distinct images from one source and platform")
    return rows


def build(output):
    tools("bash", "git", "vivado", "v++", "xclbinutil", "verilator", "sha256sum", "flock",
          "zip", "unzip", "patch", "tar", "python3")
    device = fresh(output)
    provenance(device)
    run("bash", FPGA / "u250/build.sh", env=dict(ENABLE_FOLD=None, OB4_BUILD=device,
        VORTEX_SOURCE=os.environ.get("VORTEX_SOURCE") or device / "vortex"))
    table(device / "implementation.csv", implementation(device))


def prepare(output, names, jobs):
    tools("bash", "python3", "c++", "patch", "sed", "sha256sum", rv64=True)
    if any(FAMILIES[name.split("-")[0]] == "fp8" for name in names):
        tools((os.environ.get("CROSS_COMPILE") or "riscv64-unknown-elf-") + "objdump")
    require(jobs > 0, "Expected a positive job count")
    xrt = Path(os.environ.get("XILINX_XRT") or "/opt/xilinx/xrt")
    require((xrt / "include").is_dir() and (xrt / "lib").is_dir(), "Check XILINX_XRT")
    out = fresh(output)
    provenance(out)
    run(sys.executable, STREAM / "check.py")
    plan = {}
    for name in names:
        profile, ki = name.split("-")
        family, n = FAMILIES[profile], CASES[name]
        case = fresh(out / name)
        inputs = case / "input"
        run("bash", GEN / family / "build.sh", inputs, profile, str(int(ki) * 1024),
            str(n), str(PROFILES[profile][0]), env=dict(OB4_BOARD=1, OB4_BOARD_JOBS=jobs,
            TOKEN_SCORES=None, FIXTURE_ONLY=0, CSA_VARIANT=None))
        with (case / "images.json").open("x") as f:
            run(sys.executable, GEN / "audit.py", inputs, str(n), "triple", stdout=f)
        save(case / "fixture.json", verify(inputs, profile))
        with (case / "inputs.sha256").open("x") as f:
            for path in sorted(inputs.rglob("*")):
                if path.is_file():
                    print(f"{digest(path)}  ./{path.relative_to(inputs)}", file=f)
        run("bash", FPGA / "host/build.sh", case / "xrt", "--stream", family, inputs)
        with (case / "host.sha256").open("x") as f:
            for path in (case / "xrt/board", FPGA / "host/host.cpp"):
                print(f"{digest(path)}  {path.name}", file=f)
        plan[name] = {file: digest(case / file) for file in MANIFESTS}
    save(out / "cases.json", plan)


def metrics(result):
    """Use complete command times for all three prepared-input batch ratios."""
    rows = []
    ratios = result["speedup"]
    for mode, schedule in SCHEDULES.items():
        if mode == "serial" and mode not in result:
            continue
        row = result[mode]
        rows.append(dict(architecture=schedule, profile=row["profile"], history=row["history"],
                         requests=row["requests"], image_uuid=row["transport"]["image"],
                         device_cycles=row["device_cycles"], command_s=row["commands_seconds"],
                         with_transfers_s=row["data_seconds"],
                         batch_speedup=result["native"]["commands_seconds"]/row["commands_seconds"],
                         serial_over_async=ratios.get("scheduling") if mode == "mixed" else None,
                         native_over_serial=ratios["hardware"] if mode == "serial" else None,
                         native_over_async=ratios["commands_seconds"] if mode == "mixed" else None,
                         batch_ms=row["commands_seconds"] * 1000))
    return rows


def report(case, output, pair_fixture):
    """Recheck a board case offline. Only historical pairs may omit Serial."""
    if pair_fixture is None:
        fixture, serial = case / "fixture.json", case / "serial"
    else:
        require(not (case / "serial").exists(), "Use all three schedules when Serial is present")
        fixture, serial = pair_fixture, None
    result = collect(load(fixture), case / "native", case / "mixed", serial)
    out = fresh(output)
    save(out / "comparison.json", result)
    table(out / "summary.csv", metrics(result))


def check_case(case, expected):
    require(expected == {name: digest(case / name) for name in MANIFESTS}, "Changed fixture manifests")
    run("sha256sum", "--strict", "--quiet", "-c", case / "inputs.sha256", cwd=case / "input")
    host = case / "xrt/board"
    hashes = (case / "host.sha256").read_text().splitlines()
    require(hashes == [f"{digest(f)}  {f.name}" for f in (host, FPGA / "host/host.cpp")],
            "Changed XRT host")


def board(device, prepared, output):
    """Only this explicit action invokes the guarded launcher that programs a card."""
    bdf = os.environ.get("BDF", "")
    require(re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bdf),
            "Set BDF to the reserved U250 user function")
    lock = Path(os.environ.get("SHARED_LOCK", ""))
    require(lock.is_absolute() and (lock.is_file() or lock.is_dir()),
            "Set SHARED_LOCK to the existing site lock file or directory")
    tools("bash", "python3", "sha256sum", "flock", "xbutil")
    plan = load(prepared / "cases.json")
    one = (prepared / "base.json").is_file()
    require(os.environ.get("OB4_ONE", "0") == str(int(one)), "Mismatched single-command host policy")
    if one:
        for name in plan:
            images = load(prepared / name / "images.json")["images"]
            require(set(images) == {"one_"+mode for mode in MODES}, "Wrong single-command plan")
    require(list(plan) == list(CASES) or (len(plan) == 1 and set(plan) <= CASES.keys()),
            "Expected a complete matrix or one named case")
    require(load(device / "source.json")["rtl"] == load(prepared / "source.json")["rtl"],
            "Different build and workload RTL")
    images = implementation(device)
    uuids = {row["architecture"]: row["image_uuid"] for row in images}
    out = fresh(output)
    table(out / "implementation.csv", images)
    shutil.copyfile(device / "source.json", out / "source.json")
    shutil.copyfile(prepared / "cases.json", out / "cases.json")
    rows = []
    for name, expected in plan.items():
        case = prepared / name
        dest = fresh(out / name)
        fixture = load(case / "fixture.json")
        profile, ki = name.split("-")
        require((fixture["profile"], fixture["history"], fixture["requests"]) ==
                (profile, int(ki) * 1024, CASES[name]), "Unexpected profile or request count")
        shutil.copyfile(case / "fixture.json", dest / "fixture.json")
        for mode, arm in MODES.items():
            check_case(case, expected)
            target = dest / mode
            run("bash", FPGA / "host/run.sh", mode, case / "xrt/board", case / "input",
                target, bdf, device / "u250" / arm)
            image = load(target / "image.json")
            require(image == load(device / "u250" / arm / "image.json") and
                    image["uuid"] == uuids[ARMS[arm]], "Image changed during run")
            for file in MANIFESTS[:-1]:
                shutil.copyfile(case / file, target / file)
        check_case(case, expected)
        result = collect(fixture, dest / "native", dest / "mixed", dest / "serial")
        save(dest / "comparison.json", result)
        rows.extend(metrics(result))
    table(out / "summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("build", help="Build both images without opening a device").add_argument("output", type=Path)
    prep = sub.add_parser("prepare", help="Generate and verify all cases or one named case without a card")
    prep.add_argument("output", type=Path)
    prep.add_argument("--case", choices=CASES)
    prep.add_argument("--jobs", type=int, default=1)
    launch = sub.add_parser("board", help="PROGRAM the reserved device and run both images")
    for key in ("device", "prepared", "output"):
        launch.add_argument(key, type=Path)
    check = sub.add_parser("report", help="Recheck one board case without device access")
    check.add_argument("case", type=Path)
    check.add_argument("output", type=Path)
    check.add_argument("--pair-fixture", type=Path, help="Fixture JSON for a historical Native/Async pair")
    args = parser.parse_args()
    if args.action == "build":
        build(args.output)
    elif args.action == "prepare":
        prepare(args.output, [args.case] if args.case else CASES, args.jobs)
    elif args.action == "report":
        report(args.case, args.output, args.pair_fixture)
    else:
        board(args.device.resolve(), args.prepared.resolve(), args.output)

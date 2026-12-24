"""Generate and run a continuous Yosys/slang synthesis with ASAP7 timing screens."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess

import graph
import receivers
from bind import SOURCES, overlay
from interface import paths, ports, shapes, view
from memory import validate
from technology import LIBRARIES, SLANG, STA, YOSYS, ORFS, audit, digest, save

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT, WORK = Path("reports"), Path("work")


def mapping(d):
    top = d["top"]
    flags = [f"-G {k}={n}" for k, n in d["parameters"].items()]
    # The characterized candidate and mask macros belong to C2 only.
    flags.extend(("-DSYNTHESIS", "-DOB4_FROZEN_C2", "-Ibound"))
    sources = " ".join(d["sources"])
    options = " ".join(f"-liberty work/{kind}.lib" for kind in LIBRARIES)
    views = "\n".join(f"read_liberty -lib -ignore_miss_func work/{k}.lib" for k in LIBRARIES)
    return f"""read_slang --best-effort-hierarchy --top {top} {' '.join(flags)} {sources}
hierarchy -check -top {top}
synth -noshare -noabc -top {top} -run begin:fine
check -assert
tee -o reports/coarse.json stat -json -top {top}
synth -noshare -noabc -top {top} -run fine:
check -assert
dfflibmap -liberty work/SEQ.lib
abc -fast {options}
clean
{views}
check -mapped -assert
tee -o reports/area.txt stat {options} -top {top}
tee -o reports/area.json stat -json {options} -top {top}
write_verilog -noattr -noexpr -nohex -nodec -simple-lhs work/netlist.v
"""


def area_ledger(stats, tech, top):
    design = stats["design"]
    # Yosys includes the direct submodules beside the flattened leaf histogram.
    # Independently walk the hierarchy before comparing either total.
    modules = {k.lstrip("\\"): v for k, v in stats["modules"].items()}
    cells = tech["area_um2"]
    hierarchy = {}

    def visit(name):
        block = modules[name]
        own, tree = Counter(), Counter()
        for key, n in block["num_cells_by_type"].items():
            if key in modules:
                subtree = visit(key)
                tree.update({k: count * n for k, count in subtree.items()})
            elif key in cells:
                own[key] += n
            else:
                raise ValueError(f"Unpriced leaf {key}")
        tree.update(own)
        total = math.fsum(cells[k] * n for k, n in tree.items())
        if not math.isclose(total, block.get("area", 0), abs_tol=1e-3, rel_tol=1e-7):
            raise ValueError(f"Area mismatch in {name}")
        hierarchy[name] = dict(own_um2=math.fsum(cells[k] * n for k, n in own.items()),
                               subtree_um2=total, leaf_count=sum(tree.values()))
        return tree

    counts = visit(top)
    by_type = {k: n for k, n in design["num_cells_by_type"].items() if k not in modules}
    if counts != by_type or sum(counts.values()) != design["num_cells"] or modules.keys() != hierarchy.keys():
        raise ValueError("Incomplete hierarchy or inconsistent cell census")
    area = math.fsum(cells[name] * n for name, n in counts.items())
    if not math.isclose(area, design["area"], abs_tol=1e-3, rel_tol=1e-7):
        raise ValueError(f"Library and mapped area disagree: {area} vs {design['area']}")
    seq = {k: n for k, n in counts.items() if k.startswith(("DFF", "SDFF"))}
    if not seq:
        raise ValueError("Missing pipeline registers")
    return dict(area_um2=area, cells=design["num_cells"], flops=sum(seq.values()),
                flop_um2=math.fsum(cells[k] * n for k, n in seq.items()),
                cell_counts=counts, hierarchy=hierarchy)


def run(cmd, log, env=None):
    print("Running", *cmd, flush=True)
    with log.open("w") as stream:
        result = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size-4096))
            print(stream.read().decode(errors="replace")[-2800:])
        result.check_returncode()


ARMS = {"native": 0, "andante": 1}
COMMON = dict(ENABLE_K32=1, ENABLE_DIRECT=1, ENABLE_VEC=1)
CACHE = dict(NUM_CORES=2, L2_BYTES=131072)
PRIVATE = dict(query=4, metadata=1, key=2, candidate=8, masks=1)
# Only expose parameters actually owned by each top. The shared units
# use one identical measurement for both arms.
TARGETS = {
    "cluster": ("cluster_top", dict(**CACHE, **COMMON, DOT_P=2, ATTENTION_ONLY=1),
                dict(iram=2, smem=64, tmem=32, l1d=8, l2=4, l2tag=1)),
    "router": ("cmd_router", dict(**COMMON, COMPACT_STATUS=1, ATTENTION_ONLY=1), {}),
    "simt": ("simt_core", dict(HART_ID=1, ENABLE_VEC=1, ATTENTION_ONLY=1,
                               SHARE_PES=1, FP_TAG_BITS=3), {}),
    "barrier": ("barrier_unit", {}, {}),
    "tracker": ("tc_commit_tracker", {}, {}),
    "vector": ("vec", dict(FIXED_TMEM_ACK=1), {}),
    "tensor": ("tensor", dict(**COMMON, DOT_P=2), dict(tmem=16)),
    "smem": ("smem_fabric", {}, dict(smem=32)),
    "l1d": ("l1d_cache", {}, dict(l1d=4)),
    "l2": ("l2_cache", dict(**CACHE, SHARE_LOOKUPS=1), dict(l2=4, l2tag=1)),
    "engine": ("fold_engine", {}, PRIVATE),
    "score": ("fold_score", {}, dict(query=4, metadata=1)),
    "k64": ("cim_k64", {}, dict(query=2)),
    "slice": ("cim_d32", {}, dict(query=1)),
}
PAIR = {"cluster", "router", "simt", "smem", "l2", "tensor"}


def profile(target, arm):
    name, params, counts = TARGETS[target]
    if target in PAIR:
        if arm not in ARMS:
            raise ValueError(f"Use native or andante for {target}")
        switch = "SHARE_FP4" if target == "tensor" else "ENABLE_FOLD"
        params = dict(params, **{switch: ARMS[arm]})
        if target == "cluster" and arm == "andante":
            counts = dict(counts, **{r: 2*n for r, n in PRIVATE.items()})
    elif arm != ("andante" if target in {"engine", "score", "k64", "slice"} else "shared"):
        raise ValueError("Use shared for common blocks, andante for Folded blocks")
    return dict(top="openbpu4_" + name, parameters=params, banks=counts)


def declarations(out):
    cells, branches, duals = [], [], []
    for role, _, words, width, dual in shapes():
        geometry = f"WORDS == {words} && WIDTH == {width}"
        if dual:
            duals.append("(" + geometry + ")")
        pins, connections = [], []
        for pin, bits in ports(words, width, dual):
            io = "output" if pin == "rd" else "input"
            span = f" [{bits-1}:0]" if bits > 1 else ""
            pins.append(f"{io}{span} {pin}")
            connections.append(".addr(we ? wa : ra)" if pin == "addr" else "." + pin)
        cells.append(f"(* blackbox *) module OB4RAM_{role}(" + ", ".join(pins) + "); endmodule")
        branches.append(f"if ({geometry}) begin : g_{role}\n    OB4RAM_{role} u_mem (" +
                        ", ".join(connections) + ");\n  end")
    (out / "macros.v").write_text("\n".join(cells) + "\n")
    (out / "ports.svh").write_text("  " + " else ".join(branches) + ' else $error("Unpriced bank");\n')
    (out / "dual.svh").write_text("  localparam bit DUAL = " + " || ".join(duals) + ";\n")


def source_head(root):
    """Record optional provenance only from the source root's own Git metadata."""
    if not (root / ".git").exists():
        return None
    # A linked worktree uses a .git file. Never search above the export or
    # borrow the invoking process's repository and object database.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        return subprocess.check_output(
            ["git", "--git-dir=.git", "rev-parse", "--verify", "HEAD^{commit}"],
            cwd=root, env=env, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def stage(dest, target, arm, fpu, prices, case, period, buffered, fpu_sha256=None, root=ROOT, *,
          tune_keys=False):
    release = profile(target, arm)
    if tune_keys and (target != "score" or not buffered):
        raise ValueError("K selection tuning requires a buffered score map")
    if release["banks"] and prices is None:
        raise ValueError("Run memory.py first and supply --banks")
    if period <= 0:
        raise ValueError("Expected a positive clock period in ps")
    dest.mkdir(parents=True)
    bound = dest / "bound"
    bound.mkdir()
    declarations(bound)
    shutil.copyfile(HERE / "bank.sv", bound / "bank.sv")
    if fpu is None:
        fpu = dest / "VortexFPU.sv"
        subprocess.run(["bash", root / "openbpu4/tools/prepare-fpu.sh"], check=True, cwd=root,
                       env=dict(os.environ, OB4_BUILD=str(dest.resolve())))
    elif not fpu_sha256:
        raise ValueError("Prebuilt FPU requires --fpu-sha256 from its trusted build")
    if fpu_sha256 and digest(fpu) != fpu_sha256:
        raise ValueError("Unexpected generated VortexFPU.sv")
    if fpu.resolve() != dest / "VortexFPU.sv":
        shutil.copyfile(fpu, dest / "VortexFPU.sv")
    release["fpu"] = {"sha256": digest(dest / "VortexFPU.sv"), "recipe": {
        name: digest(root / "openbpu4/tools" / name)
        for name in ("prepare-fpu.sh", "vortex-fpu.patch")}}
    sources = ["VortexFPU.sv", "bound/macros.v", "bound/bank.sv"]
    manifest = root / "openbpu4/rtl/files.f"
    seen = set()
    changed = {}
    for name in manifest.read_text().splitlines():
        if not re.fullmatch(r"openbpu4/rtl/[a-zA-Z0-9_/-]+\.s?v", name) or name in seen:
            raise ValueError(f"Unexpected RTL path {name!r}")
        seen.add(name)
        path = root / name
        if path.stem in SOURCES:
            new = bound / path.name
            if new.exists():
                raise ValueError(f"Ambiguous SRAM overlay {name}")
            new.write_text(overlay(path))
            changed[path.stem] = dict(path=name, original=digest(path), bound=digest(new))
        else:
            new = dest / name
            new.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, new)
        sources.append(str(new.relative_to(dest)))
    if set(changed) != set(SOURCES):
        raise ValueError("Incomplete memory bindings")
    if release["banks"]:
        model = json.loads(prices.read_text())
        validate(model)
        save(bound / "banks.json", model)
        delays = {name: rows[case]["read_ps"] for name, rows in model["costs"].items()}
        (bound / "interface.lib").write_text("\n".join(view(delays, 50, 1, 20)) + "\n")
    release.update(selector="frozen-c2", arm=arm, target=target, case=case, period_ps=period, buffered=buffered,
                   sources=sources, overlays=changed, filelist_sha256=digest(manifest),
                   head=source_head(root))
    if tune_keys:
        release["tune_keys"] = True
        shutil.copyfile(HERE / "key_select.py", dest / "key_select.py")
    save(dest / "build.json", release)
    (dest / "map.ys").write_text(mapping(release))
    (dest / "files.f").write_text("+define+OB4_FROZEN_C2\n+incdir+bound\n"+"\n".join(sources)+"\n")
    for name in ("flow.py", "memory.py", "bind.py", "interface.py", "technology.py", "graph.py",
                 "receivers.py", "repair.py", "repair_graph.py", "repair_checks.py",
                 "read.tcl", "timing.tcl", "constraints.tcl", "physical.tcl", "power.tcl"):
        shutil.copyfile(HERE / name, dest / name)
    shutil.copytree(HERE / "neurosim", dest / "neurosim", ignore=shutil.ignore_patterns("__pycache__"))
    save(dest / "inputs.json", {str(p.relative_to(dest)): digest(p)
                                for p in sorted(dest.rglob("*")) if p.is_file()})
    print(release["top"], release["parameters"], release["banks"], digest(dest / "inputs.json"))


def verify():
    for name, expected in json.loads(Path("inputs.json").read_text()).items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Staged input changed: {name}")
    d = json.loads(Path("build.json").read_text())
    if any(d[k] != v for k, v in profile(d["target"], d["arm"]).items()):
        raise ValueError("Inconsistent target or arm")
    if digest(Path("VortexFPU.sv")) != d["fpu"]["sha256"]:
        raise ValueError("FPU provenance differs from build")
    if mapping(d) != Path("map.ys").read_text():
        raise ValueError("Mapping command differs from profile")
    return d


def summarize(stats, tech, d):
    area = dict(tech["area_um2"], **{"OB4RAM_"+role: 0.0 for role in d["banks"]})
    logic = area_ledger(stats, dict(area_um2=area), d["top"])
    actual = {k[7:]: n for k, n in logic["cell_counts"].items() if k.startswith("OB4RAM_")}
    if actual != d["banks"]:
        raise ValueError(f"Unexpected bank inventory {actual}")
    result = dict(logic=logic, banks=actual, logical_bits=0, bank_um2=0, bank_leakage_uw=0)
    if actual:
        model = json.loads(Path("bound/banks.json").read_text())
        validate(model)
        prices = {k: model["costs"][k][d["case"]] for k in actual}
        for field, item in (("bank_um2", "area_um2"), ("bank_leakage_uw", "leakage_uw")):
            result[field] = math.fsum(n * prices[k][item] for k, n in actual.items())
        result["logical_bits"] = sum(n * prices[k]["words"] * prices[k]["width"]
                                     for k, n in actual.items())
        result["bank_service_over_period"] = sorted(k for k, v in prices.items()
            if max(v["read_ps"], v["write_ps"]) > d["period_ps"])
        (OUT / "banks.tcl").write_text("\n".join(paths(stats, d["top"])) + "\n")
        shutil.copyfile("bound/interface.lib", OUT / "interface.lib")
    return result


def repair(stats, tech, summary):
    # A buffer in a shared module definition would have multiple physical copies.
    modules = {k.lstrip("\\") for k in stats["modules"]}
    copies = Counter()
    for block in stats["modules"].values():
        copies.update({k: n for k, n in block["num_cells_by_type"].items() if k in modules})
    if len(copies) != len(modules)-1 or any(n != 1 for n in copies.values()):
        raise ValueError("Repeated hierarchy requires a weighted tree census")
    roles = receivers.directions(WORK)
    area = tech["area_um2"][graph.CELL.decode()]
    raw = WORK / "raw.v"
    local = WORK / "local.v"
    local_tree = graph.insert(raw, local, roles, area, tech["sha256"], 8, graph.CELL, b"Y")
    save(OUT / "local.json", local_tree)
    remote_tree = receivers.extend(local, WORK / "netlist.v", roles, digest(local), area)
    save(OUT / "receivers.json", remote_tree)
    summary["buffers"] = local_tree["buffers"] + remote_tree["buffers"]
    summary["buffers_um2"] = summary["buffers"] * area


def synthesize(d):
    OUT.mkdir()
    WORK.mkdir()
    tech = audit(OUT, WORK)
    run([YOSYS, "-Q", "-m", SLANG, "-s", "map.ys"], OUT / "map.log")
    stats = json.loads((OUT / "area.json").read_text())
    summary = summarize(stats, tech, d)
    netlist = WORK / "netlist.v"
    summary.update(raw_sha256=digest(netlist), buffers=0, buffers_um2=0)
    if d["buffered"]:
        netlist.rename(WORK / "raw.v")
        repair(stats, tech, summary)
        if d.get("tune_keys"):
            from key_select import tune
            tune(WORK, OUT, summary, tech["area_um2"])
    summary["combined_um2"] = summary["logic"]["area_um2"] + summary["bank_um2"] + summary["buffers_um2"]
    summary["netlist_sha256"] = digest(netlist)
    summary["inputs_sha256"] = digest(Path("inputs.json"))
    summary["views"] = {str(p): digest(p) for p in [*(WORK / f"{x}.lib" for x in LIBRARIES),
                        *([OUT / "banks.tcl", OUT / "interface.lib"] if d["banks"] else [])]}
    save(OUT / "summary.json", summary)


def ddr_coverage(path):
    """Check all source bits and completed paths without pinning mapped flop names."""
    data = path.read_text()
    sources = re.findall(r"^Startpoint: ddr_bytes_i\[(\d+)\] ", data, re.M)
    endpoints = re.findall(r"^Endpoint: (\S+)", data, re.M)
    scopes = {pin.rpartition("/")[0] for pin in endpoints}
    expected = {(bit, scope) for bit in range(64) for scope in scopes}
    observed = {(int(bit), pin.rpartition("/")[0]) for bit, pin in zip(sources, endpoints)}
    if (len(scopes) != CACHE["NUM_CORES"] or "" in scopes or observed != expected
            or len(sources) != len(expected) or len(sources) != len(endpoints)
            or len(set(endpoints)) != len(endpoints) or len(sources) != data.count("slack (")):
        raise ValueError(f"Incomplete DDR input paths in {path}")
    return set(zip(sources, endpoints))


def analyze(d, args):
    summary = json.loads((OUT / "summary.json").read_text())
    if d.get("tune_keys") and summary.get("key_select_sha256") != digest(OUT / "key_select.json"):
        raise ValueError("Mismatched K selection report")
    if summary["inputs_sha256"] != digest(Path("inputs.json")):
        raise ValueError("Mismatched map and build")
    for name, expected in {**summary["views"], "work/netlist.v": summary["netlist_sha256"]}.items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Mapped file has changed: {name}")
    env = dict(os.environ, TOP=d["top"], HAS_BANKS=str(int(bool(d["banks"]))), PERIOD_PS=str(d["period_ps"]))
    if args.command == "physical":
        if d["banks"]:
            raise ValueError("Physical screening needs validated macro LEFs for SRAM designs")
        env["PLATFORM"] = str(ORFS / "flow/platforms/asap7")
        run([STA.with_name("openroad"), "-no_init", "-exit", "physical.tcl"], OUT/"physical.log", env)
        return
    if args.command == "power":
        if not args.scope or args.netlist_sha256 != summary["netlist_sha256"]:
            raise ValueError("Provide the scope and exact SHA-256 of the SAIF-producing netlist")
        env.update(SAIF_SCOPE=args.scope, SAIF=str(args.saif.resolve(strict=True)))
        save(OUT / "activity.json", dict(saif_sha256=digest(args.saif), scope=args.scope,
             netlist_sha256=args.netlist_sha256, period_ps=d["period_ps"]))
        run([STA, "-no_init", "-exit", "power.tcl"], OUT / "power.log", env)
        if not re.search(r"^saif\s+[1-9]\d*\s*$", (OUT / "coverage.rpt").read_text(), re.M):
            raise ValueError("No annotated SAIF pins. Discard this power report.")
        return
    (OUT / "sta.json").unlink(missing_ok=True)
    (OUT / "closure.json").unlink(missing_ok=True)
    run([STA, "-no_init", "-exit", "timing.tcl"], OUT / "sta.log", env)
    receivers = None
    for mode in ("max", "min"):
        if "slack" not in (OUT / f"{mode}.rpt").read_text():
            raise ValueError(f"Missing {mode} paths")
        if d["target"] == "cluster":
            for edge in ("rise", "fall"):
                seen = ddr_coverage(OUT / f"ddr_{edge}_{mode}.rpt")
                if receivers is not None and seen != receivers:
                    raise ValueError("DDR receiver coverage differs across paths")
                receivers = seen
    if receivers:
        from repair import receipt
        save(OUT / "sta.json", receipt(OUT))
        print("DDR input-to-register paths per edge and mode:", len(receivers))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="command", required=True)
    a = cmd.add_parser("stage", help="Create a standalone job directory")
    a.add_argument("dest", type=Path)
    a.add_argument("target", choices=TARGETS)
    a.add_argument("arm", choices=(*ARMS, "shared"))
    a.add_argument("--fpu", type=Path, help="Pinned VortexFPU.sv, prepared automatically if omitted")
    a.add_argument("--fpu-sha256", help="Expected FPU file hash, mandatory with --fpu")
    a.add_argument("--banks", type=Path, help="Priced banks.json from memory.py")
    a.add_argument("--case", choices=("low", "nominal", "high"), default="nominal")
    a.add_argument("--period-ps", type=int, default=3333)
    a.add_argument("--tune-keys", action="store_true", help="Size paired K select trees in score")
    a.add_argument("--raw", action="store_true", help="Omit both charged buffer passes")
    for name in ("verify", "map", "sta", "run", "physical"):
        cmd.add_parser(name)
    a = cmd.add_parser("close", help="Repair a buffered cluster in a new directory and repeat STA")
    a.add_argument("dest", type=Path)
    a.add_argument("--prepare-only", action="store_true", help="Defer STA to check-closure")
    a.add_argument("--receipt-sha256", help="Trusted digest for a pre-receipt STA archive")
    cmd.add_parser("check-closure", help="Run STA and qualify the prepared graph")
    a = cmd.add_parser("power")
    a.add_argument("saif", type=Path)
    a.add_argument("scope")
    a.add_argument("netlist_sha256")
    args = p.parse_args()
    if args.command == "stage":
        stage(args.dest.resolve(), args.target, args.arm, args.fpu, args.banks, args.case,
              args.period_ps, not args.raw, args.fpu_sha256, tune_keys=args.tune_keys)
        return
    d = verify()
    if args.command == "verify":
        print(d["target"], d["arm"], digest(Path("inputs.json")))
        return
    if args.command in ("close", "check-closure"):
        from repair import prepare, qualify
        if args.command == "close":
            prepare(d, args.dest, args.receipt_sha256)
            if args.prepare_only:
                return
            os.chdir(args.dest)
            d = verify()
        if not (OUT / "repair.json").exists():
            raise ValueError("Expected a prepared repair")
        analyze(d, args)
        qualify(d)
        return
    if args.command in ("map", "run"):
        synthesize(d)
    if args.command != "map":
        analyze(d, args)


if __name__ == "__main__":
    main()

"""Stage a pinned T4 module or its exact worktree replacement for a two-ns screen."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


TOP = {"router": "openbpu4_cmd_router", "simt": "openbpu4_simt_core", "divider": "VX_fdivsqrt_unit",
       "window": "openbpu4_tmem_window"}
SEALS = {
    "inputs-t4": "f2b0e3771468a5d43ac4abd1b1c05e13f47d7e6544416fcfe955fccab7a1d80d",
    "tools-t4": "4bcf61fcc61a462a0d53ab2933a19785dffe06cc27174c27a467855817a52c2c",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


# Boundary clamp only. Keep the patched 64-bit implementation unchanged.
F32_WRAPPER = """module ob4_div_probe(
    input wire clk, reset, enable, mask, is_sqrt,
    input wire [1:0] fmt,
    input wire [2:0] frm,
    input wire [63:0] dataa, datab,
    output wire [63:0] result,
    output wire [4:0] fflags
);
    VX_fdivsqrt_unit #(.FLEN(64), .LATENCY(32)) div_unit (
        .clk(clk), .reset(reset), .enable(enable), .mask(mask),
        .fmt({fmt[1],1'b0}), .frm(frm), .is_sqrt(is_sqrt),
        .dataa(dataa), .datab(datab), .result(result), .fflags(fflags)
    );
endmodule
"""


def divider_cases():
    wide = dict(parameters=dict(FLEN=64, LATENCY=32))
    tied = dict(top="ob4_div_probe", parameters={}, wrapper=True)
    return {"wide": wide, "single": dict(parameters=dict(FLEN=32, LATENCY=17)),
            "tied": tied, "tied_inline": dict(tied, inline=True),
            "wide_sized": dict(wide, mode="clean_load")}


def stage(args):
    """Use sealed historical code and inputs, except explicitly selected RTL."""
    repo = Path(__file__).resolve().parents[4]
    for name, seal in SEALS.items():
        root = args.archive / name
        manifest = root / "SHA256SUMS"
        if digest(manifest) != seal:
            raise ValueError(f"Different archive {manifest}")
        for item in manifest.read_text().splitlines():
            expected, src = item.split(maxsplit=1)
            if digest(root / src) != expected:
                raise ValueError(f"Changed file {root / src}")
    dest = args.dest.resolve()
    dest.mkdir(parents=True)
    for src in (args.archive / "tools-t4").iterdir():
        if src.suffix in (".py", ".tcl", ".json"):
            shutil.copyfile(src, dest / src.name)
    shutil.copyfile(__file__, dest / "module_screen.py")
    design = dest / "design"
    shutil.copytree(args.archive / "inputs-t4/design", design)
    d = json.loads((design / "release.json").read_text())
    changes = {}
    base = d["git_sha"]
    if args.worktree or args.revision:
        ref = args.revision or "HEAD"
        head = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options",
                                        ref + "^{commit}"], cwd=repo, text=True).strip()

        def source(name):
            if args.revision:
                return subprocess.check_output(["git", "cat-file", "blob", f"{head}:{name}"], cwd=repo)
            return (repo / name).read_bytes()

        subprocess.run(["git", "merge-base", "--is-ancestor", base, head], cwd=repo, check=True)
        # Refuse silently omitted modules and stale preprocessed FPU inputs.
        for src in d["support"]:
            if hashlib.sha256(source(src)).hexdigest() != d["sha256"][src]:
                raise ValueError(f"Review changed support file {src}")
        for src in d["sources"]:
            data = source(src)
            if args.only_router and not src.endswith(("openbpu4_cmd_router.sv", "_pkg.sv")):
                continue
            if hashlib.sha256(data).hexdigest() != d["sha256"][src]:
                (design / src).write_bytes(data)
                changes[src] = digest(design / src)
        d.update(git_sha=head, role="Module screen. Source hashes define the snapshot.",
                 verification="Unqualified module timing screen only.", results="Local report directory")
        d["sha256"].update(changes)
        write(design / "release.json", d)
    params = dict(ENABLE_VEC=1, ENABLE_IDX=0, ENABLE_FOLD=int(args.arm == "andante"))
    if args.only_router and args.block != "router":
        raise ValueError("The single RTL overlay applies only to Router")
    if args.only_router and any(not k.endswith("openbpu4_cmd_router.sv") for k in changes):
        raise ValueError("Changed package in a Router-only overlay")
    if args.block == "router":
        params.update(ENABLE_K32=1, ENABLE_DIRECT=1)
    elif args.block == "simt":
        params.update(HART_ID=1, SHARE_PES=1, FP_TAG_BITS=3)
    elif args.block == "window":
        if args.request_peer:
            raise ValueError("Window has no command request peer")
        params = {}
    if args.attention:
        if not (args.worktree or args.revision) or args.block != "simt":
            raise ValueError("Attention profile requires a SIMT replacement")
        params["ATTENTION_ONLY"] = 1
    config = dict(seals=SEALS, base_git=base, source_head=d["git_sha"], changed_from_t4=changes,
                  arm=args.arm, block=args.block, top=TOP[args.block], parameters=params, mode=args.mode)
    if args.block == "divider":
        if (args.arm != "native" or args.request_peer or args.worktree
                or args.revision or args.mode != "fast"):
            raise ValueError("Use the shared sealed T4 divider and built-in mapping controls")
        config.update(variants=divider_cases(), parameters={}, arm="shared")
        (dest / "probe.sv").write_text(F32_WRAPPER)
    config["only_router"] = args.only_router
    config["keep_repaired"] = args.keep_repaired
    config["request_peer"] = bool(args.request_peer)
    if args.request_peer:
        import request_load
        request_load.include(dest, config, d, args.request_peer)
    config["inputs"] = {str(path.relative_to(dest)): digest(path)
                        for path in sorted(dest.rglob("*")) if path.is_file()}
    write(dest / "screen.json", config)
    print(config["top"], config.get("variants", params), changes)


def timing_script(config):
    """Time all paths, then repeat selected groups with T4 path-derived boundary stress."""
    sdc = Path("timing.tcl").read_text()
    if sdc.count("-period 5000") != 1:
        raise ValueError("Review clock template")
    sdc = sdc.replace("-period 5000", "-period 2000")
    if config["block"] == "divider":
        return sdc
    marker = "# Report a separate uniform stress"
    base, sep, stress = sdc.partition(marker)
    if not sep:
        raise ValueError("Review electrical checks")
    control = """
proc sample {name args} {
    report_checks -path_delay max -fields {slew cap fanout input_pin} -digits 4 {*}$args > reports/$name.rpt
}
report_wns -max -digits 4
report_tns -max -digits 4
flush stdout
"""
    if config["block"] == "simt":
        control += """
set instr [get_ports instr_i*]
set wake [get_ports warp_woke_i*]
set fault [get_ports fault_now_o]
if {[llength $instr] != 32 || [llength $wake] != 8} {error "SIMT input dimensions changed"}
sample instruction -from $instr
sample instr_fault -from $instr -to $fault
sample wake -from $wake -to [all_registers -data_pins]
sample fault -to $fault
sample cancel -from [get_ports cancel_i]
sample lsu -to [get_ports lsu_gmem_req_valid]
sample offer -to [get_ports req_valid*]
sample broadcast -to [get_ports {req[1034]}]
sample fetch -to [get_ports fetch_o*]
"""
        sensitivity = """
set_input_delay -max 1680.9652 -clock core $instr
set_input_transition 155.2034 $instr
sample stress_instruction -from $instr
sample stress_instr_fault -from $instr -to $fault
"""
        wake, slew = (4326.3589, 15.8909) if config["arm"] == "native" else (4683.0762, 23.1692)
        sensitivity += f"""
set_input_delay -max {wake} -clock core $wake
set_input_transition {slew} $wake
sample stress_wake -from $wake -to [all_registers -data_pins]
"""
    elif config["block"] == "window":
        control += """
set dep [get_ports win_dep_ok_i]
set ack [get_ports win_wr_ack_valid*]
set ready [get_ports win_wr_req_ready*]
set publish [get_ports win_st16_valid_set_en]
set offer [get_ports async_ireg_wr_valid]
if {[llength $dep] != 1 || [llength $ack] != 16 || [llength $ready] != 16 ||
    [llength $publish] != 1 || [llength $offer] != 1} {error "Window ports changed"}
sample dep_offer -from $dep -to $offer
sample dep_publish -from $dep -to $publish
sample ready_offer -from $ready -to $offer
sample ready_publish -from $ready -to $publish
sample ack_offer -from $ack -to $offer
sample ack_publish -from $ack -to $publish
sample dep_register -from $dep -to [all_registers -data_pins]
sample offer -to $offer
"""
        sensitivity = ""
    else:
        control += """
set query [get_ports {win_qry_* vec_cmd*}]
set match [get_ports mma_live_wr_overlap]
set bar [get_ports bar_router_req_valid]
if {[llength $query] < 12 || [llength $match] != 1 || [llength $bar] != 1} {error "Router ports changed"}
sample query -to $query
sample window_payload -to [get_ports win_qry_*]
sample overlap_bar -from $match -to $bar
sample bar -to $bar
sample pending -to [get_ports memory_pending_o]
sample wake -to [get_ports warp_woke_o*]
"""
        match = 2457.5417 if config["arm"] == "native" else 2458.1831
        sensitivity = f"""
set_input_delay -max {match} -clock core $match
set_input_transition 21.4418 $match
set_load 9.2676 $query
set_load 4.7476 $bar
sample stress_query -to $query
sample stress_window_payload -to [get_ports win_qry_*]
sample stress_overlap_bar -from $match -to $bar
"""
    return base + control + sep + stress + "\n# T4 boundary sensitivity only.\n" + sensitivity


def run():
    from technology import audit

    config = json.loads(Path("screen.json").read_text())
    for path, expected in config["inputs"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Input mismatch {path}")
    out, work = Path("reports"), Path("work")
    out.mkdir()
    work.mkdir()
    shutil.copyfile("screen.json", out / "screen.json")
    tech = audit(out, work)
    if "variants" not in config:
        measure(config, out, work, tech)
        return
    for name, changes in config["variants"].items():
        case = out / name
        case.mkdir()
        measure(dict(config, **changes), case, work, tech)
        (work / "netlist.v").unlink()


def measure(config, out, work, tech):
    from cross import repair
    from delay_map import CONSTRAINTS, MODE, cleanup_script
    from evidence import checks, timing
    from flow import area_ledger, mapping, run as launch
    from loads import build
    from partition import yosys
    from release import verify
    from technology import STA, digest as file_digest

    top = config["top"]
    release = dict(verify("design"), top=top, parameters=config["parameters"])
    write(out / "release.json", release)
    text = mapping(release)
    if config.get("wrapper"):
        if text.count("\nhierarchy ") != 1:
            raise ValueError("Unexpected hierarchy command")
        text = text.replace("\nhierarchy ", " probe.sv\nhierarchy ")
        if config.get("inline"):
            # Selecting the divider instance also flattens its pipeline descendants.
            h = f"hierarchy -check -top {top}\n"
            text = text.replace(h, h + f"flatten -noscopeinfo {top}/div_unit\n" + h)
    text = text.replace("reports/", f"{out}/")
    mode = config["mode"]
    if mode == "clean_load":
        (work / "abc.constr").write_text(CONSTRAINTS)
        (work / "clean_load.abc").write_text(cleanup_script(False))
        for name in ("abc.constr", "clean_load.abc"):
            shutil.copyfile(work / name, out / name)
        if text.count("\nabc -fast ") != 1:
            raise ValueError("Unexpected mapping sequence")
        text = text.replace("\nabc -fast ", "\nabc " + MODE[mode] + " ")
    start = time.monotonic()
    yosys(out / "map", text.splitlines())
    mapped = time.monotonic()
    net = work / "netlist.v"
    stats = json.loads((out / "area.json").read_text())
    result = area_ledger(stats, tech, top)
    result.update(top=top, git_sha=release["git_sha"], netlist_sha256=file_digest(net),
                  period_ps=2000, wire_model="ideal", clock_tree="ideal")
    write(out / "logic.json", result)
    with net.open("rb") as src, gzip.open(out / "netlist.v.gz", "wb", compresslevel=1) as dst:
        shutil.copyfileobj(src, dst)
    net.unlink()
    print("Mapped", top, result["area_um2"], mapped - start, flush=True)
    trees = out / "local8"
    local = build(out, trees, work, tech)
    net.unlink()
    cross = repair(trees / "netlist.v.gz", work, out, tech, local)
    prepared = time.monotonic()
    # Archive the raw graph and both reversible repair records by default.
    # Rebuild intermediates from the original inputs for bounded re-linking.
    if config["keep_repaired"]:
        Path("cross.v.gz").rename(out / "cross.v.gz")
    (trees / "netlist.v.gz").unlink()
    (trees / "timing.tcl").unlink()
    print("Prepared", cross["logic_um2"], prepared - mapped, flush=True)
    script = out / "screen.tcl"
    script.write_text(timing_script(config).replace("reports/", f"{out}/"))
    launch([STA, "-no_init", "-exit", script], out / "sta.log", dict(os.environ, TOP=top))
    log = (out / "sta.log").read_text()
    bits = [int(i) for i in re.search(r"IO_BITS (\d+) (\d+)", log).groups()]
    ports = stats["modules"]["\\" + top]["num_port_bits"]
    if "Error " in log or sum(bits) + 1 != ports:
        raise ValueError("STA linking or port coverage failure")
    paths = {}
    for p in out.glob("*.rpt"):
        if p.stem not in ("check_setup", "violations", "stress"):
            paths[p.stem] = timing(p) if "slack (" in p.read_text() else None
    for group in ("max", "min", "reg_max", "reg_min"):
        if not paths[group]:
            raise ValueError(f"Missing timing group {group}")
    summary = dict(top=top, arm=config["arm"], mode=mode, io_bits=bits,
                   elapsed_s=dict(map=mapped-start, prepare=prepared-mapped, sta=time.monotonic()-prepared),
                   area_um2=cross["logic_um2"], flops=result["flops"],
                   raw_area_um2=result["area_um2"], local_buffers=local["buffers"],
                   receiver_buffers=cross["buffers"], electrical=checks(out/"violations.rpt"),
                   stress=checks(out/"stress.rpt"), paths=paths,
                   setup_checks=(out/"check_setup.rpt").read_text().splitlines())
    write(out / "summary.json", summary)
    print(summary, flush=True)
    if config["request_peer"]:
        import request_load
        request_load.run(out, work, tech)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("stage")
    s.add_argument("archive", type=Path)
    s.add_argument("dest", type=Path)
    s.add_argument("block", choices=TOP)
    s.add_argument("arm", choices=("native", "andante"))
    source = s.add_mutually_exclusive_group()
    source.add_argument("--worktree", action="store_true")
    source.add_argument("--revision", help="git commit to overlay on the pinned T4 package")
    s.add_argument("--only-router", action="store_true", help="Replace just Router against the sealed T4 environment")
    s.add_argument("--attention", action="store_true")
    s.add_argument("--keep-repaired", action="store_true")
    s.add_argument("--request-peer", type=Path, help="Native Router reports for a separate receiver check")
    s.add_argument("--mode", choices=("fast", "clean_load"), default="fast")
    sub.add_parser("run")
    args = p.parse_args()
    if args.action == "stage":
        stage(args)
    else:
        run()

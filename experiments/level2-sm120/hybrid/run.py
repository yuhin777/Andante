"""Validate the common evidence, replay the study and emit E4–E8 records."""

import argparse
import json
from importlib import import_module
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys

import calibration
import controls
import corun
import replay
import report
from replay import CONFIG, HERE, REPLAY, E3, E4, LOOP, digest, dump, read

sys.path.insert(0, str(HERE.parents[2]))
architecture = import_module("model.sm120-hybrid.architecture")
baseline = import_module("model.sm120-hybrid.baseline")
functional = import_module("model.sm120-hybrid.functional")
JOINT = "experiments.level2-sm120.e05-operator.andante.replay."
check, diagnostics, contention = (import_module(JOINT + n) for n in ("check", "diagnostics", "contention"))
require = architecture.require
CORUN = E4.parent / "20261208-analytical-v2/corun01"
TRAFFIC = Path("level2-sm120/e07-design-space/results/20261207-pr31-overlap-decision")


def receipts(archive, runs, cfg):
    files = read(runs / "sources.json")
    by_name = {Path(k).name: v for k, v in files.items()}
    sources = replay.sources()
    require(len(by_name) == len(files) == len(sources) + 1 and
            all(by_name.get(p.name) == digest(p) for p in sources), "Stale replay build")
    hashes = replay.input_hashes(archive, cfg)
    require(hashes == read(runs / "inputs.json"), "Stale joint inputs")


def schedules(archive, runs, cfg, k):
    cases = {}
    for name, args, flags in replay.plan(archive, cfg):
        if int(args[0]) != k:
            continue
        data = read(runs / (name + ".json"))
        check.verify(data)
        architecture.replay_identity(
            data, k, cfg["andante"], float(args[3]), float(args[4]),
            serialized="--no-overlap" in flags, slots=int(flags[1]), waves=int(args[6]),
            latency=float(args[5]), disjoint="--disjoint-key" in flags)
        cases[name.split("-", 1)[1]] = data
    for full, prefix in (("P2", "dense_P2"), ("P3", "dense")):
        require(cases[full]["waves"][:2] == cases[prefix]["waves"], "Event skipping changed a prefix")
    if k == 128:
        require(cases["unique_full"]["waves"][:2] == cases["disjoint"]["waves"],
                "Disjoint replay changed a prefix")
    return cases


def raw_checks(archive, out, fresh, holdout):
    root = archive / E4
    card = read(root / "calibration.json")
    evidence = dict(archived_anchors=card["anchors"])
    if fresh:
        if (fresh / "paired").is_dir():
            script = HERE / "paired/check.py"
            checked = subprocess.check_output([sys.executable, "-B", script, fresh / "paired",
                                               fresh / "inputs/seed-713", fresh / "ref85"])
            evidence["paired"] = json.loads(checked)["pilot"]
        probes = (fresh / "joined", fresh / "waves/q84", fresh / "waves/q86")
        require(all(digest(d / "gpgpusim.config") == digest(root / "evidence/joined-complete/gpgpusim.config")
                    for d in probes), "Conflicting FlashGPU-Sim hardware profiles")
        anchors = baseline.e4.validated_anchors(*probes, holdout)
        require(anchors == card["anchors"], "Unified replay changed the instruction anchors")
        evidence.update(unified_anchors=anchors, logs={str(d): digest(d / "simulation.log") for d in probes})
    for k in baseline.CONTEXTS:
        name = f"b32-h{k}k-q1024.json"
        prediction = baseline.csa.predict(read(root / "traces" / name), card)
        require(prediction == read(root / "predictions" / name), "Stale captured prediction")
    with (out / "bounds.json").open("w") as dest:
        subprocess.run([sys.executable, "-B", REPLAY.parent / "derive.py", archive / E3,
                        archive / calibration.PREFIXES, root, archive / LOOP / "fixture/artifacts/data"],
                       check=True, stdout=dest)
    return evidence, read(out / "bounds.json")


def traffic(archive, k, p3):
    probes = [read(archive / TRAFFIC / f"andante-e7-dec-{n}-5090-20261207-01/artifacts/bench.json")
              for n in ("adjacent", "framed")]
    if k == 512:
        return contention.analyze(p3, *probes, manifest=read(replay.inputs(archive, k)[0] / "manifest.json"))
    # The only paired native probe is 512K. Transfer once at full stress and
    # once with the incremental service scaled by useful Key bytes.
    result = dict(no_increment=contention.transfer(p3, 1))
    fraction = (p3["key_useful_bytes"] / (65536 * 512 * 1088))
    require(0 < fraction < 1, "Unexpected Key volume")
    for layout, probe, arm in zip(("adjacent", "framed"), probes, ("stream", "framed"), strict=True):
        pressure = contention.paired(probe, arm)["paired_ratio"]
        for label, weight in (("unscaled", 1), ("by_volume", fraction)):
            ratio = 1 + weight * (pressure - 1)
            result[f"{layout}_{label}"] = dict(applied_ratio=ratio, volume_fraction=fraction,
                                                 **contention.transfer(p3, ratio))
    return result


def reduce_case(archive, runs, cfg, k, software, cost, bounds):
    cases = schedules(archive, runs, cfg, k)
    p2, p3 = cases["P2"], cases["P3"]
    mhz = cfg["mhz"]["core"]
    prep = software["B1"]["prepare"]
    require(software["diagnostics"]["full"]["fastest_measured"] == baseline.OPT,
            "Revisit B1 selection for this collection")
    require(bounds["scheduled_grants"] == p3["grants"] and bounds["visible_scores"] == p3["score_elements"]
            and bounds["resource"]["before_prep_cycles"] <= p3["calibrated_last_output"],
            "Resource bound or grant count violated")
    sampled = sum(chunk["sample_tile_lanes"] for chunk in
                  read(archive / E4 / f"traces/b32-h{k}k-q1024.json")["chunks"])
    mem = cfg["dram"]
    peak = mem["channels"] * mem["bytes_per_burst"] * cfg["mhz"]["dram"] / (1000*mem["ticks_per_burst"])
    bridge = architecture.attribution(software, p2, p3, cost, sampled, mhz, peak*replay.efficiency(archive, cfg))
    arms = bridge["arms"]
    native = software["native"]
    diag = diagnostics.analyze(p2, p3)
    repeat = controls.persistent(archive, k)
    stress = traffic(archive, k, p3)
    sweep = architecture.sensitivity(software, p3, stress, repeat, diag)
    other_ms = median(replay.inputs(archive, j)[2] for j in cfg["workload"]["contexts_k"] if j != k)
    cross, _ = architecture.critical_path(p3, consumer_scale=other_ms / repeat["calibration_ms"])
    sweep["matched_calibration"] = {
        "both_local": software["alternatives"]["consumer_local"]["complete"] / arms["P3"]["complete"],
        "both_cross_context": software["alternatives"]["consumer_cross_context"]["complete"] / (prep + cross),
        "b1_cross_delta_p3_cross_context": arms["B1"]["complete"] / (prep + cross),
    }
    operator = dict(B0=arms["B0"], B1=arms["B1"], P3=arms["P3"], native=native,
                    raw={a: architecture.replay_arm(cases[a], prep, raw=True) for a in ("P2", "P3")},
                    speedup=architecture.ratios(arms["B1"], arms["P3"]), persistent=repeat)
    design = dict(joint=diag, contention=stress, slots4=diagnostics.summarize(cases["slots4"]))
    sweep["full_replays"] = {}
    for name in ("slots4", "bandwidth65", "unique_full", "unique_slow"):
        if name not in cases:
            continue
        arm = architecture.replay_arm(cases[name], prep)
        sweep["full_replays"][name] = dict(arm=arm, speedup=architecture.ratios(arms["B1"], arm),
                                           counters=diagnostics.summarize(cases[name]))
    sweep["prefix_only"] = {n: dict(two_wave_cycles=cases[n]["calibrated_release"],
                                    key=diagnostics.cache(cases[n]["key"]),
                                    dram_read_bytes=32*cases[n]["dram_reads"])
                            for n in ("dense", "disjoint", "latency125")}
    return operator, bridge, design, sweep


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--revision", required=True, help="Full Git commit of the staged source tree")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--binary", type=Path, help="Built joint replay executable")
    group.add_argument("--runs", type=Path, help="Complete replay.py output")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--marked", type=Path, help="Optional native optimized interval captures")
    p.add_argument("--fresh", type=Path, help="Directory containing joined and waves/{q84,q86}")
    p.add_argument("--holdout", type=Path, help="Independent seed-642807 references for --fresh")
    args = p.parse_args()
    if not __debug__ or not re.fullmatch("[0-9a-f]{40}", args.revision) or bool(args.fresh) != bool(args.holdout):
        p.error("Enable assertions, specify a full source revision, and pair --fresh with --holdout")
    archive, out = args.archive.resolve(), args.out.resolve()
    cfg = read(CONFIG)
    architecture.validate_config(cfg, (archive / E4 / "evidence/joined-complete/gpgpusim.config").read_text())
    paths = [out / stage for stage in report.STAGES]
    out.mkdir(parents=True, exist_ok=False)
    for d in paths:
        d.mkdir()
    raw = calibration.reduce(archive)
    validation = functional.validate(archive)
    print("Functional identity and all paper tensors passed", flush=True)
    sw = baseline.evaluate(archive / E4, archive / LOOP, args.marked)
    require(sw["core_mhz"] == cfg["mhz"]["core"], "Mismatched clock")
    dump(paths[0] / "software.json", sw)
    require(sw["validation"]["passed"], "Software regression failed")
    anchors, bounds = raw_checks(archive, paths[0], args.fresh, args.holdout)
    costs = {k: controls.motivation(archive, k, validation["contexts"][str(k)]) for k in (128, 512)}
    e4 = dict(raw_calibration=raw, functional=validation, anchors=anchors, validation=sw["validation"], controls=costs)
    print("Software validation, independent bounds and native controls passed", flush=True)
    if args.binary:
        runs = paths[1] / "replays"
        replay.run(archive, args.binary.resolve(), runs, args.jobs)
    else:
        runs = args.runs.resolve()
    receipts(archive, runs, cfg)
    records = [e4, {}, {}, {}, {}]
    for k in cfg["workload"]["contexts_k"]:
        key = str(k)
        values = reduce_case(archive, runs, cfg, k, sw["cases"][key], costs[128 if k == 128 else 512],
                             bounds["results"][key])
        for group, value in zip(records[1:], values, strict=True):
            group[key] = value
    dump(paths[3] / "corun.json", corun.analyze(archive / CORUN))
    for path, data in zip(paths, records, strict=True):
        dump(path / "summary.json", data)
        dump(path / "record.json", dict(stage=path.name, revision=args.revision, command=shlex.join(sys.argv),
                                        archive=str(archive), replay_dir=str(runs), config=cfg,
                                        replay_inputs=read(runs / "inputs.json"), build=read(runs / "sources.json"),
                                        cycles_per_ms=sw["core_mhz"]*1000, retrospective=True))
    report.generate(paths)
    print("Validated E4–E8 and wrote", out)


if __name__ == "__main__":
    main()

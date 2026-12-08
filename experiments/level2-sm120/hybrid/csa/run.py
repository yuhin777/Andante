"""Validate the common evidence, replay the study and emit E4–E8 records."""

import argparse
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
import flashgpu
import functional
import prepare
import software as baseline
from replay import E3, E4, E5, LOOP, dump, read

from model.hybrid import evaluate
from model.hybrid.workloads.csa import architecture

JOINT = "experiments.level2-sm120.e05-operator.andante.replay."
check, diagnostics, contention = (import_module(JOINT + n) for n in ("check", "diagnostics", "contention"))
require = architecture.require
CORUN = E4.parent / "20261208-analytical-v2/corun01"
TRAFFIC = Path("level2-sm120/e07-design-space/results/20261207-pr31-overlap-decision")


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


def raw_checks(archive, out, card):
    root = archive / E4
    for k in baseline.CONTEXTS:
        name = f"b32-h{k}k-q1024.json"
        prediction = baseline.csa.predict(read(root / "traces" / name), card)
        require(prediction == read(root / "predictions" / name), "Stale captured prediction")
    with (out / "bounds.json").open("w") as dest:
        subprocess.run([sys.executable, "-B", E5 / "derive.py", archive / E3,
                        archive / calibration.PREFIXES, root, archive / LOOP / "fixture/artifacts/data"],
                       check=True, stdout=dest)
    return read(out / "bounds.json")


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


def reduce_case(archive, cfg, k, software, cases, bridge, bounds):
    p2, p3 = cases["P2"], cases["P3"]
    prep = software["B1"]["prepare"]
    require(software["diagnostics"]["full"]["fastest_measured"] == baseline.OPT,
            "Revisit B1 selection for this collection")
    require(bounds["scheduled_grants"] == p3["grants"] and bounds["visible_scores"] == p3["score_elements"]
            and bounds["resource"]["before_prep_cycles"] <= p3["calibrated_last_output"],
            "Resource bound or grant count violated")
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
    cfg = replay.config()
    paths = [out / stage for stage in report.STAGES]
    out.mkdir(parents=True, exist_ok=False)
    for d in paths:
        d.mkdir()
    raw = calibration.reduce(archive)
    validation = functional.validate(archive)
    print("Functional identity and all paper tensors passed", flush=True)
    card, anchors = flashgpu.validate(archive / E4, cfg, args.fresh, args.holdout)
    sw = baseline.evaluate(archive / E4, archive / LOOP, args.marked, verified_card=card)
    require(sw["core_mhz"] == cfg["mhz"]["core"], "Mismatched clock")
    dump(paths[0] / "software.json", sw)
    require(sw["validation"]["passed"], "Software regression failed")
    bounds = raw_checks(archive, paths[0], card)
    costs = {k: controls.motivation(archive, k, validation["contexts"][str(k)]) for k in (128, 512)}
    e4 = dict(raw_calibration=raw, functional=validation, anchors=anchors, validation=sw["validation"], controls=costs)
    print("Software validation, independent bounds and native controls passed", flush=True)
    if args.binary:
        runs = paths[1] / "replays"
        replay.run(archive, args.binary.resolve(), runs, args.jobs)
    else:
        runs = args.runs.resolve()
    replay.receipts(archive, runs, cfg)
    matrix = {str(k): schedules(archive, runs, cfg, k) for k in cfg["workload"]["contexts_k"]}
    job = prepare.joint_request(archive, card, cfg, matrix)
    predictions, ledgers = evaluate(job)
    dump(paths[1] / "request.json", job)
    dump(paths[1] / "prediction.json", predictions)
    records = [e4, {}, {}, {}, {}]
    for key, cases in matrix.items():
        case = sw["cases"][key]
        require(all(ledgers[key]["arms"][name] == case[name] for name in ("B0", "B1")),
                "Portable predictor differs from the validation run")
        values = reduce_case(archive, cfg, int(key), case, cases, ledgers[key], bounds["results"][key])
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

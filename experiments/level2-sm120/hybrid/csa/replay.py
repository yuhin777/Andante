"""Run matched, cycle-stepped joint event replays. All outputs are local artifacts."""

import argparse
import csv
import hashlib
import json
import math
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from model.hybrid import Hardware
from model.hybrid.core import digest as content_digest
from model.hybrid.workloads.csa.architecture import require, validate_config

MODEL = ROOT / "model/hybrid"
CSA = MODEL / "workloads/csa"
REPLAY = CSA / "replay"
E5 = HERE.parents[1] / "e05-operator/andante"
CONFIG = CSA / "study.json"
PROFILE = MODEL / "hardware/rtx5090.json"
E4 = Path("level2-sm120/e04-validation/results/20261207-csa-O7ugsi6E")
LOOP = Path("level2-sm120/e05-operator/results/20261207-loop-5090")
E3 = Path("level1-rtx5090/e03-microarchitecture/results/calibration.csv")


def read(path):
    return json.loads(path.read_text())


def config():
    cfg = {**Hardware.load("rtx5090").spec, **read(CONFIG)}
    validate_config(cfg)
    return cfg


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def inputs(archive, k):
    h = f"h{k}"
    loop = archive / LOOP
    fixture = loop / "fixture/artifacts/data" / h
    trace = loop / ("bench03" if k == 512 else "bench04") / "artifacts/data" / h
    record = read(trace / "native.json")["results"]["consumer"]
    ms = median(record["samples_ms"])
    if not math.isfinite(ms) or ms <= 0 or ms != record["median_ms"]:
        raise ValueError("Invalid uninstrumented consumer median")
    return fixture, trace, ms


def sustained_gbs(archive, cfg):
    mem = cfg["dram"]
    peak = Hardware("rtx5090", cfg).peak_gbs
    with (archive / E3).open() as stream:
        row, = [r for r in csv.DictReader(stream) if r["probe"] == mem["calibration"]]
    gbs = float(row["median"])
    if not 0 < gbs <= peak or row["unit"] != "GB/s":
        raise ValueError("Invalid E3 copy measurement")
    return gbs


def efficiency(archive, cfg):
    return sustained_gbs(archive, cfg) / Hardware("rtx5090", cfg).peak_gbs


def plan(archive, cfg, *, primary_only=False):
    arch = cfg["andante"]
    eff = efficiency(archive, cfg)
    for k in reversed(cfg["workload"]["contexts_k"]):
        fixture, trace, ms = inputs(archive, k)
        designs = [
            ("P3", arch["slots"], eff, 1, arch["waves"], []),
            ("P2", arch["slots"], eff, 1, arch["waves"], ["--no-overlap"]),
            ("slots4", 4, eff, 1, arch["waves"], []),
            ("bandwidth65", arch["slots"], 0.65, 1, arch["waves"], []),
            ("dense", arch["slots"], eff, 1, 2, ["--serial"]),
            ("dense_P2", arch["slots"], eff, 1, 2, ["--serial", "--no-overlap"]),
            ("latency125", arch["slots"], eff, 1.25, 2, []),
            ("disjoint", arch["slots"], eff, 1, 2, ["--disjoint-key"]),
        ]
        if k == 128:
            designs.extend([
                ("unique_full", 6, eff, 1, 26, ["--disjoint-key"]),
                ("unique_slow", 6, 0.65, 1, 26, ["--disjoint-key"]),
            ])
        for arm, slots, bandwidth, latency, waves, extra in designs:
            if primary_only and arm not in ("P2", "P3"):
                continue
            args = [k, fixture, trace, ms, bandwidth, latency, waves, int(arm.startswith("dense"))]
            flags = ["--slots", slots, "--panels", arch["panels"], "--registers", arch["registers"]]
            yield f"h{k}-{arm}", list(map(str, args)), list(map(str, flags + extra))


def sources():
    return [CONFIG, PROFILE, MODEL / "hardware/cache.hpp", *sorted(REPLAY.glob("*.hpp")), REPLAY / "joint.cpp",
            REPLAY / "reader_adapter.py", REPLAY / "scores_replay.h",
            *(MODEL / "hardware/andante" / name for name in ("scan.h", "types.h", "wave.h"))]


def input_hashes(archive, cfg):
    hashes = {E3.as_posix(): digest(archive / E3)}
    for k in cfg["workload"]["contexts_k"]:
        fixture, trace, _ = inputs(archive, k)
        for p in [*(fixture / f"{n}.bin" for n in ("ids", "extra", "local")),
                  trace / "trace.bin", trace / "native.json"]:
            hashes[str(p.relative_to(archive))] = digest(p)
    return hashes


def receipts(archive, runs, cfg):
    files = read(runs / "sources.json")
    by_name = {Path(k).name: v for k, v in files.items()}
    expected = sources()
    require(len(by_name) == len(files), "Duplicate replay source")
    # The original replay bound one combined configuration. Accept that exact
    # receipt only while the split files describe the identical configuration.
    if "sm120.json" in by_name:
        require(by_name.pop("sm120.json") == "059d468b385cdac261123323d5a744224ab5c81fac7f7f48fb07ba9c65cc1b77"
                and content_digest(cfg) == "60020044897c4f9b0b62fc4949aef62691c6413b78b1c555404d9e9a8b67ce43",
                "Stale combined profile")
        expected = [p for p in expected if p not in (CONFIG, PROFILE)]
    require(len(by_name) == len(expected) + 1 and
            all(by_name.get(p.name) == digest(p) for p in expected), "Stale replay build")
    hashes = input_hashes(archive, cfg)
    require(hashes == read(runs / "inputs.json"), "Stale joint inputs")


def run(archive, binary, out, jobs, *, primary_only=False):
    cfg = config()
    out.mkdir(parents=True, exist_ok=False)
    tasks = list(plan(archive, cfg, primary_only=primary_only))
    dump(out / "sources.json", {str(p): digest(p) for p in [*sources(), binary]})
    dump(out / "inputs.json", input_hashes(archive, cfg))

    def execute(task):
        name, args, flags = task
        dest = out / (name + ".json")
        cmd = [str(binary), *args, str(dest), *flags]
        with (out / (name + ".log")).open("w") as log:
            print(shlex.join(cmd), file=log, flush=True)
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
            subprocess.run(["python3", REPLAY / "check.py", dest], check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        print("Passed", name, flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(execute, tasks))
    if primary_only:
        return
    for k in cfg["workload"]["contexts_k"]:
        for arm, prefix in (("P3", "dense"), ("P2", "dense_P2")):
            subprocess.run(["python3", REPLAY / "check.py", out / f"h{k}-{arm}.json",
                            "--dense", out / f"h{k}-{prefix}.json"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "binary", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--primary-only", action="store_true", help="Produce only the six P2/P3 schedules")
    args = parser.parse_args()
    run(args.archive.resolve(), args.binary.resolve(), args.out.resolve(), args.jobs, primary_only=args.primary_only)

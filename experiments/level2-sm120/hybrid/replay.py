"""Run matched, cycle-stepped joint event replays. All outputs are local artifacts."""

import argparse
import csv
import hashlib
import json
import math
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[2] / "model/sm120-hybrid"
REPLAY = HERE.parent / "e05-operator/andante/replay"
CONFIG = MODEL / "sm120.json"
E4 = Path("level2-sm120/e04-validation/results/20261207-csa-O7ugsi6E")
LOOP = Path("level2-sm120/e05-operator/results/20261207-loop-5090")
E3 = Path("level1-rtx5090/e03-microarchitecture/results/calibration.csv")


def read(path):
    return json.loads(path.read_text())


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


def efficiency(archive, cfg):
    mem = cfg["dram"]
    peak = (mem["channels"] * mem["bytes_per_burst"] * cfg["mhz"]["dram"]
            / (1000 * mem["ticks_per_burst"]))
    with (archive / E3).open() as stream:
        row, = [r for r in csv.DictReader(stream) if r["probe"] == mem["calibration"]]
    eff = float(row["median"]) / peak
    if not 0 < eff <= 1 or row["unit"] != "GB/s":
        raise ValueError("Invalid E3 copy measurement")
    return eff


def plan(archive, cfg):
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
            args = [k, fixture, trace, ms, bandwidth, latency, waves, int(arm.startswith("dense"))]
            flags = ["--slots", slots, "--panels", arch["panels"], "--registers", arch["registers"]]
            yield f"h{k}-{arm}", list(map(str, args)), list(map(str, flags + extra))


def sources():
    return [CONFIG, *sorted(REPLAY.glob("*.hpp")), REPLAY / "joint.cpp",
            REPLAY / "reader_adapter.py", REPLAY / "scores_replay.h",
            *(MODEL.parent / "andante-sm120" / name for name in ("scan.h", "types.h", "wave.h"))]


def input_hashes(archive, cfg):
    hashes = {E3.as_posix(): digest(archive / E3)}
    for k in cfg["workload"]["contexts_k"]:
        fixture, trace, _ = inputs(archive, k)
        for p in [*(fixture / f"{n}.bin" for n in ("ids", "extra", "local")),
                  trace / "trace.bin", trace / "native.json"]:
            hashes[str(p.relative_to(archive))] = digest(p)
    return hashes


def run(archive, binary, out, jobs):
    cfg = read(CONFIG)
    out.mkdir(parents=True, exist_ok=False)
    tasks = list(plan(archive, cfg))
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
    for k in cfg["workload"]["contexts_k"]:
        for arm, prefix in (("P3", "dense"), ("P2", "dense_P2")):
            subprocess.run(["python3", REPLAY / "check.py", out / f"h{k}-{arm}.json",
                            "--dense", out / f"h{k}-{prefix}.json"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "binary", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(args.archive.resolve(), args.binary.resolve(), args.out.resolve(), args.jobs)

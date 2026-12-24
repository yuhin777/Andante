"""Predict range traffic and service with no access to joint outcomes."""
import argparse
import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median

MODELS = ("M0 M1 M2 M3 M4 M5 fifo ways8 ways32 cap48 cap80 private no_merge skew "
          "dominant equal warp I_first A_first sample128").split()
EXTRA = ("sample8",)
HEADER = ("case,mode,variant,lag_ns,lr,lw,dr,dw,k_lr,k_dr,k_unique,kv_dr,i_ns,a_ns,elapsed_ns,"
          "overlap_ns,joined,retries,blocked,passes,residual,prep_s,warm_s,run_s")


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def get_times(path, design):
    if path is None:
        # Execution test and unconditional prior only. No on-panel measurements.
        return {name: dict(I=(i := int(float(r[0]["history_stride"])/544*8*int(r[0]["p"])/2.73)),
                           A=1600000, control_I=i, pi=i, pa=1600000)
                for name, r in design.items()}
    data = rows(path)
    result = defaultdict(dict)
    allowed = set(next(iter(design.values()))[0]) | {
        "i_ns", "a_ns", "elapsed_ns", "pilot_i_ns", "pilot_a_ns"}
    for r in data:
        require(not (r.keys()-allowed), "solo input contains extra fields")
        case, mode = r["case"], r["mode"]
        d = result[case]
        require(mode in ("A", "I", "control_I") and mode not in d, "non-solo or duplicate")
        d[mode] = float(r["a_ns" if mode == "A" else "i_ns"])
        for k, s in (("pi", "pilot_i_ns"), ("pa", "pilot_a_ns")):
            val = int(r[s])
            require(d.setdefault(k, val) == val, "ambiguous pilot")
    require(result.keys() == design.keys(), "missing case")
    return result


def main(args):
    design = defaultdict(list)
    for r in rows(args.design/"design.csv"):
        design[r["case"]].append(r)
    files = json.loads((args.design/"sources.json").read_text())
    for f in files.values():
        path = args.maps/f["file"]
        require(hashlib.sha256(path.read_bytes()).hexdigest() == f["map_sha256"], path)
    calib = {x['profile']:x for x in rows(args.calibration)}
    ports = [r for r in rows(args.ports) if r["series"] == "time"]
    rates = [mean(float(p["gbps"]) for p in ports if p["probe"].startswith(s))
             for s in ("L2", "DRAM")]
    times = get_times(args.solos, design)
    def execute(job):
        name, variant = job
        points = design[name]
        r, t = points[0], times[name]
        geom = [r[k] for k in "length fan local ratio p n_i n_a".split()]
        geom += [int(r["state"] == "warm"), r["history_stride"], r["k_bytes"]]
        prior = [calib[r["profile"]][k] for k in "read write writeback cold_read".split()]
        path = args.maps/files[r["key"]]["file"]
        header = [name, variant, path, *geom, t["I"], t["A"], t["control_I"],
                  *rates, *prior, len(points)]
        body = ' '.join(map(str,header))+"\n"
        for d in points:
            p = int(d["lag_pct"])
            lag = t["pi"]*p//100 if p >= 0 else -(t["pa"]*(-p)//100)
            body += f"{d['mode']} {lag}\n"
        res = subprocess.run([args.engine.resolve()], text=True, input=body, capture_output=True)
        require(not res.returncode and len(res.stdout.splitlines()) == len(points),
                (name, variant, res.returncode, res.stderr))
        return res.stdout

    jobs = [(name, v) for v in (args.models or MODELS) for name in design]
    if not args.models:
        jobs.extend((name, v) for name,r in design.items() for v in EXTRA
                    if r[0]["deep"] == "1" and r[0]["setup"]=="cold8")
    with args.out.open("x") as f, ThreadPoolExecutor(args.workers) as pool:
        print(HEADER, file=f)
        for lines in pool.map(execute, jobs):
            f.write(lines)
            f.flush()


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for key in ("design","engine","maps","calibration","ports","solos","out"):
        a.add_argument("--"+key, type=Path, required=key!="solos")
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--models", nargs="+", choices=[*MODELS,*EXTRA])
    main(a.parse_args())

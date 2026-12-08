"""Rebuild a local SM120 database from independent, allowlisted device probes."""
import argparse
import csv
from hashlib import sha256
import json
from itertools import product
import math
from pathlib import Path
from statistics import mean, median

import hardware

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())
TRAIN = set(PROTOCOL["calibration"]["probes"])
DEV = {x for x in PROTOCOL["development"]["micro"] if x.startswith("shared_")}
SHA_CU = "0d92690fc88a64db1ab5429ac8ad52b46b5e20dc34f49d135ee84bc68f1ee2f0"
SHA_PREFIX = "4e55e821842add39b3336bc3f2bb5722c66edb3f318d75ea346291c91025c1f1"
E3 = "332692984f3eea84861070ea41491f85cc3abbb4"
REPS = set(range(13))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f, skipinitialspace=True))


def record(db, key, samples, source, method, domain):
    if not samples or not all(math.isfinite(x) and x > 0 for x in samples):
        raise ValueError(f"Invalid samples for {key}")
    db["parameters"][key].update(
        value=median(samples), low=min(samples), high=max(samples), category="B",
        source=source, method=method, applicability=domain, samples=len(samples),
        uncertainty="Sample extrema only. Does not bound cross-kernel transfer error.",
        revision=hardware.REVISION + "/" + db["evidence"][source.split("#")[0]])


def paired(probe, data, mhz):
    """Check the frozen E3 launch geometry and return one estimate per pair."""
    if probe == "dram_copy":
        loops, grid, threads, work, unit = {1}, 5440, 256, 8 * (96 << 20), "ms"
    else:
        loops, grid, threads, work, unit = {32, 160}, 1, 32, 1, "cycles"
        if probe.endswith("_dep"):
            work = 8
        elif probe.endswith("_ind"):
            threads, work = 512, 16 * 4 * 8
        elif probe.startswith("shared_"):
            threads, work = 512, 512 * 8 * (16 if probe == "shared_v4" else 4)
        elif probe.startswith(("l1_", "l2_")):
            loops, work = {257, 1031}, 8
        elif probe not in ("barrier_only", "bulk_448B"):
            raise ValueError(f"Unknown E3 probe {probe}")
    pairs = {rep: {} for rep in REPS}
    for r in data:
        rep, n, t = int(r["rep"]), int(r["loops"]), float(r["duration"])
        if (rep not in REPS or n not in loops or n in pairs[rep]
                or (int(r["blocks"]), int(r["threads"]), int(r["work"]), r["unit"])
                != (grid, threads, n * work, unit) or not math.isfinite(t) or t <= 0):
            raise ValueError(f"Invalid geometry, units or repetition for {probe}")
        pairs[rep][n] = t
    result = []
    for pair in pairs.values():
        if set(pair) != loops:
            raise ValueError(f"Incomplete repetitions for {probe}")
        if unit == "ms":
            result.append(work / (pair[1] * mhz * 1000))
            continue
        delta = pair[max(loops)] - pair[min(loops)]
        if delta <= 0:
            raise ValueError(f"Nonpositive timing delta for {probe}")
        step = delta / ((max(loops) - min(loops)) * work)
        result.append(1 / step if probe.endswith("_ind") or probe.startswith("shared_") else step)
    return result


def calibrate(root):
    db = hardware.database()
    evidence = db["evidence"]
    env = (root / "environment.txt").read_text()
    check = (root / "validation.log").read_text()
    if ("NVIDIA GeForce RTX 5090, GPU-" not in env or
            SHA_CU + "  calibration.cu" not in env or
            SHA_PREFIX + "  selection_prefix.cu" not in (root / "long-context/sources.sha256").read_text()
            or not check.startswith("device=NVIDIA GeForce RTX 5090 SMs=170 l2_bytes=100663296 "
                                    "shm_per_sm=102400 warp=32\nPASS ")):
        raise ValueError("Require validated RTX 5090 E3 binaries and device properties")
    for f in ("validation.log", "environment.txt", "clocks.csv", "long-context/prefix.csv",
              "long-context/sources.sha256"):
        evidence[f] = digest(root / f)
    evidence["source_commit"] = E3
    record(db, "l2_bytes", [int(check.split("l2_bytes=")[1].split()[0])], "validation.log",
           "cudaDeviceProp.l2CacheSize", "Installed GPU, physical capacity before interference")
    clocks = [int(r["clocks.current.sm [MHz]"].split()[0]) for r in rows(root / "clocks.csv")
              if r["pstate"] in ("P0", "P1", "P2") and int(r["utilization.gpu [%]"].split()[0]) > 0]
    record(db, "mhz", clocks, "clocks.csv", "Median active nvidia-smi P0/P1/P2 clock",
           "E3 session telemetry, not per-probe clock locks")
    raw = [r for r in rows(root / "samples.csv") if r["probe"] in TRAIN]
    evidence["samples.csv"] = sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()
    for p in sorted(TRAIN):
        vals = paired(p, [r for r in raw if r["probe"] == p], median(clocks))
        method = "Median paired delta cycles / delta work"
        if p.endswith("_dep"):
            key, domain = p[:-4] + "_latency", "One warp, one feedback chain including loop control"
        elif p.endswith("_ind"):
            key, domain = p[:-4] + "_rate", "16 resident warps, four independent chains each"
            method = "Median paired delta warp instructions / delta cycles"
        elif p == "shared_stride1":
            key, domain = "shared_scalar_bw", "16 warps, 4 B/lane, stride one, checked sums"
            method = "Median paired delta payload bytes / delta cycles"
        elif p == "dram_copy":
            key, domain = "dram_bw", "Coalesced 384 MiB read plus disjoint write, 5440 CTAs"
            method = "Median bytes / (CUDA event ms x active MHz x 1000)"
        else:
            key, domain = {
                "l1_ca_16KiB": ("l1_latency", "Warm .ca 16 KiB dependent ring, includes addressing"),
                "l2_cg_4MiB": ("l2_latency", "Warm .cg 4 MiB dependent ring, includes addressing"),
                "bulk_448B": ("bulk448", "Warm serial 448 B copy, phase handshake and destination read"),
                "barrier_only": ("mbarrier", "One lane arrival and parity wait, no copy"),
            }[p]
        record(db, key, vals, "samples.csv#" + p, method, domain)
    prefix = rows(root / "long-context/prefix.csv")
    if len(prefix) != len(REPS) or {int(r["repetition"]) for r in prefix} != REPS:
        raise ValueError("Incomplete prefix series")
    record(db, "prefix_latency", [(int(r["long_cycles"]) - int(r["short_cycles"])) / (512 - 64)
                                  for r in prefix], "long-context/prefix.csv",
           "Paired delta cycles / 448 scans", "One warp, five dependent shuffle-add steps")
    return db


INDEPENDENT = {
    "launch": "Graph replay of 256 sequential empty nodes, event span divided by node count",
    "barrier": "One 384-thread CTA, 8192 back-to-back synchronizations",
    "shuffle_rate": "32 active warps, one dependent XOR shuffle chain per warp",
    "reduce_rate": "32 active warps, one dependent unsigned max reduction chain per warp",
    "dram_latency": "8192 dependent .cg loads, 128 B spacing in a shuffled 512 MiB ring",
    "l2_bw": "128 warm 32 MiB .cg sweeps, 16 B/lane, 1360 blocks of 256 threads",
}


def independent_samples(table, db):
    expected = list(INDEPENDENT) * len(REPS)
    if [r["probe"] for r in table] != expected:
        raise ValueError("Require 13 complete, ordered sets of independent probes")
    groups = {k: [] for k in INDEPENDENT}
    for r in table:
        name = r["probe"]
        value = float(r["value"])
        if (set(r) != {"probe", "value", "unit"} or not 0 < value < math.inf
                or r["unit"] != db["parameters"][name]["unit"]):
            raise ValueError(f"Invalid calibration sample: {name}")
        groups[name].append(value)
    return groups


def supplement(root, db):
    """Import additional independent probes without admitting workload timers."""
    log = (root / "validation.log").read_text().splitlines()
    if (len(log) != 17 or log[0] != "device=NVIDIA GeForce RTX 5090 SMs=170 l2_bytes=100663296"
            or log[-1] != "PASS ring endpoints, vector sums, shuffle and reduction checks"
            or not all(line.startswith(f"rep={rep} clock_mhz=") and
                       0 < float(line.split("=")[-1]) < math.inf
                       for rep, line in enumerate(log[1:-1], start=-2))):
        raise ValueError("Missing validated independent RTX 5090 probes")
    manifest = (root / "SHA256SUMS").read_text().splitlines()
    for name in ("independent.cu", "independent.csv", "independent.sass.gz", "validation.log"):
        sha = digest(root / name)
        if f"{sha}  {name}" not in manifest:
            raise ValueError(f"Probe manifest mismatch: {name}")
        db["evidence"]["independent/" + name] = sha
    if digest(Path(__file__).parent / "probes/independent.cu") != digest(root / "independent.cu"):
        raise ValueError("Independent probe implementation changed")
    db["evidence"]["independent/environment.txt"] = digest(root / "environment.txt")
    groups = independent_samples(rows(root / "independent.csv"), db)
    for name, samples in groups.items():
        record(db, name, samples, "independent/independent.csv#" + name,
               "Median of 13 samples from probes/independent.cu with per-repeat clock conversion "
               "for event spans", INDEPENDENT[name])
    params = db["parameters"]
    bw, lat = params["l2_bw"], params["l2_latency"]
    required = math.ceil(bw["value"] * lat["value"] / (params["sms"]["value"] * 32))
    params["mlp"].update(
        value=required, low=min(48, required), high=max(768, required),
        source="l2_bw and l2_latency from independent and E3 runs",
        method="Ceil of median L2 bytes/cycle x warm dependent cycles / (SMs x 32 B)",
        applicability="Estimated native sector demand at the observed L2 streaming rate",
        uncertainty="Little's law proxy across two RTX 5090 boards. Sweep 1 to 16 sectors/warp. "
                    "No physical queue capacity was observed.",
        revision=hardware.REVISION + "/" + bw["revision"].split("/")[-1] + "/" +
                 lat["revision"].split("/")[-1])
    return db


def shared_rate(hw, stride=1, words=1):
    """Payload ceiling for a warp of distinct aligned accesses, no broadcast."""
    if stride < 1 or words not in (1, 4) or (words == 4 and stride != 1):
        raise ValueError("Unsupported shared-memory pattern")
    conflict = math.gcd(stride, hw["shared_banks"])
    return min(hw["shared_scalar_bw"] * words, hw["shared_bw"] / conflict)


def validate(root, db):
    hw = hardware.values(db)
    data = rows(root / "samples.csv")
    points = []
    for probe in sorted(DEV):
        pred = (shared_rate(hw, words=4) if probe == "shared_v4"
                else shared_rate(hw, stride=int(probe.removeprefix("shared_stride"))))
        rates = paired(probe, [r for r in data if r["probe"] == probe], hw["mhz"])
        actual = median(rates)
        # Compare elapsed cycles at fixed payload so APE has the same orientation as kernel time.
        payload = 512 * 8 * (160 - 32) * (16 if probe == "shared_v4" else 4)
        cycles, forecast = payload / actual, payload / pred
        points.append(dict(probe=probe, actual_bw=actual, predicted_bw=pred,
                           actual_cycles=cycles, predicted_cycles=forecast,
                           mad_cycles=median(abs(payload / rate - cycles) for rate in rates),
                           absolute_us=abs(forecast - cycles) / hw["mhz"],
                           ape=abs(forecast / cycles - 1), bandwidth_ape=abs(pred / actual - 1)))
    errors = sorted(p["ape"] for p in points)
    return dict(scope="Development shared-memory subset only", points=points,
                mape=mean(errors), p90=errors[math.ceil(.9 * len(errors)) - 1],
                worst=max(points, key=lambda p: p["ape"])["probe"],
                bandwidth_mape=mean(p["bandwidth_ape"] for p in points),
                threshold=PROTOCOL["acceptance"]["micro_mape"], complete=False)


def verify_probe(root, db, group, source):
    if digest(root/source) != digest(Path(__file__).parent/"probes"/source):
        raise ValueError(f"{source} differs from captured probe")
    for name in (source, "check.log", "probe.csv"):
        db["evidence"][group+"/"+name] = digest(root/name)


def branches(root, db):
    """Subtract the ungated register loop. Measure the extra partial-warp path separately."""
    if (root/"check.log").read_text().strip() != "PASS NVIDIA GeForce RTX 5090 register branches and masks":
        raise ValueError("missing register validation")
    verify_probe(root, db, "branch", "branch.cu")
    samples = {}
    for line in rows(root/"probe.csv"):
        if (list(line) != "warps gated active steps rep median_cycles max_cycles".split() or
                not 0 < int(line["median_cycles"]) <= int(line["max_cycles"])):
            raise ValueError("invalid branch probe")
        key = tuple(int(line[k]) for k in ("warps","gated","active","steps","rep"))
        if key in samples:
            raise ValueError("duplicate branch measurement")
        samples[key] = int(line["median_cycles"])
    exp = {(w,g,a,s,r) for w,s,r in product((1,4,8,16),(512,4096),range(13))
           for g,a in ((0,32),(1,8),(1,16),(1,24),(1,32))}
    if set(samples) != exp:
        raise ValueError("incomplete branch sweep")
    def span(g,a,r):
        return (samples[1,g,a,4096,r]-samples[1,g,a,512,r]) / (4096-512)
    for key, hi, lo in (("warp_gate", (1,32), (0,32)), ("partial_mask", (1,16), (1,32))):
        record(db, key, [span(*hi,r)-span(*lo,r) for r in range(13)], "branch/probe.csv#"+key,
               "Paired long-short slopes, gated minus plain or half warp minus full warp",
               "One warp per SM, runtime false alternative, register-only FFMA recurrence")


def coop(root, db):
    """Only the 170-CTA arms 0 to 2 are calibration inputs."""
    if (root/"check.log").read_text().strip() != (
            "PASS NVIDIA GeForce RTX 5090 cooperative grids, releases and returned tickets"):
        raise ValueError("missing cooperative grid validation")
    verify_probe(root, db, "cooperative", "sync_grid.cu")
    samples = {}
    for line in rows(root/"probe.csv"):
        if (list(line) != "blocks phase steps rep median_cycles max_cycles".split() or
                not 0 < int(line["median_cycles"]) <= int(line["max_cycles"])):
            raise ValueError("invalid cooperative grid fields")
        k = tuple(int(line[x]) for x in ("blocks","phase","steps","rep"))
        if k in samples:
            raise ValueError("duplicate grid observation")
        samples[k] = int(line["median_cycles"])
    if samples.keys() != set(product((1,85,170), range(4), (64,512), range(13))):
        raise ValueError("incomplete cooperative grid")
    def span(phase, rep):
        return (samples[170,phase,512,rep] - samples[170,phase,64,rep]) / (512-64)
    for phase,key in enumerate(("grid_sync","fence","counter_latency")):
        values = [span(phase,i) - (span(0,i) if phase else 0) for i in range(13)]
        record(db, key, values, "cooperative/probe.csv#"+str(phase),
               "Median 512 minus 64 iteration slope" + (" minus matched grid barrier" if phase else ""),
               "170 cooperative 384-thread CTAs, 72 KiB reserved per SM, isolated address per writer")


def loaded(root, db):
    """Measure saturated sector service using disjoint dependent lane chains."""
    filename = "latency/probe.csv"
    if (root / "check.log").read_text().strip() != "PASS NVIDIA GeForce RTX 5090, all dependent chain endpoints":
        raise ValueError("incomplete or wrong-device chase")
    db["evidence"][filename] = digest(root / "probe.csv")
    verify_probe(root, db, "latency", "latency.cu")
    data = rows(root / "probe.csv")
    expected = set(product((8,512), (1,32), (1,170), (1,2,4,8,16,32), range(9)))
    for r in data:
        if (list(r) != "mib words_per_step blocks warps rep median_cycles max_cycles mhz".split()
                or not 0 < float(r["median_cycles"]) <= float(r["max_cycles"]) < math.inf
                or not 0 < float(r["mhz"]) < math.inf):
            raise ValueError("invalid loaded latency fields")
        identity = tuple(int(r[k]) for k in ("mib","words_per_step","blocks","warps","rep"))
        if identity not in expected:
            raise ValueError("unrecognized or duplicate loaded latency sample")
        expected.remove(identity)
    if expected:
        raise ValueError("missing loaded latency sample")
    for mib, key in ((8, "l2"), (512, "dram")):
        sat = [r for r in data if (int(r["mib"]), int(r["words_per_step"]),
               int(r["blocks"]), int(r["warps"])) == (mib, 1, 170, 32)]
        if len(sat) != 9 or {int(r["rep"]) for r in sat} != set(range(9)):
            raise ValueError("missing or duplicate chase sample")
        rates = [170*32*32*32/float(r["max_cycles"]) for r in sat]
        record(db, key + "_scatter_bw", rates, filename+"#"+key,
               "170 SMs x 32 warps x 32 sectors x 32 bytes / slowest warp cycles per step",
               f"Dependent irregular .cg sector loads, {mib} MiB shuffled ring, hot repeats")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validate", type=Path)
    parser.add_argument("--independent", type=Path)
    parser.add_argument("--loaded", type=Path)
    parser.add_argument("--dependency", type=Path)
    parser.add_argument("--cooperative", type=Path)
    parser.add_argument("--branch", type=Path)
    parser.add_argument("--dispatch", type=Path)
    args = parser.parse_args()
    db = calibrate(args.results)
    if args.independent:
        supplement(args.independent, db)
    if args.loaded:
        loaded(args.loaded, db)
    if args.dispatch:
        import dispatch_check
        dispatch_check.calibrate(args.dispatch, db)
    if args.branch:
        branches(args.branch, db)
    if args.cooperative:
        coop(args.cooperative, db)
    if args.dependency:
        from dependency import import_stream
        import_stream(args.dependency, db)
    hardware.values(db)
    args.output.write_text(json.dumps(db, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if args.validate:
        result = validate(args.results, db)
        args.validate.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

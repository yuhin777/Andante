"""Audit a sealed operator sweep. Freeze native candidates before confirmation."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median

from benchmark import ARMS, COUNTS, PROTOCOL, order
from dispatch import dispatch
from suite import CHECK_OFFSETS, LENGTHS, MODELS, OFFSETS, digest, inventory, jobs, validate


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def norm(uuid):
    return uuid.lower().removeprefix("gpu-")


def band(values):
    """Deterministic run-level median interval, conditional on seed and resident pool."""
    rng = random.Random(1949)
    draws = sorted(median(rng.choices(values, k=len(values))) for _ in range(2000))
    return [draws[49], draws[1950]]


def valid(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def summarize(row, tier):
    reps, warm, short, long = PROTOCOL[tier]
    b = row["batch"]
    require(row["verified"] is True and row["finite_rows"] == b * 1024 and
            (row["pairs"], row["warm_epochs"], row["windows"]) == (reps, warm, [short, long]),
            "Incorrect window sizes")
    require(row["steady"] == (row["pool"] > b), "No replacement prefix")
    if row["steady"]:
        require(row["rows_per_window"] == [b * 1024 * short, b * 1024 * long] and
                row["rows_after_window"] == b * 1024, "Window count or drain bias")
    data = row["samples"]
    if tier == "check":
        require(not data, "Checks cannot be target samples")
        return {}
    require([(v["pair"], v["arm"]) for v in data] ==
            [(i, arm) for i in range(reps) for arm in order(i)], "Unpaired or missing runs")
    result = {}
    windows = {}
    for arm in ARMS:
        samples = [s for s in data if s["arm"] == arm]
        for s in samples:
            require(s["t0_us"] == 0 and all(valid(s[k]) for k in
                    ("final_us", "index_to_output_us", "first_qk_us", "unmarked_us")) and
                    abs(s["final_us"] - s["first_qk_us"] - s["index_to_output_us"]) <=
                    max(.5, 1e-5 * s["final_us"]), "Invalid same-execution endpoints")
        stats = {k: median(s[k] for s in samples) for k in
                 ("final_us", "index_to_output_us", "first_qk_us", "unmarked_us")}
        stats["marker_delta"] = stats["final_us"] / stats["unmarked_us"] - 1
        if b == 1 and arm == "serial":
            for key in ("index_us", "map_attention_us"):
                require(all(valid(s[key]) for s in samples), key)
                stats[key] = median(s[key] for s in samples)
            require(all(s["index_us"] + s["map_attention_us"] <= s["index_to_output_us"] +
                        max(.5, 1e-5 * s["final_us"]) for s in samples), "Invalid stage duration")
        if row["steady"]:
            require(all(len(s["window_us"]) == 2 and all(map(valid, s["window_us"]))
                        and s["window_us"][1] > s["window_us"][0] for s in samples), "Bad window")
            a, z = ([row["rows_per_window"][k] * 1e6 / s["window_us"][k]
                     for s in samples] for k in range(2))
            windows[arm] = z
            stats.update(rows_s=median(z), median_95=band(z), window_drift=median(a) / median(z) - 1)
        result[arm] = stats
    if windows:
        ratios = [b / a for a, b in zip(windows["serial"], windows["pipeline"], strict=True)]
        result["paired_pipeline_over_serial"] = dict(median=median(ratios), median_95=band(ratios))
    return result


def fingerprints(requests, key):
    hashes = [q[key] for q in requests]
    require(all(isinstance(x, str) and len(x) == 64 and
                all(c in "0123456789abcdef" for c in x) for x in hashes), key)
    return hashes


def cell(path, model, length, tier, offset, uuid, source_pins, counts, spare):
    r = read(path / "run.json")
    require((r["schema"], r["workload"], r["context"], r["tier"], r["seed_offset"], r["rows"]) ==
            ("sm120.operator.v1", model, length, tier, offset, 1024), str(path))
    gpu = r["device"]
    require(norm(gpu["uuid"]) == norm(uuid) and gpu["sm"] == [12, 0], "Device changed")
    if tier != "check":
        require(gpu["sms"] == 170 and gpu["gpu"] == "NVIDIA GeForce RTX 5090", "Wrong target")
    require(r["source_hashes"] == source_pins, "Mismatched source bundle")
    require(r["counts"] == counts and all(type(b) is int for b in r["counts"]) and
            r["request_pool"] == "cyclic_private_prefixes" and r["spare"] == spare,
            "Unexpected batch ladder or pool policy")
    requests = r["requests"]
    inputs = fingerprints(requests, "inputs_sha256")
    hidden = fingerprints(requests, "hidden_sha256")
    require(requests and len(set(inputs)) == len(set(hidden)) == len(requests)
            and len(set(fingerprints(requests, "weights_sha256"))) == 1
            and len({q["contract"] for q in requests}) == 1, "Input alias or layer change")
    for i, q in enumerate(requests):
        seed = (713 if model == "csa" else 20261210) + offset + i * 97
        require(q["seed"] == seed and q["results_sha256"] == q["checked_sha256"],
                "Corrupt fixture identity")
    require(digest(path / "first.i32") == r["ids"]["sha256"] == requests[0]["ids_sha256"],
            "First-request ID digest")
    require(r["conversion"]["verified"] and r["conversion"]["history_bytes"] == 0,
            "Recurring conversion control failed")
    require(len(r["conversion"]["samples_us"]) == (0 if tier == "check" else PROTOCOL[tier][0])
            and all(map(valid, r["conversion"]["samples_us"])), "Conversion sample count")
    out = {}
    for x in r["cases"]:
        b = x["batch"]
        needed = b + ((b if spare == "double" else 1) if x["steady"] else 0)
        require(type(b) is int and type(x["steady"]) is bool and
                x == read(path / f"b{b}.json") and x["pool"] == needed <= len(requests),
                "Case mismatch")
        require(all(norm(x[k]["uuid"]) == norm(uuid) for k in ("before", "after")), "Telemetry mismatch")
        summary = summarize(x, tier)
        if x["steady"]:
            out[b] = summary
    seen = [x["batch"] for x in r["cases"]]
    require(seen and list(out) == counts[:len(out)] and seen == counts[:len(seen)],
            "Unexplained gaps")
    stop = r.get("capacity_stop")
    if stop is None:
        require(seen == counts == list(out) and len(requests) == r["cases"][-1]["pool"],
                "Incomplete pool or unexplained stop")
    else:
        require(not offset and len(out) < len(counts) and stop["batch"] == counts[len(out)]
                and stop["pool_size"] == len(requests) <= stop["batch"]
                and 0 <= stop["free"] < stop["required"] and stop["reserve"] > 0
                and len(seen) == len(out) + int(len(requests) == stop["batch"]),
                "Invalid capacity stop")
    return dict(cells=out, dispatch=dispatch(r), weights=requests[0]["weights_sha256"],
                inputs=inputs, hidden=hidden,
                contract=requests[0]["contract"], file_sha256=digest(path / "run.json"),
                conversion_us=median(r["conversion"]["samples_us"]) if tier != "check" else None,
                capacity_stop=r.get("capacity_stop"))


def choose(models):
    common = sorted(set.intersection(*(set(r["cells"]) for r in models.values())))
    require(common, "No common measured B")
    accepted = []
    for b in common:
        if 2*b not in common or 4*b not in common:
            continue
        ok = True
        for m in models.values():
            for arm in ARMS:
                a, c, d = [m["cells"][v][arm] for v in (b, 2*b, 4*b)]
                ok &= all(abs(x["window_drift"]) <= .03 for x in (a, c, d))
                for low, high in ((a, c), (c, d)):
                    ok &= (high["median_95"][0] / low["median_95"][1] >= .97 and
                           high["median_95"][1] / low["median_95"][0] <= 1.03)
        if ok:
            accepted.append(b)
    b = min(accepted) if accepted else max(common)
    frozen = {}
    for name, rec in models.items():
        x = rec["cells"][b]
        frozen[name] = dict(steady=max(ARMS, key=lambda a: x[a]["rows_s"]),
                            finite=min(ARMS, key=lambda a: x[a]["unmarked_us"]))
    return dict(batch=b, common=common, native_plateau_candidate=bool(accepted), policies=frozen)


def verify_jobs(root, phase, stamp, pilot):
    """Match argument vectors even after relocating the entire output tree."""
    planned = list(jobs(phase, stamp["check"], stamp["uuid"], pilot, max_b=stamp["max_b"]))
    actual = stamp["jobs"]
    require(len(actual) == len(planned), "Incomplete job roster")
    for job, (name, args) in zip(actual, planned, strict=True):
        cmd = job["command"]
        require(job["returncode"] == 0 and job["job"] == name and
                cmd[1:-1] == ["-u", "-B", *args, "--output"] and
                Path(cmd[-1]).parts[-len(Path(name).parts):] == Path(name).parts,
                "Unexpected phase command or failed job")
        require(job["files"] == inventory(root / name), f"Changed or missing raw {name} files")


def independent(records):
    """Compare all private slots across splits, allowing sharing within a split."""
    seen = {"inputs": {}, "hidden": {}}
    weights = {}
    for label, models in records.items():
        split = label.split("/")[0]
        for m, cell_record in models.items():
            require(weights.setdefault(m, cell_record["weights"]) == cell_record["weights"],
                    "Changed model weights")
            for key, owners in seen.items():
                for value in cell_record[key]:
                    require(owners.setdefault(value, split) == split,
                            f"Reused {key} across offsets at {label}/{m}")


def encode(report):
    return (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()


def locked_pilot(root, here, path, uuid, check):
    """Recompute the entire pilot, including B1, before trusting any choice."""
    require(path is not None, "The original pilot report is required")
    pilot = campaign(root, here, "pilot")
    payload = path.read_bytes()
    require(pilot["check"] is check and (check or pilot["uuid"] == uuid) and
            pilot["eligible"] is (not check) and payload == encode(pilot),
            "Selection differs from validated raw pilot")
    return pilot, hashlib.sha256(payload).hexdigest()


def campaign(root, here, phase, selection=None):
    seal = validate(here)
    stamp = read(root / (phase + ".json"))
    check = stamp["check"]
    require(type(check) is bool and stamp["phase"] == phase and stamp["bundle_sha256"] == seal
            and stamp["max_b"] in COUNTS, "Unexpected phase configuration")
    confirm = phase == "confirm"
    pilot = None
    if confirm:
        pilot, expected = locked_pilot(root, here, selection, stamp["uuid"], check)
        require(stamp["selection_sha256"] == expected, "Selection changed since launch")
    else:
        require(selection is None and stamp["selection_sha256"] is None, "Unexpected pilot selection")
    verify_jobs(root, phase, stamp, pilot)
    pins = read(here / "package4/sources.json")
    pins.update({k: digest(here / k) for k in
                 ("benchmark.py", "operator_input.py", "convert.py", "dispatch.py")})
    report = dict(uuid=pilot["uuid"] if confirm else stamp["uuid"], eligible=False,
                  phase=phase, check=check, bundle_sha256=seal,
                  phase_sha256=digest(root / (phase + ".json")), chosen={}, records={}, held_out={})
    dry_confirmation = check and confirm
    offsets = (CHECK_OFFSETS if check else OFFSETS) if confirm else (0,)
    for offset in offsets:
        for n in (LENGTHS[:1] if dry_confirmation else LENGTHS):
            base = root / (f"confirm/{offset}/{n}" if confirm else "pilot") / str(n)
            if check and not report["uuid"]:
                report["uuid"] = read(base / "csa/run.json")["device"]["uuid"]
            if confirm:
                counts = [1, 2] if check else sorted({1, pilot["chosen"][str(n)]["batch"]})
            else:
                counts = [b for b in COUNTS if b <= stamp["max_b"]]
            models = {m: cell(base / m, m, n, "check" if check else phase, offset,
                              report["uuid"], pins, counts, "double" if dry_confirmation else "one")
                      for m in MODELS}
            report["records"][f"{offset}/{n}"] = models
            if not confirm:
                if not check:
                    report["chosen"][str(n)] = choose(models)
                continue
            for m, x in models.items():
                ref = pilot["records"][f"0/{n}"][m]
                require(all(x[k] == ref[k] for k in ("weights", "dispatch", "contract")),
                        "Changed layer or dispatch")
                if check:
                    continue
                choice = pilot["chosen"][str(n)]
                report["chosen"][str(n)] = choice
                b = choice["batch"]
                policy = choice["policies"][m]
                finite_one = min(ARMS, key=lambda a: ref["cells"][1][a]["unmarked_us"])
                report["held_out"][f"{offset}/{n}/{m}"] = dict(
                    batch=b, b1_arm=finite_one, b1=x["cells"][1][finite_one], policy=policy,
                    finite=x["cells"][b][policy["finite"]], steady=x["cells"][b][policy["steady"]])
    independent({**(pilot["records"] if pilot else {}), **report["records"]})
    report["eligible"] = not check and not confirm
    return report


def export_services(root, report):
    """Publish the E7 service inputs only from a validated target confirmation."""
    require(report["phase"] == "confirm" and not report["check"], "Target confirmation required")
    rows = []
    for offset in OFFSETS:
        for n in LENGTHS:
            for model in MODELS:
                cell = report["held_out"][f"{offset}/{n}/{model}"]
                require(cell["batch"] > 1, "E7 requires a common batch above one")
                record = report["records"][f"{offset}/{n}"][model]
                rows.append(dict(offset=offset, profile=model, length=n, B=cell["batch"],
                                 steady_policy=cell["policy"]["steady"],
                                 steady_rows_s=cell["steady"]["rows_s"],
                                 steady_rows_s_high=cell["steady"]["median_95"][1],
                                 conversion_us=record["conversion_us"],
                                 raw=f"confirm/{offset}/{n}/{n}/{model}"))
    path = root / "scored/by-input.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True, help="Campaign output folder")
    cli.add_argument("--phase", choices=("pilot", "confirm"), required=True)
    cli.add_argument("--selection", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--export-services", action="store_true",
                     help="Write the E7 service table under ROOT/scored after a target confirmation")
    args = cli.parse_args()
    report = campaign(args.root, Path(__file__).resolve().parent, args.phase, args.selection)
    with args.out.open("xb") as f:
        f.write(encode(report))
    if args.export_services:
        export_services(args.root, report)


if __name__ == "__main__":
    main()

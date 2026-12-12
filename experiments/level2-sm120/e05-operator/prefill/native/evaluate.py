"""Audit a sealed operator sweep. Freeze native candidates before confirmation."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import median

from benchmark import ARMS, PROTOCOL, order
from suite import LENGTHS, MODELS, OFFSETS, digest, validate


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


def dispatch(record):
    info = record["dispatch"]
    names = info.get("kernels", [])
    matched = sorted(k for k in names if "mla" in k.lower() or "sm120_dsa_indexer::score" in k)
    require(info["status"] == "recorded" and any("mla" in k.lower() for k in matched)
            and any("sm120_dsa_indexer::score" in k for k in matched), "Dispatch unavailable")
    return hashlib.sha256(json.dumps(matched).encode()).hexdigest()


def cell(path, model, length, tier, offset, uuid, source_pins):
    r = read(path / "run.json")
    require((r["schema"], r["workload"], r["context"], r["tier"], r["seed_offset"], r["rows"]) ==
            ("sm120.operator.v1", model, length, tier, offset, 1024), str(path))
    gpu = r["device"]
    require(norm(gpu["uuid"]) == norm(uuid) and gpu["sm"] == [12, 0], "Device changed")
    if tier != "check":
        require(gpu["sms"] == 170 and gpu["gpu"] == "NVIDIA GeForce RTX 5090", "Wrong target")
    require(r["source_hashes"] == source_pins, "Mismatched source bundle")
    requests = r["requests"]
    require(len({q["inputs_sha256"] for q in requests}) == len(requests)
            and len({q["weights_sha256"] for q in requests}) == 1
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
        require(x == read(path / f"b{b}.json") and x["pool"] <= len(requests), "Case mismatch")
        require(all(norm(x[k]["uuid"]) == norm(uuid) for k in ("before", "after")), "Telemetry mismatch")
        summary = summarize(x, tier)
        if x["steady"]:
            out[b] = summary
    seen = [x["batch"] for x in r["cases"]]
    require(seen and seen == r["counts"][:len(seen)] and
            (len(out) == len(r["counts"]) or "capacity_stop" in r), "Unexplained gaps")
    return dict(cells=out, dispatch=dispatch(r), weights=requests[0]["weights_sha256"],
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


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True, help="Campaign output folder")
    cli.add_argument("--phase", choices=("pilot", "confirm"), required=True)
    cli.add_argument("--selection", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    here = Path(__file__).resolve().parent
    seal = validate(here)
    stamp = read(args.root / (args.phase + ".json"))
    require(stamp["bundle_sha256"] == seal and stamp["phase"] == args.phase and
            len(stamp["jobs"]) == (1 if args.phase == "pilot" else len(OFFSETS)*len(LENGTHS)) and
            all(j["returncode"] == 0 for j in stamp["jobs"]),
            "Changed bundle or failed phase")
    pins = read(here / "package4/sources.json")
    pins.update({k: digest(here / k) for k in ("benchmark.py", "operator_input.py", "convert.py")})
    check = stamp["check"]
    confirm = args.phase == "confirm"
    require(not (confirm and check), "Dry confirmation exercises the scheduler only")
    pilot = read(args.selection) if args.selection else None
    if confirm:
        require(pilot and pilot["eligible"] and pilot["uuid"] == stamp["uuid"] and
                stamp["selection_sha256"] == digest(args.selection) and pilot["bundle_sha256"] == seal,
                "Selection was not locked")
    report = dict(uuid=stamp["uuid"], eligible=False, phase=args.phase, check=check,
                  bundle_sha256=seal, chosen={}, records={}, held_out={})
    for offset in (OFFSETS if confirm else (0,)):
        for n in LENGTHS:
            base = args.root / (f"confirm/{offset}/{n}" if confirm else "pilot") / str(n)
            if check and not report["uuid"]:
                report["uuid"] = read(base / "csa/run.json")["device"]["uuid"]
            models = {m: cell(base / m, m, n, "check" if check else args.phase,
                              offset, report["uuid"], pins) for m in MODELS}
            report["records"][f"{offset}/{n}"] = models
            if confirm:
                choice = pilot["chosen"][str(n)]
                report["chosen"][str(n)] = choice
                for m, x in models.items():
                    ref = pilot["records"][f"0/{n}"][m]
                    require(all(x[k] == ref[k] for k in ("weights", "dispatch", "contract")),
                            "Changed layer or dispatch")
                    b = choice["batch"]
                    require(set(x["cells"]) == {1, b}, "Missing B1 or matched confirmation B")
                    policy = choice["policies"][m]
                    one = pilot["records"][f"0/{n}"][m]["cells"]["1"]
                    finite_one = min(ARMS, key=lambda a: one[a]["unmarked_us"])
                    report["held_out"][f"{offset}/{n}/{m}"] = dict(
                        batch=b, b1_arm=finite_one, b1=x["cells"][1][finite_one], policy=policy,
                        finite=x["cells"][b][policy["finite"]],
                        steady=x["cells"][b][policy["steady"]])
            elif not check:
                report["chosen"][str(n)] = choose(models)
    report["eligible"] = not check and not confirm
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()

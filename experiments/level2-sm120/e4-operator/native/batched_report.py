"""Audit four prepared Native schedules and retain the prior two-arm controls.

Use the median unmarked time of each arm in the same 21 paired repetitions.
Compute each ratio before pooling offsets. Take its median across the three
offsets and its geometric mean across shapes. All times are microseconds.
The marked stage probes are diagnostics and never replace an elapsed time.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import geometric_mean, median


PROFILES = ("csa", "glm", "ernie", "kimi", "mistral", "ax", "dots_bf")
BATCHES = {131072: 4, 262144: 8, 524288: 8, 1048576: 8}
OFFSETS = (200000, 300000, 400000)
ARMS = ("serial", "pipeline", "barrier", "batched")
STAGES = ("index_us", "map_attention_us", "marked_us")
PAIRS = 21
# E4 prepared confirmations. Bind input, score, output, dispatch and timing evidence.
PRIOR_SHA = "cc9d0a54cd957620972025998fefcdd0e48add1e2b8a3905afe034d2e852884e"
NEW_FILES = ("batched.py", "batched_csa.py", "batched_dsa.py")
ENV = ("uuid", "driver", "torch", "cuda", "triton", "python", "flashinfer",
       "flashinfer_revision", "verified_sources")
MATCH = ("workload", "context", "rows", "seed", "contract", "weights_sha256", "inputs_sha256",
         "hidden_sha256", "ids_sha256", "maps_sha256", "output_sha256", "lse_sha256",
         "results_sha256", "checked_sha256")
RATIOS = (("serial", "pipeline"), ("serial", "barrier"), ("serial", "batched"),
          ("pipeline", "batched"), ("barrier", "batched"), ("optimized", "barrier"),
          ("optimized", "batched"), ("best", "batched"), ("prior_optimized", "optimized"),
          ("prior_optimized", "batched"))
TIMES = tuple(k + "_us" for k in (*ARMS, "optimized", "best", "prior_serial",
                                 "prior_pipeline", "prior_optimized")) + STAGES
# B * T(1) / T(B) compares per-request batch time to request zero in this run.
SCALING = ("batched", "index", "map_attention")
METRICS = (*TIMES, *(f"{x}_over_{y}" for x, y in RATIOS), *(f"{k}_efficiency" for k in SCALING))


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def interval(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def order(i, prior):
    if prior:
        return ARMS[:2] if i % 2 == 0 else ARMS[:2][::-1]
    start = i % 4
    arms = ARMS[start:] + ARMS[:start]
    return arms[::-1] if (i // 4) % 2 else arms


def observations(case, prior):
    arms = ARMS[:2] if prior else ARMS
    samples = case["samples"]
    expected = [(i, arm) for i in range(PAIRS) for arm in order(i, prior)]
    require(case["pairs"] == PAIRS and case["verified"] is True and case["inputs_verified"] is True
            and [(s["pair"], s["arm"]) for s in samples] == expected
            and all(type(s["pair"]) is int and interval(s["unmarked_us"]) for s in samples),
            "Missing, reordered, invalid or unverified paired observations")
    if not prior:
        require(tuple(case["arms"]) == ARMS and len(case["probes"]) == PAIRS,
                "Incomplete arm set or stage probes")
        for probe in case["probes"]:
            require(all(interval(probe[k]) for k in STAGES)
                    and abs(probe["index_us"] + probe["map_attention_us"] - probe["marked_us"]) <= .5,
                    "Non-additive or invalid marked stage probe")
    return {a: [x["unmarked_us"] for x in samples if x["arm"] == a] for a in arms}


def launch_check(case, old):
    """Check the true-batch graph against the pinned one-request kernel symbols."""
    profile = old["workload"]
    batch = case["batch"]
    baseline = old["dispatch"]["kernels"]
    # CUDA profiler events may arrive out of order, especially on two
    # streams. Each control runs the full request kernel multiset B times.
    controls = case["control_traces"]
    require(set(controls) == set(ARMS[:-1]), "Incomplete control traces")
    for arm, names in controls.items():
        require(isinstance(names, list) and Counter(names) == Counter(baseline * batch),
                f"Changed {arm} launch multiset for {profile}, B={batch}")
    index = [k for k in baseline if "sm120_dsa_indexer::" in k]
    # FlashInfer 4f3c43c launches the segment and resident kernels once.
    # The sample/scan/exact path repeats once per 4096-row scratch window.
    extra = [k for k in index if "::rows_kernel(" not in k and "::Mode)3," not in k]
    expected = index + extra * ((batch * 1024 - 1) // 4096)
    if profile == "csa":
        expected.extend(("count_ids", "map_batch"))
    elif profile in ("glm", "ernie") or (batch > 1 and profile in ("mistral", "ax")):
        expected.append("_map")
    if profile in ("kimi", "dots_bf"):
        expected.append("_bf16_attention")
    elif profile == "ernie":
        expected.append("_sink_attention")
    else:
        symbol, = (k for k in baseline if "sparse_mla_prefill" in k)
        expected.append(symbol)
    trace = case["launch_trace"]
    require(isinstance(trace, list) and Counter(trace) == Counter(expected),
            f"Unexpected segmented index, mapping or attention launches for {profile}, B={batch}")
    require(case["score_checks"] == [r["validation"]["selected_score_bits_sha256"]
                                     for r in old["requests"][:batch]],
            "Selected score bits differ from private reference requests")


def check_record(log, old, p, n, off, staged=None):
    b = BATCHES[n]
    require(log["schema"] == "sm120.native_batched.v1" and log["tier"] == "confirm"
            and log["boundary"] == "prepared_sparse" and not log.get("capacity_stop")
            and (log["workload"], log["context"], log["seed_offset"]) == (p, n, off)
            and log["rows"] == 1024 and log["counts"] == [1, b] and len(log["cases"]) == 2,
            "Wrong acquisition boundary, workload or finite counts")
    stamps = [case[t]["timestamp"] for case in log["cases"] for t in ("before", "after")]
    require(all(stamps) and stamps == sorted(stamps), "B=1 and target telemetry out of order")
    gpu = log["device"]
    require(gpu["gpu"] == "NVIDIA GeForce RTX 5090" and gpu["sm"] == [12, 0] and gpu["sms"] == 170
            and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu["uuid"])
            and all(gpu[k] == old["device"][k] for k in ("flashinfer_revision", "verified_sources")),
            "Unexpected hardware or pinned kernel revisions")
    sources = log["source_hashes"]
    expected = staged if staged is not None else {
        **old["source_hashes"], **{f: sources[f] for f in NEW_FILES}}
    require(sources == expected
            and all(re.fullmatch("[0-9a-f]{64}", sources[f]) for f in NEW_FILES)
            and digest((json.dumps(sources, indent=2) + "\n").encode()) == log["bundle"],
            "Inconsistent source bundle or changed request components")
    requests = log["requests"]
    require(len(requests) == b and all(len({r[k] for r in requests}) == b
                                       for k in ("seed", "inputs_sha256", "ids_sha256")),
            "Missing or duplicated private requests")
    for i, (req, ref) in enumerate(zip(requests, old["requests"], strict=True)):
        val, prior = req["validation"], ref["validation"]
        require(all(req[k] == ref[k] for k in MATCH)
                and req["seed"] == (713 if p == "csa" else 20261210) + off + 97*i
                and req["checked_sha256"] == req["results_sha256"]
                and all(val[k] == prior[k] for k in ("rows", "backend", "selected_score_bits_sha256")),
                f"Changed input, backend, score or result at private request {i}")


def check_case(case, old, log, b):
    dev = log["device"]
    require(case["batch"] == b and case["rows"] == 1024 * b
            and case["backend"] == ("BatchedCSA" if log["workload"] == "csa" else "BatchedDSA")
            and type(case["peak_bytes"]) is int and 0 < case["peak_bytes"] <= dev["total_memory_bytes"]
            and all(case[t]["uuid"] == dev["uuid"] and case[t]["driver_version"] == dev["driver"]
                    for t in ("before", "after")), "Invalid case, backend, memory or telemetry")
    launch_check(case, old)


def summarize(case, previous):
    values = observations(case, False)
    historical = observations(previous, True)
    times = {a: median(v) for a, v in values.items()}
    times.update({"prior_" + a: median(v) for a, v in historical.items()})
    info = {}
    for key, arms in (("optimized", ARMS[:2]), ("best", ARMS),
                      ("prior_optimized", ("prior_serial", "prior_pipeline"))):
        winner = min(arms, key=times.get)
        times[key] = times[winner]
        info[key + "_arm"] = winner.removeprefix("prior_")
    info.update({a + "_us": v for a, v in times.items()})
    info.update({a + "_relative_mad": median(abs(t - times[a]) for t in ts) / times[a]
                 for a, ts in values.items()})
    info.update({f"{x}_over_{y}": times[x] / times[y] for x, y in RATIOS})
    info.update({s: median(x[s] for x in case["probes"]) for s in STAGES})
    return info


def reduce_rows(rows):
    summary = []
    for p in PROFILES:
        for n, target in BATCHES.items():
            for b in (1, target):
                group = [rows[p, n, b, off] for off in OFFSETS]
                metrics = {k: median(x[k] for x in group) for k in METRICS}
                selections = {a + "_selections": sum(x["best_arm"] == a for x in group) for a in ARMS}
                summary.append(dict(profile=p, length=n, batch=b, **metrics, **selections,
                                    max_peak_bytes=max(x["peak_bytes"] for x in group)))
    pooled = []
    for mode in ("b1", "target"):
        for length in ("all", *BATCHES):
            group = [x for x in summary if (x["batch"] == 1) == (mode == "b1")
                     and length in ("all", x["length"])]
            pooled.append(dict(mode=mode, length=length, shapes=len(group),
                               **{k: geometric_mean(x[k] for x in group) for k in METRICS},
                               batched_faster_than_optimized=sum(x["optimized_over_batched"] > 1
                                                                for x in group)))
    return summary, pooled


def inputs(root):
    base = root / "confirmed" if (root / "confirmed").is_dir() else root
    keys = {(p, n, o): base / str(o) / str(n) / p / "run.json"
            for p in PROFILES for n in BATCHES for o in OFFSETS}
    require(set(base.rglob("run.json")) == set(keys.values()), f"Expected exactly 84 runs in {base}")
    return keys


def report(root, prior, output, bundle=None):
    staged = None
    if bundle is not None:
        import suite
        suite.validate(bundle)
        staged = read(bundle / "manifest.json")
    current, previous = inputs(root), inputs(prior)
    files = {f"confirmed/{o}/{n}/{p}/run.json": digest(path.read_bytes())
             for (p, n, o), path in previous.items()}
    signed = "".join(f"{files[k]}  {k}\n" for k in sorted(files))
    require(digest(signed.encode()) == PRIOR_SHA,
            "Prior prepared evidence differs from the archived E4 campaign")
    rows, requests, samples, probes, launches = {}, [], [], [], []
    campaign = None
    for (p, n, off), path in current.items():
        log, old = read(path), read(previous[p, n, off])
        try:
            check_record(log, old, p, n, off, staged)
            device = log["device"]
            identity = (log["bundle"], *(device[k] for k in ENV))
            if campaign is None:
                campaign = identity
            require(identity == campaign, "Mixed acquisition sources, boards or environments")
            for i, r in enumerate(log["requests"]):
                requests.append(dict(profile=p, length=n, offset=off, request=i, seed=r["seed"],
                                     inputs_sha256=r["inputs_sha256"], ids_sha256=r["ids_sha256"],
                                     scores_sha256=r["validation"]["selected_score_bits_sha256"],
                                     results_sha256=r["results_sha256"]))
            for b, case, prev in zip(log["counts"], log["cases"], old["cases"], strict=True):
                key = dict(profile=p, length=n, batch=b, offset=off)
                require(case == read(path.with_name(f"b{b}.json")) and prev["batch"] == b,
                        "Run disagrees with raw batch or historical sample")
                check_case(case, old, log, b)
                record = summarize(case, prev)
                first = record if b == 1 else rows[p, n, 1, off]
                for k in SCALING:
                    record[k + "_efficiency"] = b * first[k + "_us"] / record[k + "_us"]
                rows[p, n, b, off] = dict(
                    **key, **record, peak_bytes=case["peak_bytes"], backend=case["backend"],
                    native_board=device["uuid"], prior_board=old["device"]["uuid"],
                    same_environment=all(device[k] == old["device"][k] for k in ENV),
                    started=case["before"]["timestamp"], finished=case["after"]["timestamp"],
                    raw=f"{off}/{n}/{p}/run.json", native_sha256=digest(path.read_bytes()),
                    prior_sha256=digest(previous[p, n, off].read_bytes()), bundle=log["bundle"])
                for source, capture in (("current", case), ("prior", prev)):
                    for i, s in enumerate(capture["samples"]):
                        samples.append(dict(**key, campaign=source, position=i, pair=s["pair"],
                                            arm=s["arm"], unmarked_us=s["unmarked_us"]))
                for i, probe in enumerate(case["probes"]):
                    probes.append(dict(**key, probe=i, **{k: probe[k] for k in STAGES}))
                for arm, symbols in dict(**case["control_traces"], batched=case["launch_trace"]).items():
                    for symbol, count in sorted(Counter(symbols).items()):
                        launches.append(dict(**key, arm=arm, count=count, kernel=symbol))
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    summary, pooled = reduce_rows(rows)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("by-offset", list(rows.values())), ("summary", summary), ("geomean", pooled),
                       ("requests", requests), ("samples", samples), ("probes", probes),
                       ("launches", launches)):
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(f"Verified {len(current)} runs, {len(requests)} private requests, {len(rows)} batch cases")
    for group in pooled:
        if group["length"] == "all":
            print(group["mode"], group["shapes"], "shapes, optimized / batched",
                  group["optimized_over_batched"], "barrier / batched", group["barrier_over_batched"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_output_root", type=Path)
    parser.add_argument("prior_confirmed", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--bundle", required=True, type=Path, help="Staged programs used for collection")
    args = parser.parse_args()
    report(args.new_output_root, args.prior_confirmed, args.output_dir, args.bundle)

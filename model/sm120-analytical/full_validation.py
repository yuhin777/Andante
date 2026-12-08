"""Seal all development EXACT forecasts before opening graph or activity timings."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import difflib
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
import struct

import custody as c
from custody import digest, positive, require
from development import check_native, distribution, error
from extract_grids import project
import hardware
from kernels import group
import numerical_check
from predict import parse, predict
from probes.full_exact import HEADER, NAME, SOURCES
import software

ROOT = Path(__file__).resolve().parent
SIDECARS = {"work": ".work.json", "graph": ".graph.json", "b1_graph": ".b1.graph.json"}
WORK = set("batch rows length seed design locality candidates fallback addresses".split())


def intervention(root):
    src = root/"full-exact-csrc"
    patched = (src/NAME).read_bytes()
    old = b"if (threadIdx.x == 0) p.tau[r] = order_value(o);"
    new = b"if (threadIdx.x == 0) p.tau[r] = r == p.num_rows - 1 ? INFINITY : order_value(o);"
    require(patched.count(new) == 1, "Missing forced threshold assignment")
    original = patched.replace(new, old)
    for name, expected in SOURCES.items():
        raw = original if name == NAME else (src/name).read_bytes()
        require(digest(raw) == expected, f"Source mismatch for {name}")
    diff = b"".join(difflib.diff_bytes(difflib.unified_diff, original.splitlines(True), patched.splitlines(True),
                                       fromfile=("a/"+NAME).encode(), tofile=("b/"+NAME).encode()))
    require((src/"threshold.patch").read_bytes() == diff, "Stale threshold patch")
    return dict(kind="last_row_tau_positive_infinity", stock_binary=False, source_sha256=SOURCES,
                patched_header_sha256=digest(patched), patch_sha256=digest(diff),
                jit_module="andante_full_exact_"+digest(patched)[:16])


def cases():
    records = {}
    for cfg in c.manifest("development"):
        if cfg["family"] == "exact":
            tag = "B1-b{batch}-q{rows}-h{context_k}k-{locality}-{path}".format(**cfg)
            records[tag] = cfg
    require(len(records) == 32, "Incomplete development protocol")
    return records


def inventory(root, configs):
    expected = {tag + suffix for tag in configs for suffix in (*SIDECARS.values(), ".json", ".activity.json")}
    actual = {p.name for p in root.glob("*.json")}
    require(expected == actual, f"Missing {sorted(expected-actual)}, unexpected {sorted(actual-expected)}")
    require(all((root/name).is_file() and not (root/name).is_symlink() for name in expected),
            "Expected regular files for all graph records")


def validate_graph(cfg, stock, actual):
    roster = c.launch_roster(cfg, stock)
    require(type(actual) is list and len(actual) == len(stock)-1, "Wrong B1 graph length")
    fused = actual[-2]
    n = cfg["batch"] * cfg["rows"]
    require(set(fused) == set(stock[-2]) and fused["kernel"] == "fused" and fused["symbol"] == "fused"
            and (fused["gx"], fused["gy"], fused["gz"]) == (n, 1, 1)
            and all(type(fused[k]) is int and fused[k] > 0 for k in ("gx", "gy", "gz", "threads", "regs"))
            and all(type(fused[k]) is int and fused[k] >= 0 for k in ("smem", "local")),
            "Unexpected fused mapping launch")
    # Validate the intervened nodes with the independent stock parser. Only
    # its count/map pair is supplied by the template. Never project this copy.
    require(c.launch_roster(cfg, actual[:-2] + stock[-3:-1] + actual[-1:]) == roster, "B1 roster mismatch")
    for a, b in zip(stock[:-3]+stock[-1:], actual[:-2]+actual[-1:], strict=True):
        require(all(a.get(k) == b.get(k) for k in ("kernel", "symbol", "gx", "gy", "gz", "threads", "size")),
                "Intervention changed launch topology")
    return roster


def workload(cfg, d, actual, stock=False):
    require(type(d) is dict and set(d) == WORK and type(d["addresses"]) is list
            and all(type(r) is list for r in d["addresses"]),
            "Unexpected work fields or address format")
    w = parse(dict(d, gemm=project(actual)))
    require((w.batch, w.rows, w.length, w.seed, w.locality, w.design) ==
            (cfg["batch"], cfg["rows"], cfg["context_k"]*1024, cfg["seed"], cfg["locality"], "B1"),
            "Wrong work configuration")
    require(w.fallback == {w.total-1: int(cfg["path"][-1])} and w.candidates is not None
            and set(w.candidates) == set(range(w.total)), "Expected one final-row fallback and all counters")
    count = w.candidates[w.total-1]
    expected = (0 < count < 512 if cfg["path"]=="exact4" else count == w.length//4)
    require(expected if stock else count == 0, "Initial SCAN count disagrees with the intervention")
    software._footprint(w, range(w.total))
    return w


def slot_hashes(w):
    return [digest(b"".join(struct.pack("<512i", *row) for row in w.addresses[i:i+w.rows]))
            for i in range(0, w.total, w.rows)]


def forecast(task):
    root, tag, cfg, h, stock = task
    raw = {key: (root/(tag+ext)).read_bytes() for key, ext in SIDECARS.items()}
    actual = c.parse(raw["b1_graph"])
    roster = validate_graph(cfg, c.parse(raw["graph"]), actual)
    w = workload(cfg, c.parse(raw["work"]), actual, stock)
    result = predict(w, h)
    nodes = software.build(w, h)
    groups = group(nodes, result["timeline"], h)
    require(list(roster) == [f"kernel/{g['family']}/{g['name']}" for g in groups],
            "Model launch sequence differs from the captured graph")
    by_name = {n.name: n for n in nodes}
    differences = {}
    launches = [node for node in actual if node["kernel"] != "memset"]
    for g, node in zip(groups, launches, strict=True):
        require(g["symbol"] == node["kernel"], "Kernel symbol mismatch")
        positive(g["predicted_us"])
        n = by_name[g["name"]]
        observed = dict(ctas=node["gx"]*node["gy"]*node["gz"], threads=node["threads"],
                        regs=node["regs"], smem=node["smem"])
        if g["family"] in ("indexer", "topk", "mapping", "attention"):
            require(observed["ctas"] == n.ctas, f"Wrong grid for {n.name}")
        diff = {k: dict(model=getattr(n, k), captured=v) for k, v in observed.items() if getattr(n, k) != v}
        if diff:
            differences[n.name] = diff
    return dict(id=cfg["id"], sidecars={k+"_sha256": digest(v) for k, v in raw.items()},
                initial_candidates=w.candidates[w.total-1], slots=slot_hashes(w), prediction=result,
                kernels=groups, resource_differences=differences)


def save(path, data):
    raw = json.dumps(data, allow_nan=False, indent=2).encode()
    with path.open("xb") as f:
        f.write(raw)
    return digest(raw)


def seal(root, out, configs, db_path, workers, stock=False):
    source = dict(stock_binary=True, source_sha256=SOURCES) if stock else intervention(root)
    driver = "stock_exact.py" if stock else "full_exact.py"
    database = db_path.read_bytes()
    h = hardware.values(c.parse(database))
    require(h["sms"] == 170 and workers > 0, "Expected 170 SMs and a positive worker count")
    tasks = [(root, tag, cfg, h, stock) for tag, cfg in configs.items()]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = dict(zip(configs, pool.map(forecast, tasks), strict=True))
    else:
        results = dict(zip(configs, map(forecast, tasks), strict=True))
    path = out/"predictions.json"
    seal_hash = save(path, dict(protocol_sha256=c.PROTOCOL_SHA, hardware_sha256=digest(database), intervention=source,
                                driver_sha256=digest((ROOT/"probes"/driver).read_bytes()), records=results))
    (out/"predictions.sha256").write_text(seal_hash+"  predictions.json\n")
    raw = path.read_bytes()
    require(digest(raw) == seal_hash, "Prediction seal changed")
    return c.parse(raw), seal_hash


def stock_proof(cfg, p, data):
    """Cross-check the constructed input, recovered SCAN count and stock threshold."""
    from probes.stock_exact import SWAPS, sample_plan
    tied = cfg["path"] == "exact7"
    row = cfg["batch"]*cfg["rows"]-1
    n = cfg["context_k"]*256
    positions, rank = sample_plan(n)
    iv, proof = data["intervention"], data["candidate_evidence"]
    count = data["initial_candidates"]
    require(iv["stock_binary"] is True and iv["source_sha256"] == SOURCES
            and data["base_queue"]==[] and data["queued_rows"]==1 and data["queued_row"]==row
            and proof["method"] == "independent_ordered_scores" and proof["visible"] == n
            and proof["sample_rank"] == rank and proof["sample_slots"] == len(positions)
            and proof["initial_candidates"] == count == p["initial_candidates"]
            and isfinite(data["threshold"]) and data["threshold"]==proof["threshold"]
            and len(bytes.fromhex(proof["scores_sha256"])) == 32
            and len(bytes.fromhex(data["appended_index_sha256"])) == 32,
            "Unverified stock count or threshold")
    if tied:
        require(iv["kind"] == "zero_last_weight_projection" and count==n and data["threshold"]==0,
                "Unexpected overflow construction")
    else:
        src, dst = iv["source_ids"], iv["destination_ids"]
        historical = n-cfg["rows"]//4
        require(iv["kind"] == "sampled_history_permutation" and rank <= count < 512
                and iv["swaps"] == len(src) == len(dst) == SWAPS and len(set(src+dst)) == 2*SWAPS
                and not set(src).intersection(positions) and set(dst) <= set(positions)
                and all(type(i) is int and 0<=i<historical for i in src+dst)
                and all(len(bytes.fromhex(iv[k]))==32 for k in ("history_before_sha256","history_after_sha256"))
                and iv["history_before_sha256"]!=iv["history_after_sha256"],
                "Invalid underflow input permutation")


def verify(cfg, p, data, activity, sealed):
    tied = cfg["path"] == "exact7"
    row = cfg["batch"]*cfg["rows"] - 1
    require(p["id"] == cfg["id"] and data["status"] == "ok" and data["path"] == cfg["path"]
            and data["score_passes"] == int(cfg["path"][-1]) and data["zero_weights"] is tied
            and data["exact_state"][5] == int(tied)
            and 512 <= data["collected"] <= 8192, "Unexpected forced or natural queue state")
    if sealed["intervention"].get("stock_binary"):
        stock_proof(cfg,p,data)
    else:
        require(data["intervention"] == sealed["intervention"]
                and data["patch_sha256"] == sealed["intervention"]["patch_sha256"]
                and data["forced_rows"]==1 and data["forced_row"]==row and isfinite(data["original_threshold"])
                and data["unforced_queue"]==([row] if tied else []) and data["forced_threshold"]=="+infinity",
                "Invalid threshold patch evidence")
    require(data["intervention"] == activity["intervention"] and data["header_sha256"] == HEADER
            and data["driver_sha256"] == sealed["driver_sha256"] and activity["replay_checked"] is True,
            "Wrong intervention or driver")
    require(all(data[k] == activity[k] == v for k, v in p["sidecars"].items()), "Stale observation sidecar")
    require(set(data["checks"]) == set(c.P["functional"]) and all(x is True for x in data["checks"].values()),
            "Incomplete functional checks")
    numerical_check.validate(dict(data, rows=data["rows_per_request"], tied=data["zero_weights"]), cfg)
    checks = check_native(data)
    require(p["slots"] == [x["slots_sha256"] for x in data["correctness"]], "Wrong physical slot bytes")
    for arm in ("marked", "uninstrumented"):
        for key in (("complete", "index_to_output", *c.P["stages"]) if arm == "marked" else ("complete",)):
            for sample in data[arm][key]["samples_us"]:
                positive(sample)
    return checks


def check_pair(fixtures, tag, data, stock):
    pair = tag.rsplit("-", 1)[0]
    fixture = [data[k] for k in ("fixture_sha256", "environment", "pdl")]
    fixture.append(data["appended_index_sha256"] if stock else data["intervention"])
    require(fixtures.setdefault(pair, fixture) == fixture, f"Mismatched fixture pair for {tag}")


def replay_order(labels):
    require(labels and all(len(k["starts_us"]) == len(k["streams"]) == 9 for k in labels),
            "Missing CUPTI start or stream evidence")
    for r in range(9):
        starts = [k["starts_us"][r] for k in labels]
        require(starts[0] == 0 and all(isfinite(t) for t in starts) and starts == sorted(starts)
                and len({k["streams"][r] for k in labels}) == 1, "Invalid CUPTI replay order")


def kernel_points(tag, groups, labels):
    rows = []
    for g, label in zip(groups, labels, strict=True):
        name = label["symbol"].replace("(anonymous namespace)::", "")
        short = name.split("(")[0].split("<")[0].split()[-1].split("::")[-1]
        samples = label["samples_us"]
        require(short == g["symbol"] and len(samples) == 9, f"Wrong CUPTI series for {g['name']}")
        if short == "score_kernel":
            c.score_identity(name, g["name"])
        y = median(positive(x) for x in samples)
        point = error(tag, dict(median_us=y, mad_us=median(abs(x-y) for x in samples)), g["predicted_us"])
        rows.append(dict(g, **point))
    return rows


def matched(points):
    pairs = []
    by_tag = {p["case"]: p for p in points}
    for tag, a in by_tag.items():
        if tag.endswith("-exact4"):
            b = by_tag[tag[:-1]+"7"]
            y = b["measured_us"]/a["measured_us"]
            pred = b["predicted_us"]/a["predicted_us"]
            noisy = abs(b["measured_us"]-a["measured_us"]) <= 3*(a["mad_us"]+b["mad_us"])
            pairs.append(dict(left=tag, right=b["case"], measured_ratio=y, predicted_ratio=pred,
                              ape=abs(pred/y-1), correct=None if noisy else (y-1)*(pred-1) > 0))
    kept = [p for p in pairs if p["correct"] is not None]
    return dict(pairs=pairs, significant=len(kept), accuracy=mean(p["correct"] for p in kept) if kept else None,
                ratio_mape=mean(p["ape"] for p in kept) if kept else None)


def score(root, configs, sealed, seal_hash):
    errors, families, identities = defaultdict(list), defaultdict(list), defaultdict(list)
    evidence, fixtures = {}, {}
    stock = sealed["intervention"].get("stock_binary", False)
    for tag, cfg in configs.items():
        p = sealed["records"][tag]
        raw = (root/(tag+".json")).read_bytes()
        data = c.parse(raw)
        activity = (root/(tag+".activity.json")).read_bytes()
        require(digest(activity) == data["activity_sha256"], f"Stale activity for {tag}")
        labels = c.parse(activity)
        verify(cfg, p, data, labels, sealed)
        check_pair(fixtures, tag, data, stock)
        replay_order(labels["kernels"])
        evidence[tag] = dict(record_sha256=digest(raw), activity_sha256=digest(activity),
                             base_queue=data["base_queue"] if stock else data["unforced_queue"],
                             initial_candidates=p["initial_candidates"], lse_max_abs=data["lse"]["max_abs"])
        result = p["prediction"]
        errors["complete"].append(error(tag, data["uninstrumented"]["complete"], positive(result["complete_us"])))
        errors["index_to_output"].append(error(tag, data["marked"]["index_to_output"],
                                               positive(result["index_to_output_us"])))
        for stage in c.P["stages"]:
            errors[stage].append(error(tag, data["marked"][stage], positive(result["stages_us"][stage])))
        for point in kernel_points(tag, p["kernels"], labels["kernels"]):
            errors["kernel"].append(point)
            families[point["family"]].append(point)
            identities[point["name"]].append(point)
    require(set(families) == set(c.P["kernels"]) and len(identities["exact_0"]) == len(configs),
            "Incomplete kernel coverage")
    summary = {k: distribution(rows) for k, rows in errors.items()}
    paths = {path: {k: distribution([x for x in rows if x["case"].endswith(path)]) for k, rows in errors.items()}
             for path in ("exact4", "exact7")}
    limits = {key: c.LIMIT[key+"_mape"] for key in ("complete", "kernel")}
    limits.update({key: c.LIMIT["each_major_stage_mape"] for key in c.P["stages"]})
    failed = [key+"_mape" for key, limit in limits.items() if summary[key]["mape"] > limit]
    if summary["complete"]["p90"] > c.LIMIT["complete_p90"]:
        failed.append("complete_p90")
    return dict(status="development intervention only", stock_binary=stock, accepted=False, predictions_sha256=seal_hash,
                protocol_sha256=c.PROTOCOL_SHA, hardware_sha256=sealed["hardware_sha256"],
                evidence=evidence, summary=summary, paths=paths, errors=errors, failed_diagnostics=failed,
                families={k: distribution(v) for k, v in families.items()},
                identities={k: distribution(v) for k, v in identities.items()},
                paired={k: matched(v) for k, v in dict(complete=errors["complete"], index=errors["index"],
                                                       exact_grid=identities["exact_0"]).items()},
                unsupported=([] if stock else ["stock-binary acceptance"])+
                            ["natural fallback frequency", "PR34 at these shapes"],
                unobserved=["first QK", "last output store acknowledgement", "individual fused phases"],
                caveats=["Separate head projection input in exact7", "Non-GEMM resources modeled statically"]+
                        (["Constructed history permutation in exact4"] if stock else
                         ["Modified threshold store in both paths", "Forced row SCAN count inferred from threshold"]))


def study(root, db, out, workers=1, stock=False):
    configs = cases()
    inventory(root, configs)
    out.mkdir(parents=True, exist_ok=False)
    sealed, seal_hash = seal(root, out, configs, db, workers, stock)
    report = score(root, configs, sealed, seal_hash)
    save(out/"full_validation.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "hardware", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stock", action="store_true", help="Stock binary with deliberate input interventions")
    args = parser.parse_args()
    report = study(args.root, args.hardware, args.out, args.workers, args.stock)
    print({key: (v["n"], v["mape"], v["p90"], v["worst"]["case"]) for key, v in report["summary"].items()})
    print("Failed diagnostics", report["failed_diagnostics"])

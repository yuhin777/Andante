"""Independent evaluator. This module never calls the model or a GPU driver."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from math import ceil, isfinite
import os
import re
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
PROTOCOL_SHA = "d300f3d117526dd14b80fd1e2b3a9d7cca09110b097d3285c897d67f17c82f7f"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, f"Duplicate JSON key {k}")
        result[k] = v
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda x: require(False, f"Invalid number {x}"))


def digest(raw):
    return sha256(raw).hexdigest()


def checksum(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def protocol():
    raw = (ROOT / "protocol.json").read_bytes()
    require(digest(raw) == PROTOCOL_SHA, "Protocol differs from the preregistration")
    return parse(raw)


P = protocol()
LIMIT = P["acceptance"]
PARAMETERS = set("""registers smem smem_block warps max_blocks thread_limit warp_size sms mhz
l2_bytes dram_bw dram_scatter_bw l2_scatter_bw shared_banks bank_word shared_bw shared_scalar_bw ffma_rate imad_rate shuffle_rate
sfu_rate issue_rate reduce_rate fp4_rate fp4_latency fp8_rate fp8_latency bf16_rate bf16_latency
ffma_latency imad_latency l1_latency l2_latency dram_latency barrier mbarrier bulk448 prefix_latency
launch warp_group warp_gate partial_mask l2_bw fabric_bw mlp async_groups dma_credits selector_cycles submit_cycles wave_cycles
publish_cycles cta_rate warp_rate grid_sync fence counter_latency""".split())
DEV_CONTROL = dict(tile=[16, 64, 128], depth=[1, 2, 4], warps=[4, 8],
                   locality=["random", "contiguous"], competitor=["none", "compute", "memory"],
                   intensity=[1, 8], working_set_mib=[16, 256])


def manifest(split):
    """Public, untimed records. No measurement files are consulted."""
    require(split in ("development", "blind"), "Unknown split")
    result = []

    def add(family, **fields):
        row = dict(family=family, **fields)
        result.append(dict(id=family + "-" + checksum(row)[:20], **row))

    def shapes(group):
        return product(group["batch"], group["rows"], group["context_k"])

    if split == "development":
        dev = P[split]
        for batch, rows, k in shapes(dev["legacy"]):
            add("legacy", design="B0", batch=batch, rows=rows, context_k=k, seed=dev["legacy"]["seed"],
                path="resident" if k <= 192 else "sampled")
        for probe in dev["micro"]:
            if probe.startswith("shared_"):
                add("shared", probe=probe)
        grid, controls = dev["fresh"], DEV_CONTROL
    else:
        grid, controls = P[split]["operator_cartesian"], P[split]["control_cartesian"]
    for i, (batch, rows, k) in enumerate(shapes(grid)):
        for locality in grid.get("locality", ("random", "linear")):
            base = dict(batch=batch, rows=rows, context_k=k, locality=locality,
                        seed=grid["seed"] if split == "development" else grid["seed_base"] + i)
            for design in ("B0", "B1"):
                add("operator", design=design, **base, path="resident" if k <= 192 else "sampled")
            if split == "development" and k > 192:
                for path in grid["paths"]:
                    if path.startswith("exact"):
                        add("exact", design="B1", **base, path=path)
    if split == "blind":
        group = P[split]["exact_forced"]
        for seed, path in product(group["seeds"], group["paths"]):
            add("exact", design="B1", batch=group["batch"], rows=group["rows"], context_k=group["context_k"],
                seed=seed, path=path, locality="random")
    for values in product(*controls.values()):
        add("control", **dict(zip(controls, values)))
    require(len({r["id"] for r in result}) == len(result), "Duplicate configuration")
    return result


def coverage(split, completed_ids):
    expected = {r["id"] for r in manifest(split)}
    ids = list(completed_ids)
    require(len(ids) == len(set(ids)), "Duplicate configuration in results")
    require(not set(ids) - expected, "Unexpected configuration in results")
    missing = sorted(expected - set(ids))
    return dict(expected=len(expected), completed=len(ids), missing=missing, complete=not missing)


def source_hash():
    files = {}
    for path in sorted(ROOT.rglob("*")):
        if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
            continue
        require(not path.is_symlink(), f"Unsealed source symlink {path}")
        if path.is_file():
            files[path.relative_to(ROOT).as_posix()] = digest(path.read_bytes())
    return checksum(files)


def positive(value):
    require(type(value) in (int, float) and isfinite(value) and value > 0, "Nonpositive or invalid time")
    return value


def index(split, dataset):
    require(dataset["split"] == split and dataset["manifest_sha256"] == checksum(manifest(split)),
            "Wrong split or configuration hash")
    records = dataset["records"]
    require(coverage(split, (row["id"] for row in records))["complete"], "Incomplete coverage")
    return {row["id"]: row for row in records}


# A separate copy of the pinned fixture's dispatch contract. The predictor
# cannot choose which kernel errors enter the denominator.
PREPARATION = (
    ("q_a", "Kernel2"), ("norm", "vectorized_layer_norm_kernel"), ("q_b", "Kernel2"),
    ("q_rope", "_normalize_rotate"), ("kv", "Kernel2"), ("kv_rope", "_normalize_rotate"),
    ("index_q", "Kernel2"), ("index_rope", "_normalize_rotate"), ("q_hadamard", "Kernel2"),
    ("head_projection", "Kernel2"), ("scale", "vectorized_elementwise_kernel"),
    ("cast", "unrolled_elementwise_kernel"), ("kv_compress", "Kernel2"), ("kv_pool", "_pool"),
    ("kv_compressed_rope", "_normalize_rotate"), ("key_compress", "Kernel2"), ("key_pool", "_pool"),
    ("key_compressed_rope", "_normalize_rotate"), ("key_hadamard", "Kernel2"),
    ("pack_q", "pack_index"), ("pack_k", "pack_index"),
    ("append_local", "append_cache"), ("append_compressed", "append_cache"),
)


def score_identity(symbol, name):
    """Match the dispatch specialization in driver or CUPTI spelling."""
    mode = {"sample":0, "scan":1, "exact":2, "resident":3}.get(name.split("_")[0])
    slots = 2 if name in ("resident_2", "resident_3") else 4
    image = re.search(r"score_kernel<(?:\(int\))?64,\s*\([^)]*Mode\)(\d+),"
                      r"\s*(?:true|\(bool\)1),\s*(?:\(int\))?(\d+)>", symbol)
    require(image and (int(image[1]), int(image[2])) == (mode, slots),
            f"Unexpected score specialization for {name}")


def launch_roster(cfg, graph):
    """Check an untimed stock graph. Return timed identities and fused components."""
    require(type(graph) is list and graph, "Missing stock graph")
    n = cfg["batch"] * cfg["rows"]
    pos, roster = 0, {}

    def peek():
        return graph[pos]["kernel"] if pos < len(graph) else None

    def take(symbol, ctas=None):
        nonlocal pos
        require(peek() == symbol, f"Expected {symbol} at node {pos} in {cfg['id']}")
        node = graph[pos]
        pos += 1
        if symbol == "memset":
            require(set(node) == {"kernel", "size"} and type(node["size"]) is int,
                    "Invalid semaphore fill")
        else:
            require(set(node) == {"kernel", "symbol", "gx", "gy", "gz", "threads", "regs", "smem", "local"}
                    and type(node["symbol"]) is str and symbol in node["symbol"]
                    and all(type(node[k]) is int and node[k] > 0 for k in ("gx", "gy", "gz", "threads", "regs"))
                    and all(type(node[k]) is int and node[k] >= 0 for k in ("smem", "local")),
                    f"Invalid launch metadata for {symbol}")
            if ctas is not None:
                require(node["gx"]*node["gy"]*node["gz"] == ctas, f"Wrong grid for {symbol}")
        return node

    def add(family, name, *components):
        metric = f"kernel/{family}/{name}"
        require(metric not in roster, "Duplicate launch identity")
        roster[metric] = list(components)

    for name, symbol in PREPARATION:
        fill = take("memset") if symbol == "Kernel2" and peek() == "memset" else None
        node = take(symbol, n if name == "norm" else None)
        add("preparation", name)
        if symbol == "Kernel2":
            image = node["symbol"]
            require("cutlass_80_" in image and "bf16" in image and not node["local"],
                    "Unrecognized preparation GEMM")
            if fill:
                require(node["gz"] > 1 and fill["size"] == 4*node["gx"]*node["gy"],
                        "Invalid serial split-K semaphore fill")
            elif node["gz"] > 1:
                reducer = take("splitKreduce_kernel")
                require("cublasLt::splitKreduce_kernel" in reducer["symbol"] and not reducer["local"],
                        "Unrecognized split-K reducer")
                add("preparation", name + "_reduce")

    take("rows_kernel", ceil(n/256))
    add("indexer", "rows")

    def score(name, component=None):
        node = take("score_kernel")
        score_identity(node["symbol"], name)
        add("indexer", name, *([component] if component else []))

    # The bound launches empty resident classes too. Only classes reached
    # by an actual pair in this uniform chunk perform resident selection.
    last = cfg["context_k"] * 1024
    first_class = ceil(((last - cfg["rows"] + 2)//4)/16384)
    for i in range(1, min(3, ceil(last/65536)) + 1):
        score(f"resident_{i}", "resident_topk" if i >= first_class else None)
    if last > 192*1024:
        for chunk, first in enumerate(range(0, n, 4096)):
            size = min(4096, n-first)
            for grid, phase in (("sample", "tau"), ("scan", "finalize")):
                standalone = size > 170
                score(f"{grid}_{chunk}", None if standalone else f"{phase}_{chunk}")
                if standalone:
                    take(phase + "_kernel", size + (phase == "tau"))
                    add("topk", f"{phase}_{chunk}")
            # The empty queue still launches a grid. Only forced cases
            # guarantee that the fused finalization actually runs.
            score(f"exact_{chunk}", "exact_finalize" if cfg["family"] == "exact" else None)

    take("count_ids", n)
    take("map_batch", n)
    if cfg["design"] == "B0":
        add("mapping", "count_ids")
        add("mapping", "map_batch")
    else:
        add("mapping", "fused_map", "count_ids", "map_batch")
    take("sparse_mla_prefill_mg_dual_kernel", 2*n)
    add("attention", "attention")
    require(pos == len(graph), "Unexpected trailing graph nodes")
    return roster


def metrics(config, pred, roster):
    family = config["family"]
    if family in ("shared", "control"):
        keys = {"elapsed"}
        if "bandwidth" in pred:
            require(config.get("competitor") == "none", "Unpaired bandwidth intervention")
            intervention = pred["bandwidth"]
            if intervention == {"method": "paired_memory"}:
                return keys
            require(set(intervention) == {"method", "Bps"} and
                    intervention["method"] in ("link_cap", "independent_traffic"),
                    "Invalid bandwidth intervention")
            positive(intervention["Bps"])
            keys.add("capped")
        return keys
    keys = {"complete", "index_to_output"} | {"stage/" + s for s in P["stages"]}
    return keys | set(roster)


def predictions(split, data, graphs):
    require(not set(data) - {"split", "manifest_sha256", "records", "source_sha256",
                             "parameters_sha256", "protocol_sha256", "launches_sha256"},
            "Unexpected prediction payload")
    table = index(split, data)
    configs = manifest(split)
    require(set(graphs) == {c["id"] for c in configs if "path" in c}, "Incomplete or foreign launch roster")
    require(data.get("launches_sha256") == checksum(graphs), "Stale predicted launch roster")
    rosters, stock = {}, {}
    for cfg in configs:
        if "path" in cfg:
            graph = graphs[cfg["id"]]
            if cfg["family"] == "operator":
                pair = tuple(cfg[k] for k in ("batch", "rows", "context_k", "locality", "seed"))
                require(stock.setdefault(pair, graph) == graph, "Inconsistent stock graph across B0/B1")
            rosters[cfg["id"]] = launch_roster(cfg, graph)
    require({k.split("/")[1] for r in rosters.values() for k in r} == set(P["kernels"]),
            "Incomplete kernel families across split")
    paths = set()
    caps = 0
    for cfg in configs:
        row = table[cfg["id"]]
        times = row["times"]
        fields = {"id", "times"}
        require(set(times) == metrics(cfg, row, rosters.get(cfg["id"])), "Missing or extra predicted boundary")
        for x in times.values():
            positive(x)
        if "complete" in times:
            fields.update(("first_qk_to_output", "comparators"))
            require(positive(row["first_qk_to_output"]) <= times["index_to_output"] <= times["complete"],
                    "Inconsistent predicted boundaries")
            require(set(row["comparators"]) == set(P["comparators"]) - {"analytical"},
                    "Incomplete comparator coverage")
            for name, result in row["comparators"].items():
                if isinstance(result, dict):
                    require(name == "pr34" and set(result) == {"unsupported"}
                            and isinstance(result["unsupported"], str) and result["unsupported"].strip(),
                            "Missing comparator prediction or applicability reason")
                else:
                    positive(result)
            paths.add(cfg["path"])
        elif "bandwidth" in row:
            fields.add("bandwidth")
            caps += 1
        require(set(row) == fields, "Unexpected prediction fields")
    require(paths == set(P["development"]["fresh"]["paths"]), "Incomplete path coverage")
    require(caps, "Missing hardware bandwidth intervention")
    return table, rosters


def summarize(values):
    ordered = sorted(values)
    return dict(count=len(ordered), mape=mean(ordered),
                p90=ordered[ceil(.9 * len(ordered)) - 1], worst=ordered[-1])


def evaluate(split, predicted, observed, graphs):
    """Recompute every statistic from complete, paired per-config inputs."""
    configs = manifest(split)
    preds, rosters = predictions(split, predicted, graphs)
    require(observed.get("launches_sha256") == predicted["launches_sha256"], "Measured launch roster mismatch")
    require(observed["gpu"] == "NVIDIA GeForce RTX 5090" and observed["sms"] == 170,
            "Wrong measurement device")
    actual = index(split, observed)
    errors, scores, checks = defaultdict(list), {}, []
    rows, pairs, controls = [], [], {}

    def point(key, name, estimate, truth, mad):
        ape = abs(estimate - truth) / truth
        group = "micro" if name in ("elapsed", "capped") else name
        errors[group].append(ape)
        if name.startswith("kernel/"):
            errors["kernel"].append(ape)
            errors[name.rsplit("/", 1)[0]].append(ape)
        rows.append(dict(id=key, metric=name, predicted=estimate, measured=truth,
                         absolute_error=abs(estimate-truth), ape=ape, mad=mad))
        if name.startswith("kernel/"):
            rows[-1]["fused_components"] = rosters[key][name]
        scores[key, name] = estimate, truth, mad

    for cfg in configs:
        key = cfg["id"]
        pred, obs = preds[key], actual[key]
        require(set(pred["times"]) == set(obs["times"]), "Measured boundaries differ")
        require(obs.get("bandwidth") == pred.get("bandwidth"), "Bandwidth intervention mismatch")
        if "bandwidth" in pred:
            require(isinstance(obs["evidence"], str) and obs["evidence"].strip(),
                    "No independent bandwidth evidence")
            if pred["bandwidth"]["method"] == "paired_memory":
                positive(obs["auxiliary_Bps"])
        if "path" in cfg:
            require(type(obs["forced_rows"]) is int, "Invalid forced fallback count")
            require((obs["path"], obs["design"]) == (cfg["path"], cfg["design"]),
                    "Measured execution path mismatch")
            if cfg["family"] == "exact":
                require(obs["forced_rows"] == 1 and type(obs["passes"]) is int
                        and obs["passes"] == int(cfg["path"][-1]),
                        "Wrong forced fallback execution")
            else:
                require(obs["forced_rows"] == 0, "Ordinary execution includes forced fallback")
            require(set(obs["checks"]) == set(P["functional"]), "Incomplete correctness checks")
            checks.extend((key, name) for name, passed in obs["checks"].items() if passed is not True)
        else:
            require(obs["validated"] is True, "Invalid microbenchmark")
        for name, estimate in pred["times"].items():
            samples = obs["times"][name]
            require(type(samples) is list and samples, "Missing timing samples")
            t = median(positive(x) for x in samples)
            point(key, name, estimate, t, median(abs(x-t) for x in samples))
        if "path" in cfg:
            for name, value in pred["comparators"].items():
                if isinstance(value, dict):
                    rows.append(dict(id=key, metric=name, **value))
                else:
                    _, t, mad = scores[key, "complete"]
                    point(key, name, value, t, mad)
        elif cfg["family"] == "control":
            controls[tuple(cfg[k] for k in DEV_CONTROL)] = key

    def compare(axis, left, right):
        a, u, x = scores[left]
        b, v, y = scores[right]
        noisy = abs(v-u) <= 3 * (x+y)
        pairs.append(dict(axis=axis, left=left, right=right, predicted_ratio=b/a,
                          measured_ratio=v/u, ratio_ape=abs((b/a)/(v/u)-1),
                          correct=None if noisy else (b-a)*(v-u) > 0))

    bandwidth_pairs = set()
    for values, key in controls.items():
        cfg = dict(zip(DEV_CONTROL, values))
        if cfg["competitor"] != "none":
            competitor = cfg["competitor"]
            cfg["competitor"] = "none"
            base = controls[tuple(cfg.values())]
            a, u, _ = scores[base, "elapsed"]
            b, v, _ = scores[key, "elapsed"]
            point(key, "slowdown", b/a, v/u, None)
            if (competitor == "memory"
                    and preds[base].get("bandwidth") == {"method": "paired_memory"}):
                bandwidth_pairs.add(frozenset((key, base)))
        if (key, "capped") in scores:
            compare("bandwidth", (key, "elapsed"), (key, "capped"))

    for family, axes, varied, boundary in (
        ("operator", ("batch", "rows", "context_k", "locality"),
         ("batch", "rows", "context_k", "locality", "design"), "complete"),
        ("control", ("tile", "depth", "locality", "competitor"), tuple(DEV_CONTROL), "elapsed"),
    ):
        for axis in axes:
            matched = defaultdict(list)
            for cfg in configs:
                if cfg["family"] == family:
                    matched[tuple(cfg[k] for k in varied if k != axis)].append((cfg["id"], boundary))
            label = {"rows": "query", "context_k": "context", "competitor": "contention"}.get(axis, axis)
            for group in matched.values():
                for left, right in combinations(group, 2):
                    pair = frozenset((left[0], right[0]))
                    compare("bandwidth" if pair in bandwidth_pairs else label, left, right)
    require({p["axis"] for p in pairs} == set(P["directions"]), "Missing direction axis")
    significant = [p["correct"] for p in pairs if p["correct"] is not None]
    accuracy = mean(significant) if significant else None
    stats = {k: summarize(v) for k, v in errors.items()}
    gates = dict(functional=not checks, direction=accuracy is not None and accuracy >= LIMIT["direction_accuracy_min"],
                 complete_p90=stats["complete"]["p90"] <= LIMIT["complete_p90"])
    for name in ("micro", "kernel", "complete", "slowdown"):
        gates[name] = stats[name]["mape"] <= LIMIT[name + "_mape"]
    for stage in P["stages"]:
        key = "stage/" + stage
        gates[key] = stats[key]["mape"] <= LIMIT["each_major_stage_mape"]
    worst = {}
    for row in rows:
        if "ape" in row and row["ape"] > worst.get(row["metric"], {}).get("ape", -1):
            worst[row["metric"]] = dict(id=row["id"], ape=row["ape"])
    return dict(accepted=all(gates.values()), gates=gates, statistics=stats, worst=worst,
                direction_accuracy=accuracy, functional_failures=checks, points=rows, comparisons=pairs)


def bound_inputs(bundle):
    """Read only development evidence and untimed inputs from the review bundle."""
    files = {name: (bundle / (name + ".json")).read_bytes() for name in
             ("parameters", "review", "development-predictions", "development-measurements",
              "development-launches")}
    data = {k: parse(v) for k, v in files.items()}
    hashes = {k: digest(v) for k, v in files.items()}
    hashes.update(source=source_hash(), protocol=PROTOCOL_SHA)
    review = data["review"]
    binding = dict(source_sha256=hashes["source"], parameters_sha256=hashes["parameters"],
                   protocol_sha256=PROTOCOL_SHA)
    require(all(review[k] == v for k, v in binding.items()), "Review for a different revision")
    require(isinstance(review["evidence"], str) and review["evidence"].strip(), "No review evidence")
    for field in ("simulator_dependencies", "workload_corrections"):
        require(type(review[field]) is list and len(review[field]) == LIMIT[field], f"Failed {field}")
    # The evaluator keeps an independent inventory and never imports predictor code.
    db = data["parameters"]
    require(db["revision"] == P["revision"] and db["parameters"]
            and set(db["parameters"]) == PARAMETERS, "Parameter inventory mismatch")
    require(db["parameters"]["sms"]["value"] == 170, "Wrong device capacity")
    for name, entry in db["parameters"].items():
        require(entry["category"] in ("A", "B", "C", "D") and
                all(isinstance(entry[k], str) and entry[k].strip() for k in
                    ("meaning", "unit", "source", "method", "applicability", "uncertainty", "revision"))
                and positive(entry["low"]) <= positive(entry["value"]) <= positive(entry["high"]),
                f"Incomplete provenance for {name}")
    pred, obs = data["development-predictions"], data["development-measurements"]
    require(all(pred[k] == v for k, v in binding.items()), "Stale development predictions")
    graphs = data["development-launches"]
    require(review["launches_sha256"]["development"] == checksum(graphs), "Unreviewed development graph")
    hashes["reviewed_launches"] = review["launches_sha256"]
    return binding, hashes, evaluate("development", pred, obs, graphs)


def seal(bundle):
    binding, hashes, dev = bound_inputs(bundle)
    require(dev["accepted"], "Development audit failed")
    raw = (bundle / "blind-predictions.json").read_bytes()
    blind = parse(raw)
    require(all(blind[k] == v for k, v in binding.items()), "Stale blind predictions")
    launch_bytes = (bundle / "blind-launches.json").read_bytes()
    graphs = parse(launch_bytes)
    hashes["blind-launches"] = digest(launch_bytes)
    require(hashes["reviewed_launches"]["blind"] == checksum(graphs), "Unreviewed blind graph")
    predictions("blind", blind, graphs)
    grid = manifest("blind")
    shapes = {(r["batch"], r["rows"], r["context_k"]) for r in grid if r["family"] == "operator"}
    require(len(shapes) >= LIMIT["blind_min_configurations"], "Insufficient independent shapes")
    require(not {r["id"] for r in grid}.intersection(r["id"] for r in manifest("development")),
            "Overlapping splits")
    return dict(hashes=hashes, blind_predictions=digest(raw), blind_manifest=checksum(grid),
                development_report=checksum(dev)), blind, graphs


def reserve(path, obj):
    # An interrupted write leaves a spent reservation. Never roll back an attempted opening.
    with path.open("x") as output:
        json.dump(obj, output, sort_keys=True, allow_nan=False)
        output.flush()
        os.fsync(output.fileno())
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def registry_files(registry):
    # The spent key is independent of the model revision.
    name = checksum(manifest("blind"))
    return registry / (name + ".freeze"), registry / (name + ".spent")


def freeze(bundle, registry):
    frozen, spent = registry_files(registry)
    require(not spent.exists(), "Spent split is development only")
    receipt, _, _ = seal(bundle)
    registry.mkdir(parents=True, exist_ok=True, mode=0o700)
    reserve(frozen, receipt)
    return checksum(receipt)


def release(bundle, registry, receipt_sha256, measurements):
    frozen, spent = registry_files(registry)
    require(not spent.exists(), "Spent split is development only")
    locked = parse(frozen.read_bytes())
    require(checksum(locked) == receipt_sha256, "Untrusted freeze receipt")
    current, pred, graphs = seal(bundle)
    require(current == locked, "Frozen inputs changed")
    reserve(spent, dict(reclassified="development", receipt_sha256=receipt_sha256))
    # First and only blind data access. Even malformed or partial files consume this split.
    raw = measurements.read_bytes()
    report = evaluate("blind", pred, parse(raw), graphs)
    return dict(receipt_sha256=receipt_sha256, measurements_sha256=digest(raw),
                future_use="development", **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("manifest").add_argument("split", choices=("development", "blind"))
    for action in ("audit", "freeze", "release"):
        sub = subs.add_parser(action)
        sub.add_argument("bundle", type=Path)
        if action != "audit":
            sub.add_argument("registry", type=Path)
        if action == "release":
            sub.add_argument("receipt")
            sub.add_argument("measurements", type=Path)
    args = parser.parse_args()
    if args.action == "manifest":
        records = manifest(args.split)
        result = dict(split=args.split, source_sha256=source_hash(), protocol_sha256=PROTOCOL_SHA,
                      manifest_sha256=checksum(records), records=records)
    elif args.action == "audit":
        result = bound_inputs(args.bundle)[2]
    elif args.action == "freeze":
        result = dict(receipt_sha256=freeze(args.bundle, args.registry))
    else:
        result = release(args.bundle, args.registry, args.receipt, args.measurements)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    if not result.get("accepted", True):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

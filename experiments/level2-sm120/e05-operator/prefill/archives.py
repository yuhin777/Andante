"""Stage archived native measurements and score a separate prefill prediction file."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

BOARD = Path("level2-sm120/e04-validation/results/20261210-stage1-calibration")
SWEEP = Path("level1-rtx5090/e01-full-batch/results/20261210-rtx5090-prefill-index-sweep")
CORUN = Path("level2-sm120/e05-operator/results/20261212-pr56-rtx5090-mistral-corun")
HISTORIES = (131072, 262144, 524288)
# CSV key, raw workload, index heads, top-k
MODELS = {
    "csa": ("csa", "DeepSeek-V4-Flash CSA", 64, 512),
    "glm": ("glm_mxfp4_native", "glm_mxfp4", 32, 512),
    "ernie": ("ernie", "ernie", 64, 2048),
    "kimi": ("kimi_sglang", "kimi", 32, 2048),
    "mistral": (None, "mistral", 32, 2048),
}
BATCHES = {
    "kimi": {262144: (4, 8), 524288: (1, 4, 8, 16)},
    "ernie": {524288: (1, 4, 8, 16, 24, 32)},
    "mistral": {h: (1, 2, 4, 8, 16) + ((32,) if h == 524288 else ()) for h in HISTORIES},
}
GPU = "NVIDIA GeForce RTX 5090"
METRICS = ("index_us", "rest_us", "total_us")


def require(ok, context):
    if not ok:
        raise ValueError(f"Invalid prefill input {context}")


def positive(value):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, value)
    return value


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"SHA256 for {path}")
    return json.loads(data)


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def board(root):
    folder = root / BOARD
    freeze = json.loads((folder / "freeze.json").read_text())
    profile = verified(folder / "profile-rtx5090.json", freeze["profile_file_sha256"])
    probe = folder.parent / freeze["run_id"] / "summary.json"
    raw = verified(probe, freeze["probe_summary_sha256"])
    residuals = folder / "memory_calibration_residuals.csv"
    speeds = {}
    for label, size in (("l2_gbps", 16), ("dram_gbps", 512)):
        key = f"read_cg_mib{size}_c170_w16"
        row, = (r for r in rows(residuals) if r["config_id"] == key)
        ref, = (r for r in raw["entries"] if r["config_id"] == key)
        for r in (row, ref):
            require(r["role"] == "calibration" and r["unit"] == "GB/s", key)
        speeds[label] = positive(float(row["measured"]))
        require(speeds[label] == ref["median"], key)

    def value(key):
        return positive(profile[key]["value"])

    l2 = value("rop_cycles") + value("return_cycles")
    params = dict(sms=value("sms"), mhz=float(value("core_mhz")),
                  launch=value("cta_launch_cycles"), grid_launch=value("grid_launch_cycles"),
                  credits=value("sm_queue_sectors"),
                  l2_cycles=l2, dram_cycles=round(l2 + value("dram_latency_q16") / 65536), **speeds)
    files = (folder / "freeze.json", folder / "profile-rtx5090.json", residuals, probe)
    return params, {str(p.relative_to(root)): sha(p) for p in files}


def summarize(doc, model, h):
    _, workload, heads, topk = MODELS[model]
    expected = dict(schema="andante-5090-prefill-stage-share-v1", gpu=GPU, sm=[12, 0],
                    batch=1, new_queries=1024, queries=1024, history=h, workload=workload,
                    index_heads=heads, topk=topk, sample_count=21, graph_fallback=None,
                    units="microseconds except index_share_pct",
                    timing_boundary="prepared index operands to attention output",
                    timing_method="same-stream CUDA graph event nodes",
                    stages=["index", "map", "attention"], index_stages=["index"])
    for key, value in expected.items():
        require(type(doc[key]) is type(value) and doc[key] == value, f"{model} H={h} {key}")
    valid = doc["validation"]
    require(valid["passed"] is True if model == "csa" else valid["status"] == "passed", model)
    samples = doc["samples"]
    for key in ("index", "map", "attention", "total"):
        sample = samples[key]
        require(len(sample) == doc["sample_count"], key)
        for interval in sample:
            positive(interval)
    # Each event interval is from the same replay. The outer total has its own events.
    return dict(index_us=median(samples["index"]), total_us=median(samples["total"]),
                rest_us=median(a + b for a, b in zip(samples["map"], samples["attention"])))


def steady_cells():
    return [(m, h, b) for m, lengths in BATCHES.items()
            for h, batches in lengths.items() for b in batches]


def steady(folder, hashes, uuid):
    """Check each steady CSV cell against its hash-verified raw run before comparing modes."""
    grouped = {}
    for name in BATCHES:
        file = "ernie_5090_summary.csv" if name == "ernie" else f"{name}_native_summary.csv"
        for row in rows(folder / file):
            if row.get("record_type", "steady") != "steady":
                continue
            if row.get("mode", "serial") not in ("serial", "dependent"):
                continue
            h, b = int(row["H"]), int(row["B"])
            src = row["source_file"]
            require(row["validation_status"] == "passed", src)
            key = (name, h, b)
            if key not in grouped:
                grouped[key] = (src, {})
            old_src, modes = grouped[key]
            require(src == old_src, key)
            if name == "ernie":
                values = {"serial": row["whole_serial_ms"], "dependent": row["dependent_pipeline_ms"]}
            else:
                values = {row["mode"]: row["ms_per_req"]}
            require(modes.keys().isdisjoint(values), key)
            modes.update({k: positive(float(v)) for k, v in values.items()})

    require(set(grouped) == set(steady_cells()), "steady coverage")
    result = []
    for m, h, b in steady_cells():
        src, modes = grouped[m, h, b]
        doc = verified(folder / src, hashes[src])
        require(doc["history"] == h and doc["sm_count"] == 170, src)
        if m == "ernie":
            require(doc["hardware"] == GPU and uuid in doc["board_before"] and
                    doc["rows"] == 1024 and doc["batch"] == b and
                    doc["workload"] == "ERNIE-5.5-Flash-Preview", src)
            # ERNIE reports joint milliseconds for the batch in its raw file.
            raw = dict(serial=doc["medians"]["whole_serial"]["joint_ms"] / b,
                       dependent=doc["medians"]["dependent_pipeline"]["joint_ms"] / b)
        else:
            require(doc["chip"] == GPU and doc["gpu_uuid"] == uuid and doc["workload"] == m
                    and doc["queries"] == 1024 and doc["B"] == b, src)
            raw = {k: doc["results"][k]["median_ms_per_request"] for k in ("serial", "dependent")}
        require(modes == raw, src)
        result.append(dict(model=m, history=h, batch=b, source=src, sha256=hashes[src],
                           serial_us=1000 * modes["serial"], dependent_us=1000 * modes["dependent"]))
    return result


def stage(experiments, out):
    params, sources = board(experiments)
    sweep, corun = experiments / SWEEP, experiments / CORUN
    hashes = {str(Path(k)): v for v, k in (line.split(maxsplit=1) for line in
                                          (corun / "SHA256SUMS.txt").read_text().splitlines())}
    records = rows(sweep / "measurements.csv")
    anchors, native, targets, boards = {}, {}, {}, {}
    for name, (csv_key, *_) in MODELS.items():
        native[name], anchors[name] = {}, {}
        for h in HISTORIES:
            if name == "mistral":
                src = f"mistral_b1/mistral-b1-h{h}.json"
                path, digest = corun / src, hashes[src]
            else:
                row, = (r for r in records if r["key"] == csv_key and int(r["context_tokens"]) == h)
                path, digest = sweep / row["path"], row["sha256"]
            doc = verified(path, digest)
            observed = summarize(doc, name, h)
            group = "corun" if name == "mistral" else "sweep"
            uuid = doc["gpu_uuid"]
            require(uuid and boards.setdefault(group, uuid) == uuid, path)
            native[name][str(h)] = observed
            files = targets if h == HISTORIES[1] else sources
            files[str(path.relative_to(experiments))] = digest
            if h != HISTORIES[1]:
                anchors[name][str(h)] = {k: observed[k] for k in ("index_us", "rest_us")}

    cells = steady(corun, hashes, boards["corun"])
    calibration = dict(board=params, anchors=anchors, sources=sources)
    observations = dict(native=native, steady=cells, sources=targets, gpu_uuids=boards)
    out.mkdir(parents=True)
    write(out / "calibration.json", calibration)
    write(out / "targets.json", observations)


def write(path, doc):
    with path.open("x", encoding="utf-8") as f:
        json.dump(doc, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


def residual(predicted, observed):
    error = 100 * (positive(predicted) / positive(observed) - 1)
    return dict(predicted_us=predicted, observed_us=observed, signed_error_pct=error,
                abs_error_pct=abs(error))


def stats(records):
    errors = sorted(r["abs_error_pct"] for r in records)
    return dict(count=len(errors), mape_pct=mean(errors), max_abs_error_pct=errors[-1],
                p90_abs_error_pct=errors[math.ceil(0.9 * len(errors)) - 1],
                mean_signed_error_pct=mean(r["signed_error_pct"] for r in records))


def score(targets, predictions):
    """Keep the five interpolated rows separate from anchors and active-batch transfer."""
    observed, predicted = targets["native"], predictions["native"]
    for grid in (observed, predicted):
        require(grid.keys() == MODELS.keys(), "native workloads")
        for name in MODELS:
            require(grid[name].keys() == set(map(str, HISTORIES)), f"{name} context lengths")

    report = {}
    for split, histories in (("midpoint", HISTORIES[1:2]), ("endpoint_diagnostics", HISTORIES[::2])):
        cases = []
        for name in MODELS:
            for h in histories:
                actual, estimate = observed[name][str(h)], predicted[name][str(h)]
                cases.append(dict(model=name, history=h, **{
                    k: residual(estimate[k], actual[k]) for k in METRICS}))
        report[split] = dict(cases=cases, metrics={k: stats([r[k] for r in cases]) for k in METRICS})

    cells = targets["steady"]
    expected = steady_cells()
    require(len(cells) == len(expected) and
            {(r["model"], r["history"], r["batch"]) for r in cells} == set(expected),
            "steady coverage")
    cases = []
    for row in cells:
        m, h = row["model"], row["history"]
        modes = {k: positive(row[k + "_us"]) for k in ("serial", "dependent")}
        best = min(modes, key=modes.get)
        error = residual(predicted[m][str(h)]["total_us"], modes[best])
        cases.append(dict(model=m, history=h, batch=row["batch"], best_mode=best, **error))
    report["steady"] = dict(
        cases=cases, metrics=stats(cases), coverage=BATCHES,
        by_model={m: stats([r for r in cases if r["model"] == m]) for m in BATCHES})
    report["limitations"] = [
        "Retrospective native prepared-operand to attention-output timings at Q=1024.",
        "Endpoint index and rest measurements are calibration inputs. Total uses independent events.",
        "Steady comparisons reuse one batch-independent prediction per model and history.",
        "Each observed cell counts once. Mistral has more observations. CSA and GLM lack steady data.",
        "Best measured serial or dependent time per request is an empirical lower envelope.",
        "GPU instances, clocks and harnesses can differ. No hardware speedup is validated here.",
    ]
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    extract = commands.add_parser("stage")
    extract.add_argument("--experiments", type=Path, required=True)
    extract.add_argument("--out", type=Path, required=True)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--targets", type=Path, required=True)
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    try:
        if args.action == "stage":
            stage(args.experiments, args.out)
        else:
            report = score(json.loads(args.targets.read_bytes()), json.loads(args.predictions.read_bytes()))
            report.update(targets_sha256=sha(args.targets), predictions_sha256=sha(args.predictions))
            write(args.out, report)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()

"""Join predictions to visible development observations, outside the model."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import itertools
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

import hardware
from predict import parse, predict
from engine import STAGES
from extract_grids import project


def distribution(items):
    es = sorted(r["ape"] for r in items)
    if not es:
        return {"status": "missing"}
    return dict(n=len(es), mape=mean(es), median=median(es), p90=es[ceil(.90*len(es))-1],
                mae_us=mean(r["absolute_us"] for r in items),
                worst=max(items, key=lambda r: r["ape"]))


def error(case, y, estimate):
    measured = y["median_us"]
    return dict(case=case, measured_us=measured, predicted_us=estimate, mad_us=y["mad_us"],
                absolute_us=abs(estimate-measured), ape=abs(estimate/measured-1))


def directions(rows):
    pairs = []
    for a, b in itertools.combinations(rows, 2):
        if abs(a["measured_us"] - b["measured_us"]) <= 3*(a["mad_us"] + b["mad_us"]):
            continue
        ratio = b["measured_us"] / a["measured_us"]
        forecast = b["predicted_us"] / a["predicted_us"]
        pairs.append(dict(left=a["case"], right=b["case"], measured_ratio=ratio,
                          predicted_ratio=forecast, correct=(forecast-1)*(ratio-1)>0,
                          ratio_ape=abs(forecast/ratio-1)))
    return dict(significant=len(pairs), pairs=pairs,
                accuracy=mean(r["correct"] for r in pairs) if pairs else None,
                ratio_mape=mean(r["ratio_ape"] for r in pairs) if pairs else None)


def check_native(data):
    n = data["batch"] * data["rows_per_request"]
    lse = data["lse"]
    if (lse["elements"] != n*64 or lse["base"] != 2 or not 0 <= lse["max_abs"] < 0.005
            or len(data["correctness"]) != data["batch"]):
        raise ValueError("missing or failed native functional evidence")
    for record in data["correctness"]:
        att = record["attention"]
        if (record["unique_winner_lists"] != data["rows_per_request"]
                or att["fp8_weight_bound_violations"] or att["relative_rms"] > att["relative_rms_limit"]):
            raise ValueError("winner or numerical check failed")
    for arm in ("uninstrumented", "marked"):
        for key in ("ids_sha256", "slots_sha256", "output_sha256"):
            expected = [rec[key] for rec in data["correctness"]]
            if data[arm]["replay_hashes"][key] != expected:
                raise ValueError("graph replay hash mismatch")
        for key in (("complete",) if arm=="uninstrumented" else ("complete","index_to_output",*STAGES)):
            r = data[arm][key]
            raw = r["samples_us"]
            if (len(raw) != 21 or min(raw) <= 0 or median(raw) != r["median_us"]
                    or median(abs(x-r["median_us"]) for x in raw) != r["mad_us"]):
                raise ValueError("invalid event series")


def legacy():
    split = json.loads(Path(__file__).with_name("protocol.json").read_text())["development"]["legacy"]
    for b, k in itertools.product(split["batch"], split["context_k"]):
        yield f"b{b}-h{k}k", dict(batch=b, rows=128, length=k*1024, seed=713, design="B0")


def one(entry):
    case, d, h = entry
    return case, predict(parse(d), h)


def study(root, out, h, grids=None, fresh=None, workers=1):
    out.mkdir(parents=True, exist_ok=False)
    errors = defaultdict(list)
    predictions, missing = {}, []
    identities = {}
    cases = [(case, d, root / (case+".json")) for case, d in legacy()]
    if fresh:
        split = json.loads(Path(__file__).with_name("protocol.json").read_text())["development"]["fresh"]
        for b,q,k,loc in itertools.product(*(split[x] for x in ("batch","rows","context_k","locality"))):
            for design in ("B0", "B1"):
                name = f"{design}-b{b}-q{q}-h{k}k-{loc}"
                path = fresh / (name+".json")
                if not path.exists():
                    missing.append(name)
                    continue
                raw = (fresh / (name+".work.json")).read_bytes()
                graph = (fresh / (name[3:]+".graph.json")).read_bytes()
                d = json.loads(raw)
                d["gemm"] = project(json.loads(graph))
                identities[name] = sha256(raw).hexdigest(), sha256(graph).hexdigest()
                if (d["batch"], d["rows"], d["length"], d["seed"], d["locality"], d["design"]) != (
                        b, q, k*1024, split["seed"], loc, design):
                    raise ValueError("wrong development sidecar")
                cases.append((name, d, path))
    # Finish prediction before opening any timing record.
    for case, d, _ in cases:
        if grids and case.startswith("b"):
            d["gemm"] = json.loads((grids / (case+".json")).read_text())
    tasks = sorted(((case,d,h) for case,d,_ in cases),
                   key=lambda x:x[1]["rows"]*x[1]["batch"], reverse=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            predictions.update(pool.map(one, tasks))
    else:
        predictions.update(map(one, tasks))
    (out / "predictions.json").write_text(json.dumps(predictions, allow_nan=False))
    for case, d, path in cases:
        data = json.loads(path.read_text())
        if case in identities:
            if (data["work_sha256"], data["graph_sha256"]) != identities[case]:
                raise ValueError("stale graph geometry or sidecar")
            if (data["design"], data["locality"]) != (d["design"], d["locality"]):
                raise ValueError("fresh design or locality mismatch")
            check_native(data)
        env = data["environment"]
        if (data["status"], data["batch"], data["rows_per_request"], data["length"], data["seed"],
                env["gpu"], env["sms"], env["flashinfer_revision"]) != (
                "ok", d["batch"], d["rows"], d["length"], d["seed"], "NVIDIA GeForce RTX 5090", 170,
                "4f3c43cf9029a5028fb0b8e039e91f75b44d6fee"):
            raise ValueError(f"identity or measurement failure: {case}")
        result = predictions[case]
        actual = data["uninstrumented"]["complete"]
        if case == "b1-h4k":
            # Isolated comparator only. Never an input to analytical prediction.
            anchor = actual["median_us"] / (d["batch"]*d["rows"])
        else:
            errors["linear"].append(error(case, actual, anchor*d["batch"]*d["rows"]))
        errors["roofline"].append(error(case, actual, result["roofline_us"]))
        errors["complete"].append(error(case, actual, result["complete_us"]))
        errors["index_to_output"].append(error(case, data["marked"]["index_to_output"],
                                                 result["index_to_output_us"]))
        for stage in STAGES:
            errors[stage].append(error(case, data["marked"][stage], result["stages_us"][stage]))
    summary = {k: distribution(v) for k,v in errors.items()}
    neighbors = {}
    axes = ("batch", "rows", "length", "locality", "design")
    for axis in axes:
        groups = defaultdict(list)
        for (_, d, _), point in zip(cases, errors["complete"], strict=True):
            key = (d["seed"],) + tuple(d.get(x, "random") for x in axes if x != axis)
            groups[key].append(point)
        pairs = [p for g in groups.values() for p in directions(g)["pairs"]]
        neighbors[axis] = dict(pairs=pairs, significant=len(pairs),
                               accuracy=mean(p["correct"] for p in pairs) if pairs else None,
                               ratio_mape=mean(p["ratio_ape"] for p in pairs) if pairs else None)
    report = dict(matched=neighbors, status="development only", accepted=False, summary=summary, errors=errors,
                  directions=directions(errors["complete"]), missing_fresh=missing,
                  pr34="unsupported: requires B32, Q1024 and paper contexts",
                  unobserved=["internal first QK", "final store acknowledgement"])
    (out / "development.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print({k: round(v["mape"], 4) for k, v in summary.items()})
    print("P90", summary["complete"]["p90"], "direction", report["directions"]["accuracy"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("hardware", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--grids", type=Path)
    p.add_argument("--fresh", type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    study(a.root, a.out, hardware.load(a.hardware), a.grids, a.fresh, a.workers)

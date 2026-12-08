"""Score development kernels after prediction. No profiler record enters the scheduler."""
import argparse
from collections import defaultdict
from contextlib import closing
import gzip
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile

import hardware
from development import distribution, error, legacy
from extract_grids import VECTOR, project, QUERY, ordered
from predict import parse
from schema import Unsupported
import software


def profile(path):
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "e1.sqlite"
        with gzip.open(path, "rb") as src, raw.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        with closing(sqlite3.connect(raw.as_uri()+"?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(QUERY).fetchall()
            # The signed duration is an evaluation label only. Match by launch order.
            actual = db.execute("SELECT (end-start)*0.001 FROM CUPTI_ACTIVITY_KIND_KERNEL "
                                "ORDER BY rowid").fetchall()
            return project(ordered(db)), [(r["kernel"], t[0]) for r,t in zip(rows, actual, strict=True)]


def identity(n):
    name = n.name
    if n.stage == "prepare":
        if name.endswith("_reduce"):
            return "preparation", "splitKreduce_kernel"
        for suffix, key in (("_rope","rotate"), ("_pool","pool"), ("pack_","pack"),
                            ("append_","append"), ("norm","norm"), ("scale","scale"), ("cast","cast")):
            if suffix in name:
                return "preparation", VECTOR[key]
        return "preparation", "Kernel2"
    if n.stage == "count_and_map":
        return "mapping", name
    if n.stage == "attention":
        return "attention", "sparse_mla_prefill_mg_dual_kernel"
    if name.startswith(("tau_", "finalize_")):
        return "topk", name.split("_")[0]+"_kernel"
    return "indexer", "rows_kernel" if name == "rows" else "score_kernel"


def group(nodes, timeline, h):
    groups = []
    if [n.name for n in nodes] != list(timeline):
        raise Unsupported("model launch order changed")
    for n in nodes:
        # CUPTI records a device fill in its own table outside kernel intervals.
        if n.engine == "control" and n.name.endswith("_zero"):
            continue
        if n.launch:
            family, symbol = identity(n)
            groups.append(dict(name=n.name, family=family, symbol=symbol, parts=[],
                               predicted_us=-h["launch"]/h["mhz"]))
        # CUPTI kernel duration excludes the device-side gap between launches.
        groups[-1]["parts"].append(n.name)
        groups[-1]["predicted_us"] += timeline[n.name]["cycles"] / h["mhz"]
    return groups


def compare(root, prediction, h):
    preds = json.loads(prediction.read_text())
    errors, by_family, by_kernel = [], defaultdict(list), defaultdict(list)
    for case, d in legacy():
        d["gemm"], actual = profile(root / (case+".sqlite.gz"))
        grouped = group(software.build(parse(d), h), preds[case]["timeline"], h)
        for g, (symbol, us) in zip(grouped, actual, strict=True):
            if symbol != g["symbol"] or us <= 0:
                raise Unsupported(f"unexpected {case} kernel {symbol} for {g['name']}")
            row = dict(g, **{"case":case, "measured_us":us})
            row.update(error(case, dict(median_us=us, mad_us=None), g["predicted_us"]))
            errors.append(row)
            by_kernel[g["name"]].append(row)
            by_family[g["family"]].append(row)
    return dict(boundary="single profiled graph, CUPTI start to end, no graph dispatch gap",
                distribution=distribution(errors), errors=errors,
                families={k:distribution(v) for k,v in by_family.items()},
                identities={k:distribution(v) for k,v in by_kernel.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profiles", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("hardware", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = compare(a.profiles, a.predictions, hardware.load(a.hardware))
    with a.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("kernel", result["distribution"]["n"], result["distribution"]["mape"],
          {k:round(v["mape"], 3) for k,v in result["families"].items()})

"""Predict from dimensions, untimed execution choices and hardware only."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import engine
import hardware
import indexer
import software
from schema import Unsupported, Workload


def parse(d):
    if type(d) is not dict or set(d) - Workload.__dataclass_fields__.keys():
        raise Unsupported("unexpected workload fields")
    d = d.copy()
    for k in ("fallback", "candidates"):
        if d.get(k) is not None:
            rows = d[k]
            if type(rows) is not dict or any(str(int(i)) != str(i) for i in rows):
                raise Unsupported("noncanonical row keys")
            d[k] = {int(i): v for i, v in rows.items()}
    if d.get("addresses") is not None:
        d["addresses"] = tuple(tuple(x) for x in d["addresses"])
    w = Workload(**d)
    if w.candidates is not None:
        software._check(w)
        # The second row of each pair determines its dispatch. Only count
        # sampled pairs after checking every supplied row's class and range.
        first = max(0, 4*(49152+1) - (w.length-w.rows) - 2)
        if len(w.candidates) != w.batch*max(0, w.rows-first):
            raise Unsupported("supply all sampled row counts or omit candidates for static work")
    return w


def roofline(nodes, h):
    """Ideal serialized kernel bound. Grant perfect reuse within each grid."""
    costs = []
    for n in nodes:
        tc = sum(n.work.get(k, 0) / h[k + "_rate"] for k in engine.TENSOR)
        alu = max(n.work.get(k, 0) / h[k + "_rate"] for k in engine.ALU)
        compulsory = sum(t.unique for t in n.traffic)
        costs.append(max(tc / h["sms"], alu / h["sms"], compulsory / h["dram_bw"]))
    return sum(costs) / h["mhz"]


def predict(w, h, warm=1):
    start = perf_counter()
    model = software if w.design in ("B0", "B1") else indexer
    nodes = model.build(w, h)
    result = engine.run(nodes, h, warm=warm)
    result["work_source"] = {
        "launch": "extracted" if w.gemm else "static tiling",
        "selection": "supplied" if w.candidates is not None else "static ordinary candidate scenario",
        "fallback": "supplied" if w.fallback is not None else "assume empty",
        "gather": "ordered physical compressed slots, anonymous append addresses"
                  if w.addresses is not None else "static " + w.locality + " winner scenario",
    }
    if model is software:
        result["roofline_us"] = roofline(nodes, h)
    result["wall_seconds"] = perf_counter() - start
    result["status"] = "prediction"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    parser.add_argument("--hardware", required=True, type=Path)
    parser.add_argument("--cold", action="store_true")
    args = parser.parse_args()
    try:
        task = parse(json.loads(args.workload.read_text()))
        print(json.dumps(predict(task, hardware.load(args.hardware), int(not args.cold)),
                         indent=2, allow_nan=False))
    except (Unsupported, TypeError, ValueError) as e:
        print(json.dumps({"status": "unsupported", "reason": str(e)}))
        raise SystemExit(2)

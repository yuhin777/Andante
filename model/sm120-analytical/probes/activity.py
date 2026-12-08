"""CUPTI activity labels for development only. Never feed activity into prediction."""
import argparse
from decimal import Decimal
import gc
import itertools
import json
from pathlib import Path
import tempfile

import torch

from batch import Batch
from native import fused_map, linear_pages, save
import reference as ref
from sweep import capture, verify_replay, warm_graph


def activity(case, result):
    case.full()
    torch.cuda.synchronize()
    graph, _ = capture(case, marked=False)
    warm_graph(graph)
    # A PDL successor may start before a producer finishes. Retain both
    # boundaries so that a consumer's wait is visible in the same replay.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(9):
            graph.replay()
        torch.cuda.synchronize()
    verify_replay(case, graph, result["correctness"])
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp)/"activity.json"
        prof.export_chrome_trace(str(dst))
        events = [e for e in json.loads(dst.read_text(), parse_float=Decimal)["traceEvents"]
                  if e.get("cat") == "kernel"]
    if len(events) == 0 or len(events)%9:
        raise ValueError(f"incomplete activity series of {len(events)} kernels")
    events.sort(key=lambda x:x["ts"])
    count = len(events)//9
    roots = [e["ts"] for e in events[::count]]
    for j in range(8):
        if max(x["ts"]+x["dur"] for x in events[j*count:(j+1)*count]) > roots[j+1]:
            raise ValueError("overlap crossed a graph replay boundary")
    rows = []
    for i in range(count):
        copies = events[i::count]
        if len({x["name"] for x in copies}) != 1 or min(x["dur"] for x in copies) <= 0:
            raise ValueError("unstable profiler launch order or lost interval")
        rows.append(dict(symbol=copies[0]["name"], samples_us=[float(x["dur"]) for x in copies],
                         starts_us=[float(x["ts"]-t) for x,t in zip(copies, roots, strict=True)],
                         streams=[int(x["args"]["stream"]) for x in copies]))
    return rows


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fresh", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--only")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    env = ref.metadata()
    f = json.loads((Path(__file__).resolve().parents[1]/"protocol.json").read_text())["development"]["fresh"]
    for b,q,k,loc in itertools.product(*(f[x] for x in ("batch","rows","context_k","locality"))):
        tag = f"b{b}-q{q}-h{k}k-{loc}"
        if args.only and args.only != tag:
            continue
        case = Batch(b,k*1024,f["seed"],rows=q,compact=True)
        if loc == "linear":
            linear_pages(case)
        for design in ("B0","B1"):
            name = design+"-"+tag
            path = args.out / (name+".json")
            if args.resume and path.exists():
                continue
            print(name, flush=True)
            record = json.loads((args.fresh / (name+".json")).read_text())
            if record["status"] != "ok" or env != record["environment"]:
                raise ValueError("expected matching validated run")
            if design == "B1":
                case.count_and_map = lambda: fused_map(case)
            labels = activity(case, record)
            save(path, dict(work_sha256=record["work_sha256"], graph_sha256=record["graph_sha256"],
                            kernels=labels, replay_checked=True))
        del case
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

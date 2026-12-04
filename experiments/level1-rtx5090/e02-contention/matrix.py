"""Time isolated and concurrent branches for one validated E1 full-batch fixture."""

import argparse
import json
from pathlib import Path
import random
import statistics
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e01-full-batch"))
from batch import Batch, digest
from sweep import SEED, save
from measure import graph_pair


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("point", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nsys", action="store_true")
    args = parser.parse_args()
    point = json.loads(args.point.read_text())
    if point["status"] != "ok":
        raise ValueError("An independently validated E1 fixture is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    case = Batch(point["batch"], point["length"], SEED, point["rows_per_request"], compact=True)
    assert case.fixture_fingerprints() == point["fixture_sha256"]
    query, weights = case.prepare()
    case.select(weights)
    case.count_and_map()
    case.attend(query)
    torch.cuda.synchronize()

    def branch(fn):
        def launch(stream):
            with torch.cuda.stream(torch.cuda.ExternalStream(stream)):
                fn()
            return 0
        return launch

    operations = {"A": branch(lambda: case.select(weights)), "B": branch(lambda: case.attend(query))}
    graphs = {mode: graph_pair(operations, mode) for mode in ("A", "B", "AB", "BA")}
    for graph, _ in graphs.values():
        for _ in range(5):
            graph.replay()
    torch.cuda.synchronize()
    if args.nsys:
        torch.cuda.cudart().cudaProfilerStart()
        for mode in ("AB", "BA"):
            graphs[mode][0].replay()
            torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    samples = {mode: [] for mode in graphs}
    rng = random.Random(SEED)
    for _ in range(25):
        order = list(graphs)
        rng.shuffle(order)
        for mode in order:
            samples[mode].append(graphs[mode][1]())
    for mode in ("AB", "BA"):
        case.ids.fill_(-2)
        case.out.fill_(float("nan"))
        graphs[mode][0].replay()
        torch.cuda.synchronize()
        for key, tensor in (("ids_sha256", case.ids), ("output_sha256", case.out)):
            assert [digest(t) for t in tensor.chunk(case.batch)] == [r[key] for r in point["correctness"]]
    medians = {mode: statistics.median(max(s["completion_us"].values()) for s in series)
               for mode, series in samples.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / args.point.name, dict(fixture_sha256=point["fixture_sha256"],
         last_completion_median_us=medians, samples=samples))


if __name__ == "__main__":
    main()

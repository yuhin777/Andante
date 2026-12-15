"""Compare real-ID CSA schedules on one already prepared E1 prefill fixture."""

import argparse
from copy import copy
import json
from pathlib import Path
import random
import statistics
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared-baseline"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sm120/kernels/csa"))
from batch import Batch, digest
import reference
from sweep import save


MODES = ("whole", "serial128", "overlap128", "serial512", "overlap512")


def groups(case, size):
    # Each descriptor uses views into the same prepared storage as the whole batch.
    if case.rows % size:
        raise ValueError("Each request must contain an integer number of groups")
    for req in range(case.batch):
        for start in range(0, case.rows, size):
            row = req * case.rows + start
            query_rows = slice(row, row + size)
            keys = slice(req * case.nkeys, (req + 1) * case.nkeys)
            view = copy(case)
            view.batch, view.rows, view.nr, view.first = 1, size, size, case.first + start
            view.qb, view.kb = reference.int32(0, size), reference.int32(0, case.nkeys)
            view.offset = case.offset[req:req + 1] + start
            view.tables = [t[req:req + 1] for t in case.tables]
            view.k, view.ks = case.k[keys], case.ks[keys]
            for name in ("q_index", "qs", "ids", "counts", "local", "extra", "lens", "out"):
                setattr(view, name, getattr(case, name)[query_rows])
            yield view, query_rows


class Schedule:
    def __init__(self, descriptors, overlap):
        self.descriptors = descriptors
        self.overlap = overlap
        self.prod, self.cons = torch.cuda.Stream(), torch.cuda.Stream()
        self.ready = [torch.cuda.Event() for _ in descriptors]
        self.done = [torch.cuda.Event() for _ in descriptors]

    def run(self, query, weights):
        root = torch.cuda.current_stream()
        self.prod.wait_stream(root)
        self.cons.wait_stream(root)
        for i, (case, rows) in enumerate(self.descriptors):
            with torch.cuda.stream(self.prod):
                # Both grouped schedules allow at most two groups in flight.
                depth = 2 if self.overlap else 1
                if i >= depth:
                    self.prod.wait_event(self.done[i - depth])
                case.select(weights[rows])
                self.ready[i].record()
            with torch.cuda.stream(self.cons):
                self.cons.wait_event(self.ready[i])
                case.count_and_map()
                case.attend(query[rows])
                self.done[i].record()
        root.wait_stream(self.cons)
        root.wait_stream(self.prod)


def hashes(case):
    return {key: [digest(t) for t in array.chunk(case.batch)] for key, array in (
        ("ids_sha256", case.ids), ("slots_sha256", case.extra), ("output_sha256", case.out))}


def poison(case):
    for t in (case.ids, case.counts, case.extra, case.local, case.lens):
        t.fill_(-2)
    case.out.fill_(float("nan"))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("point", type=Path, help="Independently validated E1 fixture JSON")
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    point = json.loads(args.point.read_text())
    environment = reference.metadata()
    assert point["status"] == "ok" and point["environment"] == environment
    torch.backends.cuda.matmul.allow_tf32 = False
    case = Batch(point["batch"], point["length"], point["seed"], point["rows_per_request"], compact=True)
    assert case.fixture_fingerprints() == point["fixture_sha256"]
    # Capture one shared preparation graph. Every schedule consumes these exact buffers.
    case.prepare()
    torch.cuda.synchronize()
    prep = torch.cuda.CUDAGraph()
    with torch.cuda.graph(prep):
        query, weights = case.prepare()
    prep.replay()
    torch.cuda.synchronize()

    def whole():
        case.select(weights)
        case.count_and_map()
        case.attend(query)

    descriptors = {n: list(groups(case, n)) for n in (128, 512)}
    schedules = {name: Schedule(descriptors[int(name.removeprefix(prefix))], prefix == "overlap")
                 for name in MODES[1:] for prefix in ("serial", "overlap") if name.startswith(prefix)}
    graphs = {}
    for name in MODES:
        print(args.point.stem, name, "capture", flush=True)
        def launch():
            if name == "whole":
                whole()
            else:
                schedules[name].run(query, weights)
        launch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        graphs[name] = graph
    if args.profile:
        torch.cuda.cudart().cudaProfilerStart()
        for graph in graphs.values():
            graph.replay()
            torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return

    for _ in range(4):
        for graph in graphs.values():
            prep.replay()
            graph.replay()
    torch.cuda.synchronize()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    for event in events:
        event.record()
    torch.cuda.synchronize()
    rng = random.Random(point["seed"])
    rounds = []
    for _ in range(21):
        order = rng.sample(MODES, len(MODES))
        sample = {}
        for name in order:
            events[0].record()
            prep.replay()
            events[1].record()
            graphs[name].replay()
            events[2].record()
            events[2].synchronize()
            sample[name] = {"full_us": round(events[0].elapsed_time(events[2]) * 1000, 3),
                            "tail_us": round(events[1].elapsed_time(events[2]) * 1000, 3)}
        rounds.append(sample)
    expected = {field: [r[field] for r in point["correctness"]]
                for field in ("ids_sha256", "slots_sha256", "output_sha256")}
    for name, graph in graphs.items():
        poison(case)
        prep.replay()
        graph.replay()
        actual = hashes(case)
        if actual != expected:
            bad = {k: [i for i, (a, b) in enumerate(zip(actual[k], expected[k], strict=True)) if a != b]
                   for k in expected}
            raise AssertionError(f"{name} differs from E1: {bad}")
    examples = []
    for req in sorted({0, case.batch - 1}):
        for row in (0, 127, 128, 511, 512, case.rows - 1):
            r = req * case.rows + row
            positions = [0, 127, 255, 511]
            ids = case.ids[r, positions].tolist()
            slots = case.extra[r, positions].tolist()
            visible = (case.first + row + 1) // 4
            assert all(0 <= i < visible for i in ids)
            examples.append(dict(request=req, row=row, visible_keys=visible,
                                 winner_positions=positions, ids=ids, physical_slots=slots))
    result = dict(batch=case.batch, length=case.length, rows_per_request=case.rows,
                  environment=environment, fixture_sha256=point["fixture_sha256"],
                  checked_modes=list(graphs), expected_sha256=expected, id_examples=examples, rounds=rounds)
    save(args.output / args.point.name, result)
    print({m: round(statistics.median(s[m]["tail_us"] for s in rounds), 2) for m in MODES}, flush=True)


if __name__ == "__main__":
    main()

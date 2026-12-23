"""Capture and time complete finite native sparse batches on ready private inputs."""

import argparse
import json
from pathlib import Path
import shutil

import benchmark
import suite
from operator_input import LENGTHS, SHAPES, make_request

ROOT = Path(__file__).resolve().parent


def stage(sglang, destination):
    suite.bundle(sglang, destination)
    shutil.copy2(__file__, destination / "prepared.py")
    (destination / "manifest.json").write_text(json.dumps(suite.inventory(destination), indent=2) + "\n")
    print(suite.validate(destination))


def counts(context):
    return [1, 4 if context == 131072 else 8]


def graphs(torch, op, first, capture):
    # No stage reads hidden states, generates Q/K or updates a KV cache.
    steps = [op.index, op.mapping, op.attention]
    serial, _ = capture(torch, steps, False, False)
    producer, _ = capture(torch, steps[:1], False, False)
    consumer, _ = capture(torch, steps[1:], False, False)
    marked, events = capture(torch, steps, True, True) if first else (None, [])
    return serial, producer, consumer, marked, events


class Request:
    def __init__(self, torch, name, context, seed, first):
        import capture
        from selector_trace import Collector

        collector = Collector(context) if first else None
        self.op = op = make_request(torch, name, context, seed, collector=collector)
        if first:
            self.trace, self.stops = collector.finish()
        self.record = dict(op.record, checked_sha256=op.record["results_sha256"])
        if name == "csa":
            self.record["validation"]["backend"] = benchmark.kernels.BACKENDS["csa"]
        if self.record["seed"] != seed or len(op.results[0]) != capture.ROWS:
            raise ValueError("Invalid ready request")
        self.verify()
        self.serial, self.producer, self.consumer, self.marked, self.events = graphs(
            torch, op, first, capture.graph_for)
        self.ready = torch.cuda.Event()

    def verify(self):
        from batch import digest
        if (digest(*self.op.inputs) != self.record["inputs_sha256"]
                or digest(*self.op.results) != self.record["checked_sha256"]):
            raise ValueError(f"Changed prepared input, ID, map, output or LSE for {self.record['seed']}")

    def clear_outputs(self):
        # op.poison also destroys ready queries, packed keys and the suffix cache.
        for tensor in self.op.results:
            tensor.fill_(float("nan") if tensor.is_floating_point() else -2)
        if hasattr(self.op, "case"):
            self.op.case.counts.zero_()
            self.op.case.lens.zero_()


def submit(cuda, requests, side):
    stream = cuda.current_stream()
    for req in requests:
        if side is None:
            req.serial.replay()
        else:
            req.producer.replay()
            req.ready.record(stream)
            with cuda.stream(side):
                side.wait_event(req.ready)
                req.consumer.replay()
    if side is not None:
        stream.wait_stream(side)


def run_case(cuda, requests, tier, device):
    import capture
    n = len(requests)
    first = requests[0]
    pairs = benchmark.PROTOCOL[tier][0]
    streams = {"serial": None, "pipeline": cuda.Stream()}
    start, end = (cuda.Event(enable_timing=True) for _ in range(2))
    for event in (start, end):
        event.record()
    cuda.synchronize()
    if n == 1:
        first.clear_outputs()
        first.marked.replay()
        cuda.synchronize()
        first.verify()
    for side in streams.values():
        for req in requests:
            req.clear_outputs()
        submit(cuda, requests, side)
        cuda.synchronize()
        for req in requests:
            req.verify()
        for _ in range(1 if tier == "check" else 10):
            submit(cuda, requests, side)
        cuda.synchronize()

    result = dict(batch=n, finite_rows=1024 * n, pairs=pairs, samples=[], before=capture.telemetry(device))
    for pair in range(pairs):
        for arm in benchmark.order(pair):
            # Events surround submission including all handoffs and the final join.
            start.record()
            submit(cuda, requests, streams[arm])
            end.record()
            end.synchronize()
            row = dict(pair=pair, arm=arm, unmarked_us=benchmark.interval(start, end))
            if n == 1 and arm == "serial":
                first.marked.replay()
                cuda.synchronize()
                a, b, _, c = first.events
                row.update(index_us=benchmark.interval(a, b), map_attention_us=benchmark.interval(b, c),
                           marked_us=benchmark.interval(a, c))
                if abs(row["index_us"] + row["map_attention_us"] - row["marked_us"]) > 0.5:
                    raise ValueError("Non-additive calibration events")
            if tier == "confirm":
                result["samples"].append(row)
    result["after"] = capture.telemetry(device)
    for req in requests:
        req.verify()
    return dict(**result, verified=True, inputs_verified=True)


def acquire(torch, args, device, directory):
    import capture
    name, n, offset = args.workload, args.context, args.offset
    sizes = counts(n)
    pool = []
    for i in range(sizes[-1]):
        seed = (713 if name == "csa" else 20261210) + offset + 97 * i
        req = Request(torch, name, n, seed, i == 0)
        if pool and any(req.record[k] != pool[0].record[k] for k in ("contract", "weights_sha256")):
            raise ValueError("Inconsistent layer")
        if any(req.record[k] == old.record[k] for k in ("inputs_sha256", "ids_sha256") for old in pool):
            raise ValueError("Duplicate request inputs or IDs")
        pool.append(req)
    torch.cuda.synchronize()
    first = pool[0]
    record = dict(schema="sm120.prepared.v1", boundary="prepared_sparse", tier=args.tier,
                  workload=name, context=n, seed_offset=offset, counts=sizes, rows=1024,
                  source_hashes=json.loads((ROOT / "manifest.json").read_text()), device=device,
                  requests=[req.record for req in pool], cases=[], trace=first.trace, stops=first.stops,
                  ids=capture.save_ids(directory, "first", first.op.results[0]))
    for size in sizes:
        case = run_case(torch.cuda, pool[:size], args.tier, device)
        benchmark.save(directory / f"b{size}.json", case)
        record["cases"].append(case)
    record["conversion"] = benchmark.conversion_control(torch, first.op, args.tier)
    record["dispatch"] = benchmark.dispatch(torch, first)
    record["dispatch_sha256"] = benchmark.kernels.dispatch(record)
    benchmark.save(directory / "run.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="cmd")
    bundle = commands.add_parser("stage")
    bundle.add_argument("sglang", type=Path)
    bundle.add_argument("directory", type=Path)
    run = commands.add_parser("run")
    run.add_argument("output", type=Path)
    run.add_argument("--workload", required=True, choices=("csa", *SHAPES))
    run.add_argument("--context", required=True, type=int, choices=LENGTHS)
    run.add_argument("--tier", choices=("check", "confirm"), default="check")
    run.add_argument("--offset", type=int, default=100000)
    run.add_argument("--uuid")
    args = parser.parse_args()
    if args.cmd == "stage":
        return stage(args.sglang, args.directory)
    args.counts = counts(args.context)
    benchmark.check_args(args)
    suite.validate(ROOT)
    import capture
    import torch
    from reference import metadata
    capture.sources()
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose one GPU")
    p = torch.cuda.get_device_properties(0)
    capture.check_mode("measure" if args.tier == "confirm" else "check",
                       p.name, (p.major, p.minor), p.multi_processor_count, str(p.uuid), args.uuid)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = dict(metadata(), flashinfer=capture.version("flashinfer-python"))
    directory = args.output / str(args.offset) / str(args.context) / args.workload
    directory.mkdir(parents=True)
    acquire(torch, args, device, directory)


if __name__ == "__main__":
    main()

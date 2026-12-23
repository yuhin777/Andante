"""Paired comparisons of request graphs, a phase barrier and segmented batch kernels."""

import argparse
import json
from pathlib import Path
import shutil

import benchmark
import prepared
import suite
from operator_input import LENGTHS, SHAPES

ROOT = Path(__file__).resolve().parent
ARMS = ("serial", "pipeline", "barrier", "batched")
MATCH = ("workload", "context", "rows", "seed", "contract", "weights_sha256", "inputs_sha256",
         "hidden_sha256", "ids_sha256", "maps_sha256", "output_sha256", "lse_sha256", "results_sha256")


def order(rep):
    # Rotate positions, then reverse every four repetitions.
    j = rep % len(ARMS)
    chosen = ARMS[j:] + ARMS[:j]
    return chosen if (rep // len(ARMS)) % 2 == 0 else chosen[::-1]


def barrier(requests):
    for item in requests:
        item.producer.replay()
    for item in requests:
        item.consumer.replay()


def confirm_identity(current, reference):
    if len(current) != len(reference) or not current:
        raise ValueError("Incorrect request count")
    for key in ("ids_sha256", "inputs_sha256", "seed"):
        if len({r[key] for r in current}) != len(current):
            raise ValueError(f"Duplicate {key}")
    for got, expected in zip(current, reference, strict=True):
        for key in MATCH:
            if got[key] != expected[key]:
                raise ValueError(f"Mismatch for {key} in request {expected['seed']}")


def trace_launch(torch, fn):
    """Audit actual CUDA launches outside all unmarked and marked measurements."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
        fn()
        torch.cuda.synchronize()
    names = [e.name for e in trace.events() if str(e.device_type).endswith("CUDA")]
    if not names:
        raise ValueError("Missing CUDA kernel trace")
    return names


def run_case(torch, requests, tier, device):
    import capture
    from batch import digest

    name = requests[0].record["workload"]
    if name == "csa":
        from batched_csa import BatchedCSA as Backend
    else:
        from batched_dsa import BatchedDSA as Backend

    cuda = torch.cuda
    n = len(requests)
    cuda.empty_cache()
    cuda.reset_peak_memory_stats()
    op = Backend([r.op for r in requests])
    steps = [op.index, op.mapping, op.attention]

    def verify_inputs():
        for req, tensors in zip(requests, op.inputs, strict=True):
            if digest(*tensors) != req.record["inputs_sha256"]:
                raise ValueError(f"Batched input mismatch at request {req.record['seed']}")

    def verify_results():
        results = op.canonical_results() if hasattr(op, "canonical_results") else op.results
        for req, tensors in zip(requests, results, strict=True):
            for i, (got, expected) in enumerate(zip(tensors, req.op.results, strict=True)):
                if got.shape != expected.shape or got.dtype != expected.dtype or not torch.equal(got, expected):
                    raise ValueError(f"Batched mismatch at request {req.record['seed']}, tensor {i}")
            if digest(*tensors) != req.record["results_sha256"]:
                raise ValueError("Batched result digest mismatch")

        if getattr(op, "flat", False):
            for got, req in zip(op.lse.split(1024), requests, strict=True):
                if not torch.equal(got, req.op.consumer.out_lse):
                    raise ValueError("FP8 consumer LSE mismatch")

    def poison():
        for tensors in op.results:
            for t in tensors:
                t.fill_(float("nan") if t.is_floating_point() else -2)
        if hasattr(op, "slots"):
            op.slots.fill_(-2)
        if hasattr(op, "lse"):
            op.lse.fill_(float("nan"))
        for key in ("counts", "lens"):
            t = getattr(op, key, None)
            if t is not None:
                t.zero_()

    verify_inputs()
    poison()
    _, scores = op.index(scored=True)
    score_checks = [digest(x) for x in scores.split(1024)]
    if score_checks != [req.record["validation"]["selected_score_bits_sha256"] for req in requests]:
        raise ValueError("Selected FP32 scores changed")
    for ids, req in zip(op.ids.split(1024), requests, strict=True):
        if digest(ids) != req.record["ids_sha256"]:
            raise ValueError("Scored index IDs changed")
    del scores
    poison()
    for step in steps:
        step()
    cuda.synchronize()
    verify_results()
    full, _ = capture.graph_for(torch, steps, False, False)
    marked, events = capture.graph_for(torch, steps, True, True)
    side = cuda.Stream()
    launches = dict(serial=lambda: prepared.submit(cuda, requests, None),
                    pipeline=lambda: prepared.submit(cuda, requests, side),
                    barrier=lambda: barrier(requests), batched=full.replay)
    start, stop = (cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    cuda.synchronize()
    for arm in ARMS:
        if arm == "batched":
            poison()
        else:
            for req in requests:
                req.clear_outputs()
        launches[arm]()
        cuda.synchronize()
        if arm == "batched":
            verify_results()
        else:
            for req in requests:
                req.verify()
        for _ in range(1 if tier == "check" else 10):
            launches[arm]()
        cuda.synchronize()

    # Direct uninstrumented paired intervals. Only the pipeline needs a
    # final cross-stream join. The post-timing probe uses a separate graph.
    repeats = benchmark.PROTOCOL[tier][0]
    result = dict(batch=n, rows=1024*n, arms=list(ARMS), pairs=repeats, samples=[],
                  before=capture.telemetry(device), backend=Backend.__name__)
    for i in range(repeats):
        for arm in order(i):
            start.record()
            launches[arm]()
            stop.record()
            stop.synchronize()
            us = benchmark.interval(start, stop)
            if tier == "confirm":
                result["samples"].append(dict(pair=i, arm=arm, unmarked_us=us))
    result["after"] = capture.telemetry(device)
    verify_results()
    result["probes"] = []
    poison()
    for i in range(repeats):
        marked.replay()
        cuda.synchronize()
        a, b, _, c = events
        row = dict(index_us=benchmark.interval(a, b), map_attention_us=benchmark.interval(b, c),
                   marked_us=benchmark.interval(a, c))
        if abs(row["index_us"] + row["map_attention_us"] - row["marked_us"]) > 0.5:
            raise ValueError("Non-additive batch stage probes")
        if tier == "confirm":
            result["probes"].append(row)
    verify_results()
    verify_inputs()
    for req in requests:
        req.verify()
    names = trace_launch(torch, full.replay)
    if not any("sm120_dsa_indexer::" in s for s in names):
        raise ValueError(f"Missing batched index dispatcher {names}")
    expected = {"ernie": "_sink_attention", "kimi": "_bf16_attention",
                "dots_bf": "_bf16_attention"}.get(name, "mla_prefill")
    if sum(expected in s for s in names) != 1:
        raise ValueError(f"Unexpected batched attention dispatcher {names}")
    verify_results()
    result["control_traces"] = {arm: trace_launch(torch, launches[arm]) for arm in ARMS[:-1]}
    for req in requests:
        req.verify()
    return dict(**result, verified=True, inputs_verified=True, peak_bytes=cuda.max_memory_allocated(),
                score_checks=score_checks, launch_trace=names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    stage = cmd.add_parser("stage")
    stage.add_argument("sglang", type=Path)
    stage.add_argument("directory", type=Path)
    pin = cmd.add_parser("pin")
    pin.add_argument("confirmed", type=Path)
    pin.add_argument("directory", type=Path)
    run = cmd.add_parser("run")
    run.add_argument("output", type=Path)
    run.add_argument("--workload", choices=("csa", *SHAPES), required=True)
    run.add_argument("--context", type=int, choices=LENGTHS, required=True)
    run.add_argument("--offset", type=int, default=100000)
    run.add_argument("--tier", choices=("check", "confirm"), default="check")
    run.add_argument("--uuid", required=True)
    run.add_argument("--reference", type=Path, help="Prior confirmed request fingerprints")
    args = parser.parse_args()
    if args.command == "stage":
        prepared.stage(args.sglang, args.directory)
        for name in ("batched.py", "batched_dsa.py", "batched_csa.py"):
            shutil.copy2(ROOT / name, args.directory / name)
        (args.directory / "manifest.json").write_text(json.dumps(suite.inventory(args.directory), indent=2) + "\n")
        print(suite.validate(args.directory))
        return
    if args.command == "pin":
        args.directory.mkdir(parents=True)
        total = 0
        for offset in benchmark.HOLDOUT:
            for length in LENGTHS:
                for name in ("csa", *SHAPES):
                    key = Path(str(offset)) / str(length) / name
                    data = json.loads((args.confirmed / key / "run.json").read_text())
                    if (data["schema"] != "sm120.prepared.v1" or data["tier"] != "confirm"
                            or data["boundary"] != "prepared_sparse" or data["context"] != length
                            or data["workload"] != name or data["seed_offset"] != offset
                            or data["counts"] != prepared.counts(length)
                            or len(data["requests"]) != data["counts"][-1]
                            or len(data["cases"]) != 2
                            or not all(c["verified"] and c["inputs_verified"] for c in data["cases"])):
                        raise ValueError(f"Unexpected reference case {key}")
                    records = [{k: r[k] for k in MATCH} for r in data["requests"]]
                    confirm_identity(records, records)
                    (args.directory / key).mkdir(parents=True)
                    benchmark.save(args.directory / key / "requests.json", records)
                    total += len(records)
        print(f"Pinned {total} prepared requests")
        return

    args.counts = prepared.counts(args.context)
    benchmark.check_args(args)
    if args.tier == "confirm" and args.reference is None:
        raise ValueError("Confirmation requires matched request fingerprints")
    bundle = suite.validate(ROOT)
    import torch
    import capture
    from reference import metadata
    suite.check_board(args.uuid)
    capture.sources()
    torch.backends.cuda.matmul.allow_tf32 = False
    device = dict(metadata(), flashinfer=capture.version("flashinfer-python"))
    name = args.workload
    key = Path(str(args.offset)) / str(args.context) / name
    out = args.output / key
    out.mkdir(parents=True)
    base = (713 if name == "csa" else 20261210) + args.offset
    pool = [prepared.Request(torch, name, args.context, base + 97*i, False)
            for i in range(args.counts[-1])]
    records = [r.record for r in pool]
    expected = json.loads((args.reference/key/"requests.json").read_text()) if args.reference else records
    confirm_identity(records, expected)
    cases = []
    for count in args.counts:
        result = run_case(torch, pool[:count], args.tier, device)
        benchmark.save(out / f"b{count}.json", result)
        cases.append(result)
        print(f"Verified {name} {args.context} B={count} on {device['uuid']}", flush=True)
    benchmark.save(out / "run.json", dict(schema="sm120.native_batched.v1", boundary="prepared_sparse",
                   source_hashes=json.loads((ROOT/"manifest.json").read_text()), bundle=bundle, device=device,
                   tier=args.tier, workload=name, seed_offset=args.offset, context=args.context, rows=1024,
                   counts=args.counts, requests=records, cases=cases))


if __name__ == "__main__":
    main()

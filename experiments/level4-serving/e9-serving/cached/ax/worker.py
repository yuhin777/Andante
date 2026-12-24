"""Run one stage of the A.X-K2 kit. Use run.sh to isolate GPU graph pools."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "bundle"


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def device(plan):
    import torch
    import triton
    import suite

    suite.validate(BUNDLE)
    suite.check_board(os.environ["EXPECTED_UUID"])
    props = torch.cuda.get_device_properties(0)
    uuid = "GPU-" + str(props.uuid).removeprefix("GPU-")
    return dict(board="5090", plan=plan, name=props.name, uuid=uuid, sms=props.multi_processor_count,
                torch=torch.__version__, triton=triton.__version__, cuda=torch.version.cuda,
                manifest=sha256((ROOT / "inputs.sha256").read_bytes()).hexdigest())


def common(meta, out):
    import torch
    import ax_common as ax
    import ax_fp8

    with (torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()),
          (out / "common.jsonl").open("x") as log):
        for seed in (1222, 1223, 1224):
            torch.manual_seed(seed)
            # Keep the original draw order. The B=2 probe follows the original ladder.
            for batch in (1, 4, 8, 2):
                tokens = 1024 * batch
                row = dict(seed=seed, b=batch, tokens=tokens, device=meta)
                for name, builder in (("prep", ax.prep), ("finish", ax.finish),
                                      ("dense", ax.dense), ("endpoint", ax.endpoints)):
                    row[name] = ax.time_one(lambda fn=builder, n=tokens: fn(n))
                row["moe"] = ax_fp8.timed_experts(tokens, row)
                for tag in ("dense", "moe"):
                    row[f"common_{tag}_us"] = sum(row[k]["median_us"] for k in ("prep", "finish", tag))
                row["endpoint_us"] = row["endpoint"]["median_us"]
                print(json.dumps(row, allow_nan=False), file=log, flush=True)


def conversion_batch(pool):
    """Time one conversion graph for the full batch. Verify bytes outside timing."""
    import torch
    import benchmark
    import capture
    import convert

    writes, checks, payloads = zip(*(convert.conversion(torch, req.op) for req in pool))
    graph, _ = capture.graph_for(torch, writes, False, False)
    for write in writes:
        write.poison()
    graph.replay()
    torch.cuda.synchronize()
    for check in checks:
        check()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(21):
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(benchmark.interval(start, stop))
    for check in checks:
        check()
    return dict(samples_us=samples, median_us=median(samples), verified=True,
                query_bytes=sum(p["query_bytes"] for p in payloads),
                append_bytes=sum(p["append_bytes"] for p in payloads))


def save_ids(path, ids, length, digest):
    """Encode ordered token IDs as row-wise unsigned deltas after all timing."""
    if ids.dtype.str != "<i4" or ids.shape != (1024, 2048) or sha256(ids.tobytes()).hexdigest() != digest:
        raise ValueError(f"Invalid shortlist for {path}")
    if (ids[:, 0] < 0).any() or (ids[:, -1] >= np.arange(length - 1023, length + 1)).any():
        raise ValueError(f"Noncausal shortlist for {path}")
    delta = ids.copy()
    delta[:, 1:] = ids[:, 1:] - ids[:, :-1]
    if (delta[:, 1:] <= 0).any():
        raise ValueError(f"Unsorted or duplicate IDs for {path}")
    delta = delta.astype("<u2" if int(delta.max()) < 65536 else "<u4")
    if not np.array_equal(delta.cumsum(axis=1, dtype=np.int32), ids):
        raise ValueError(f"Shortlist did not round-trip for {path}")
    with path.open("xb") as stream:
        np.savez_compressed(stream, delta=delta)


def native(meta, out, length, offset):
    import torch
    import batched
    import capture
    import prepared
    from reference import metadata

    capture.sources()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = metadata()
    if meta["uuid"] != dev["uuid"]:
        raise ValueError("Different CUDA and NVML devices")
    key = f"{length}-{offset}"
    expected = json.loads((ROOT / "refs" / f"{key}.json").read_bytes())
    pool = [prepared.Request(torch, "ax", length, 20261210 + offset + 97 * i, False) for i in range(8)]
    records = [req.record for req in pool]
    batched.confirm_identity(records, expected)
    diff = [[k for k in batched.MATCH if row[k] != ref[k]] for row, ref in zip(records, expected, strict=True)]
    save(out / f"inputs-{key}.json", dict(requests=records, device=dev, diff=diff, board=meta["board"]))

    # Preserve the isolated mapping and attention calibration separately from policy selection.
    first = pool[0]
    steps = [first.op.index, first.op.mapping, first.op.attention]
    first.marked, first.events = capture.graph_for(torch, steps, True, True)
    save(out / f"solo-{key}.json", prepared.run_case(torch.cuda, [first], "confirm", dev))
    for batch in (1, 2, 4, 8):
        subset = pool[:batch]
        result = batched.run_case(torch, subset, "confirm", dev)
        if not (result["verified"] and result["inputs_verified"] and result["pairs"] == 21
                and tuple(result["arms"]) == batched.ARMS):
            raise ValueError(f"Incomplete capture for {key}, B={batch}")
        result.update(conversion=conversion_batch(subset), n=length, offset=offset,
                      device=meta, reference_equal=not any(diff[:batch]))
        save(out / f"native-{length}-{batch}-{offset}.json", result)
    for i, req in enumerate(pool):
        req.verify()
        ids = req.op.results[0].detach().contiguous().cpu().numpy()
        save_ids(out / f"ids-{key}-{i}.npz", ids, length, req.record["ids_sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("plan", choices=("common", "native"))
    cli.add_argument("output", type=Path)
    cli.add_argument("task", choices=("identity", "measure"))
    cli.add_argument("shape", type=int, nargs="*")
    args = cli.parse_args()
    if not __debug__:
        cli.error("Keep Python assertions enabled for the GPU checks")
    if len(args.shape) != (2 if args.plan == "native" and args.task == "measure" else 0):
        cli.error("Only Native measurement takes the length and offset")

    sys.path.insert(0, str(BUNDLE))
    meta = device(args.plan)
    identity = args.output / "device.json"
    if args.task == "identity":
        save(identity, meta)
    elif meta != json.loads(identity.read_bytes()):
        raise ValueError("The GPU, runtime or kit changed during collection")
    elif args.plan == "common":
        common(meta, args.output)
    else:
        native(meta, args.output, *args.shape)

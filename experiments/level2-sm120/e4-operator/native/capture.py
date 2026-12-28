"""Replay five prepared single-layer SM120 fixtures and export validated IDs."""

import argparse
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import statistics
import subprocess

PROFILES = ("csa", "glm", "ernie", "kimi", "mistral")
LENGTHS = (131072, 262144, 524288)
ROWS = 1024


def check_mode(mode, name, capability, sms, uuid, expected_uuid):
    if capability != (12, 0) or name not in {"NVIDIA GeForce RTX 5080", "NVIDIA GeForce RTX 5090"}:
        raise ValueError("Select a supported physical SM120 device")
    if mode == "measure":
        if (name != "NVIDIA GeForce RTX 5090" or sms != 170 or not expected_uuid
                or uuid.removeprefix("GPU-") != expected_uuid.removeprefix("GPU-")):
            raise ValueError("Measurement needs the explicitly selected 170-SM RTX 5090 UUID")


def sources():
    root = Path(__file__).resolve().parent
    records = json.loads((root / "sources.json").read_text())
    if {p.name for p in root.glob("*.py")} != set(records):
        raise ValueError("Unexpected source file list")
    for name, digest in records.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed after staging: {name}")
    return records


def save_ids(dest, name, values):
    raw = values.cpu().contiguous().numpy().astype("<i4", copy=False).tobytes()
    path = dest / (name + ".i32")
    with path.open("xb") as f:
        f.write(raw)
    return dict(file=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                dtype="<i4", shape=list(values.shape))


def csa_request(torch, length, seed):
    from batch import Batch, digest
    from flashinfer.mla import SparseMLASm120Wrapper
    case = Batch(1, length, seed, rows=ROWS, compact=True)
    validation = case.validate()[0]
    query, weights = case.prepare()

    def index():
        case.select(weights)

    # The batch API discards LSE. Request it directly from the same packed
    # consumer and require that the BF16 output matches the batch API exactly.
    runner = SparseMLASm120Wrapper(max_num_tokens=ROWS, max_num_heads=64,
                                  device=query.device, backend="sparse")
    lse = torch.empty((ROWS, 64), device="cuda", dtype=torch.float32)

    def attention():
        runner.run(query, case.pools[0], case.local, case.out, 512**-.5,
                   topk_length=case.lens, attn_sink=case.prep.sink,
                   extra_kv_cache=case.pools[1], extra_indices=case.extra,
                   extra_topk_length=case.counts, out_lse=lse, lse_scale=1.)

    scores = torch.empty_like(case.ids, dtype=torch.float32)
    case.select(weights, scores)
    if (scores == 0).any() or not scores.isfinite().all():
        raise ValueError("Expected nonzero finite winners in the fixed CSA fixture")
    validation["selected_score_bits_sha256"] = digest(scores)
    index()
    case.count_and_map()
    attention()
    if digest(case.ids) != validation["ids_sha256"] or digest(case.out) != validation["output_sha256"]:
        raise ValueError("CSA prepared replay differs from the validated full graph")
    maps = dict(local=case.local, compressed=case.extra, table_local=case.tables[0],
                table_compressed=case.tables[1])
    local, compressed = [pool[0].to(query.device) for pool in case.history]
    positions = torch.arange(case.first - case.main_start + 1 - 128,
                             case.first - case.main_start + 1, device=query.device)
    expected = torch.empty_like(lse)
    for first in range(0, ROWS, 16):
        rows = slice(first, first + 16)
        window = positions[None, :] + torch.arange(first, first + 16, device=query.device)[:, None]
        keys = torch.cat((local[window], compressed[case.ids[rows].long()]), 1)
        logits = (query[rows, 0].float() @ keys.float().transpose(1, 2)) * 512**-.5
        logits = torch.cat((logits, case.prep.sink[None, :, None].expand(16, -1, -1)), 2)
        expected[rows] = torch.logsumexp(logits, 2) / math.log(2)
    validation["lse"] = dict(base=2, sink_included=True, max_abs=float((lse - expected).abs().max()),
                             rms=float((lse - expected).square().mean().sqrt()))
    print("CSA LSE", validation["lse"], flush=True)
    torch.testing.assert_close(lse, expected, rtol=0, atol=1e-5)
    validation["lse"]["atol"] = 1e-5
    validation["backend"] = "FlashInfer SparseMLASm120Wrapper, DSV4 FP8, base-2 LSE"
    return index, case.count_and_map, attention, case.ids, case.out, maps, lse, validation


def verify_dsa(torch, dsa, c, length, q, qs, key, ks, weights, scores, ids,
               mq, mapped, kv, sink, consumer, output):
    # The E01 bounded dyadic operands allow independent FP32 products and sums.
    # Reconstruct all causal scores, then apply a stable descending-ID cutoff.
    keys = torch.cat([dsa.unpack(key[i:i+8192], ks[i:i+8192], True)
                      for i in range(0, len(key), 8192)])
    queries = dsa.unpack(q, qs, True)
    columns = torch.arange(len(key), device="cuda")
    visible = torch.arange(length - ROWS + 1, length + 1, device="cuda")
    eligible = (visible - c.local) // c.ratio
    for first in range(0, ROWS, 8):
        rows = slice(first, first + 8)
        dots = (queries[rows].flatten(0, 1) @ keys.T).view(8, c.index_heads, -1)
        dense = (dots.relu_() * weights[rows, :, None]).sum(1)
        dense.masked_fill_(columns[None, :] >= eligible[rows, None], -torch.inf)
        threshold = dense.topk(c.k, sorted=False).values.amin(1, keepdim=True)
        above, tied = dense > threshold, dense == threshold
        excess = above.sum(1, keepdim=True) + tied.sum(1, keepdim=True) - c.k
        selected = above | (tied & (tied.cumsum(1) > excess))
        expected = selected.nonzero()[:, 1].reshape(8, c.k)
        torch.testing.assert_close(ids[rows].long(), expected, rtol=0, atol=0)
        bits = dense.gather(1, expected).view(torch.int32)
        torch.testing.assert_close(scores[rows].view(torch.int32), bits, rtol=0, atol=0)
    # All evaluated lengths have at least k eligible candidates on every row.
    support = (ids.long()[:, :, None] * c.ratio
               + torch.arange(c.ratio, device="cuda")).flatten(1)
    if mapped is not ids:
        pos = eligible[:, None] * c.ratio
        extra = pos + torch.arange(mapped.shape[1] - support.shape[1], device="cuda")
        support = torch.cat((support, extra.masked_fill(extra >= visible[:, None], -1)), 1)
        torch.testing.assert_close(mapped.long(), support, rtol=0, atol=0)
    atol, rtol = (.0015, .015) if consumer is None else (consumer.atol, consumer.rtol)
    maximum = 0.
    for first in range(0, ROWS, 8):
        rows = slice(first, first + 8)
        tokens = support[rows]
        valid = tokens >= 0
        physical = tokens.clamp_min(0).flatten()
        data = kv[physical].float() if consumer is None else consumer.unpack(physical)
        data = data.view(8, tokens.shape[1], -1)
        logits = (mq[rows].float() @ data.transpose(1, 2)) * c.scale
        logits.masked_fill_(~valid[:, None, :], -torch.inf)
        if c.local:
            logits = torch.cat((logits, sink[None, :, None].expand(8, -1, -1)), 2)
        ref = logits.softmax(2)[:, :, :tokens.shape[1]] @ data[:, :, :512]
        torch.testing.assert_close(output[rows].float(), ref, atol=atol, rtol=rtol)
        maximum = max(maximum, float((output[rows].float() - ref).abs().max()))
    return dict(rows=ROWS, ids_exact=True, scores_exact=True, mapped_support_exact=True,
                attention_heads=c.heads, max_abs=maximum, atol=atol, rtol=rtol)


def dsa_request(torch, workload, length, seed):
    import dsa
    from dsa_native import NativeFP8Consumer
    from dsa_sglang import SGLangBF16Consumer
    from flashinfer.dsa_indexer import dsa_indexer_det_topk

    if workload == "mistral":
        # The shared 656 B/token native FP8 path uses the Mistral full-layer geometry.
        c = replace(dsa.CONTRACTS["kimi"], model="mistralai/Mistral-Large-4-1T-A52B",
                    revision="9bc535781e2938f0cc827614ba863070ccf44591", heads=64, scale=128**-.5)
    else:
        c = dsa.CONTRACTS["glm_mxfp4" if workload == "glm" else workload]
    torch.manual_seed(seed)
    count = length // c.ratio
    if workload == "ernie":
        q, qs = dsa.index_inputs((ROWS, c.index_heads), True)
        key, ks = dsa.index_inputs((count,), True)
    else:
        q, qs, _ = dsa.paired_index_inputs((ROWS, c.index_heads), True, seed + 1)
        key, ks, _ = dsa.paired_index_inputs((count,), True, seed + 2)
    weights = torch.randint(-16, 17, (ROWS, c.index_heads), device="cuda").float() / 64
    ids = torch.empty((ROWS, c.k), device="cuda", dtype=torch.int32)
    width = 2176 if workload in ("glm", "ernie") else c.k
    mapped = ids if width == c.k else ids.new_empty((ROWS, width))
    mq = torch.empty((ROWS, c.heads, 512 + c.rope), device="cuda", dtype=torch.bfloat16).normal_(std=.6)
    kv = mq.new_empty((length, 512 + c.rope)).normal_(std=.6)
    sink = torch.empty(c.heads, device="cuda").uniform_(3, 7)
    output = mq.new_empty((ROWS, c.heads, 512))
    consumer = None
    if workload in ("glm", "mistral"):
        consumer = NativeFP8Consumer(c, mq, kv, mapped, output)
        kv = None
    if workload == "kimi":
        SGLangBF16Consumer.requested_heads = 32
        consumer = SGLangBF16Consumer(c, mq, kv, ids, output)

    cuq, cuk = ids.new_tensor([0, ROWS]), ids.new_tensor([0, count])
    offset = torch.tensor([length - ROWS - c.local], device="cuda", dtype=torch.int64)

    def index(with_scores=False):
        return dsa_indexer_det_topk(q, key, weights, cuq, cuk, top_k=c.k, ratio=c.ratio,
                                    q_causal_offsets=offset, max_seqlen_k=count, indices=ids,
                                    k_scale=ks, q_scale=qs, backend="sm120", return_scores=with_scores)

    def mapping():
        dsa.map_ids_kernel[(ROWS, width // 128)](
            ids, mapped, length, ROWS, c.k, c.ratio, c.local, width, 128)

    def attention():
        if consumer is None:
            dsa.sparse_mla_kernel[(ROWS, c.heads // 16)](
                mq, kv, mapped, sink, output, c.heads, c.rope, width, c.scale,
                True, 16, 32, num_warps=4, num_stages=1)
        else:
            consumer.launch()

    scored, scores = index(True)
    frozen = scored.clone()
    ids.fill_(-2)
    index()
    torch.testing.assert_close(ids, frozen, rtol=0, atol=0)
    if mapped is not ids:
        mapping()
    attention()
    validation = verify_dsa(torch, dsa, c, length, q, qs, key, ks, weights, scores, ids,
                            mq, mapped, kv, sink, consumer, output)
    from batch import digest
    validation["selected_score_bits_sha256"] = digest(scores)
    validation["backend"] = consumer.backend if consumer else "E01 Triton sparse MLA with sink"
    if workload == "mistral":
        validation["backend"] += " (Mistral matched MXFP4 inputs)"
    maps = {} if mapped is ids else {"mapped": mapped}
    return index, mapping if maps else None, attention, ids, output, maps, None, validation


def telemetry(device):
    fields = ["timestamp", "uuid", "driver_version", "clocks.sm", "clocks.mem",
              "temperature.gpu", "power.draw", "power.limit", "utilization.gpu"]
    values = subprocess.check_output([
        "nvidia-smi", "--id=GPU-" + device["uuid"].removeprefix("GPU-"),
        "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits",
    ], text=True).strip()
    return dict(zip(fields, map(str.strip, values.split(",")), strict=True))


def measure(torch, graph, stages, events):
    # The complete graph is independently measured without inserted markers.
    marked = bool(events)
    if not marked:
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for event in events:
            event.record()
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    samples = {stage: [] for stage in stages}
    for _ in range(21):
        if not marked:
            events[0].record()
        graph.replay()
        if not marked:
            events[-1].record()
        events[-1].synchronize()
        for i, stage in enumerate(stages):
            samples[stage].append(1000 * events[i].elapsed_time(events[i + 1]))
    return {name: dict(samples_us=values, median_us=statistics.median(values))
            for name, values in samples.items()}


def graph_for(torch, stages, marked, timing):
    graph = torch.cuda.CUDAGraph()
    events = ([torch.cuda.Event(enable_timing=timing, external=True)
               for _ in range(len(stages) + 1)] if marked else [])
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        if marked:
            events[0].record()
        for i, stage in enumerate(stages):
            stage()
            if marked:
                events[i + 1].record()
    return graph, events


def run(torch, workload, length, dest, device, hashes, mode):
    from batch import digest
    if workload == "csa":
        seed = 713
        result = csa_request(torch, length, seed)
    else:
        seed = 20261210
        result = dsa_request(torch, workload, length, seed)
    index, mapping, attention, ids, output, maps, lse, validation = result
    outputs = [ids, *maps.values(), output] + ([] if lse is None else [lse])
    reference = digest(*outputs)
    stages = {"index": index}
    if mapping:
        stages["map"] = mapping
    stages["attention"] = attention
    timing = mode == "measure"
    record = dict(workload=workload, context=length, rows=ROWS, topk=ids.shape[-1],
                  seed=seed, mode=mode, device=device, stages=list(stages),
                  inputs="prepared", batch=1, validation=validation, source_hashes=hashes,
                  replay_exact=True, output_sha256=digest(output))
    for marked in (False, True):
        graph, events = graph_for(torch, stages.values(), marked, timing)
        ids.fill_(-2)
        for name, values in maps.items():
            if not name.startswith("table"):
                values.fill_(-2)
        if lse is not None:
            lse.fill_(float("nan"))
        output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        if digest(*outputs) != reference:
            raise ValueError("Graph replay differs from validated eager output")
        if timing:
            before = telemetry(device)
            samples = measure(torch, graph, list(stages) if marked else ["total"], events)
            record["marked" if marked else "unmarked"] = dict(
                warmup=10, measurements=samples, before=before, after=telemetry(device))
            if digest(*outputs) != reference:
                raise ValueError("Timed graph replay differs from validated eager output")
    dest.mkdir(parents=True, exist_ok=True)
    if lse is not None:
        raw = lse.cpu().numpy().astype("<f4", copy=False).tobytes()
        with (dest / "csa-lse.f32").open("xb") as f:
            f.write(raw)
        record["lse"] = dict(file="csa-lse.f32", sha256=hashlib.sha256(raw).hexdigest(),
                             dtype="<f4", shape=list(lse.shape), base=2)
    record["ids"] = save_ids(dest, workload, ids)
    record["mappings"] = {key: save_ids(dest, f"{workload}-{key}", values)
                          for key, values in maps.items()}
    with (dest / (workload + ".json")).open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
    print(workload, length, "passed", record["ids"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--mode", choices=["check", "measure"], default="check")
    cli.add_argument("--uuid", help="Required physical RTX 5090 UUID for measurement")
    cli.add_argument("--workload", choices=PROFILES, nargs="+", default=PROFILES)
    cli.add_argument("--context", choices=LENGTHS, type=int, nargs="+", default=[LENGTHS[0]])
    args = cli.parse_args()
    if not __debug__:
        raise ValueError("The baseline requires Python assertions")
    hashes = sources()
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one device")
    p = torch.cuda.get_device_properties(0)
    check_mode(args.mode, p.name, (p.major, p.minor), p.multi_processor_count, str(p.uuid), args.uuid)
    torch.backends.cuda.matmul.allow_tf32 = False
    from reference import metadata
    device = metadata()
    device.update(name=p.name, capability=device["sm"], flashinfer=version("flashinfer-python"))
    print(device, flush=True)
    for length in args.context:
        for workload in args.workload:
            print("Checking", workload, length, flush=True)
            run(torch, workload, length, args.output / str(length), device, hashes, args.mode)


if __name__ == "__main__":
    main()

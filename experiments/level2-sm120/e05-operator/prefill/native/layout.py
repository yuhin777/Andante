"""Check PR56 canonical MXFP4 append and native readback against staged fixtures."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def operands(torch, name, length, seed, rows):
    from batch import Batch
    import dsa

    if name == "csa":
        case = Batch(1, length, seed, rows=rows, compact=True)
        _, weights = case.prepare()
        return case.q_index, case.qs, weights, case.k, case.ks, 4, 0

    # Mistral and Kimi share the prepared MXFP4 index geometry and RNG draws.
    profile = {"glm": "glm_mxfp4", "mistral": "kimi"}.get(name, name)
    c = dsa.CONTRACTS[profile]
    torch.manual_seed(seed)
    qshape, kshape = (rows, c.index_heads), (length // c.ratio,)
    if name == "ernie":
        q, qs = dsa.index_inputs(qshape, True)
        k, ks = dsa.index_inputs(kshape, True)
    else:
        q, qs, _ = dsa.paired_index_inputs(qshape, True, seed + 1)
        k, ks, _ = dsa.paired_index_inputs(kshape, True, seed + 2)
    w = torch.randint(-16, 17, qshape, device="cuda").float() / 64
    return q, qs.view(torch.uint8), w, k, ks.view(torch.uint8), c.ratio, c.local


def queries(torch, q, scales, weights):
    # Write whole 128-byte lines. Decode separately by byte offsets.
    lines = torch.cat((q.reshape(-1, 8, 128),
                       torch.cat((scales.reshape(-1, 64),
                                  weights.view(torch.uint8).reshape(-1, 64)), 1)[:, None]), 1)
    assert lines.data_ptr() % 128 == 0
    blocks = lines.view(-1, 1152)
    return (blocks[:, :1024].reshape(q.shape).contiguous(),
            blocks[:, 1024:1088].contiguous().view(torch.int32).reshape(weights.shape),
            blocks[:, 1088:].contiguous().view(torch.float32).reshape(weights.shape))


def keys(torch, k, scales, history, mapped):
    count = len(k)
    groups = (count + 15) // 16
    pool = k.new_full((groups, 1088), 255)
    assert pool.data_ptr() % 32 == 0
    table = None
    if mapped:
        # Reverse all live blocks. Pad to 64-byte fetches with ignored 0xffffffff.
        table = torch.full(((groups + 15) // 16 * 16,), -1, device=k.device, dtype=torch.int32)
        table[:groups] = torch.arange(groups - 1, -1, -1, device=k.device)
        assert table.data_ptr() % 64 == 0
    values = pool[:, :1024].view(groups, 16, 64)
    exponents = pool[:, 1024:].view(groups, 16, 4)

    def write(first, end):
        ids = torch.arange(first, end, device=k.device)
        block, lane = ids // 16, ids % 16
        if mapped:
            block = table[block].long()
        values[block, lane] = k[first:end]
        exponents[block, lane] = scales[first:end]

    write(0, history)
    write(history, count)
    logical = pool if not mapped else pool.index_select(0, table[:groups].long())
    data = logical[:, :1024].reshape(-1, 64)
    exp = logical[:, 1024:].reshape(-1, 4)
    assert (data[count:] == 255).all() and (exp[count:] == 255).all()
    assert torch.equal(data[:count], k) and torch.equal(exp[:count], scales)
    return data[:count], exp[:count].view(torch.int32).flatten()


def check(torch, baseline):
    from batch import digest
    from flashinfer.dsa_indexer import dsa_indexer_det_topk

    name, length, rows = (baseline[k] for k in ("workload", "context", "rows"))
    q, qs, w, k, ks, ratio, local = operands(torch, name, length, baseline["seed"], rows)
    qs, ks = qs.reshape(*w.shape, 4), ks.reshape(len(k), 4)
    q2, qs2, w2 = queries(torch, q, qs, w)
    assert digest(q, qs, w) == digest(q2, qs2, w2)
    history = (length - rows) // ratio
    cuq = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    cuk = torch.tensor([0, len(k)], device="cuda", dtype=torch.int32)
    offset = torch.tensor([length - rows - local], device="cuda", dtype=torch.int64)
    for mapped in (False, True):
        # Extend a 15-key old block, cross a full block and leave 13 poisoned lanes.
        keys(torch, k[:35], ks[:35], 15, mapped)
        k2, ks2 = keys(torch, k, ks, history, mapped)
        ids, scores = dsa_indexer_det_topk(
            q2, k2, w2, cuq, cuk, top_k=baseline["topk"], ratio=ratio,
            q_causal_offsets=offset, max_seqlen_k=len(k), k_scale=ks2, q_scale=qs2,
            backend="sm120", return_scores=True)
        assert digest(ids) == baseline["ids"]["sha256"]
        assert digest(scores) == baseline["validation"]["selected_score_bits_sha256"]
    return dict(workload=name, context=length, rows=rows, history_keys=history,
                appended_keys=len(k) - history, history_bytes=68 * history,
                append_bytes=68 * (len(k) - history), query_bytes=72 * w.numel(),
                history_map_bytes=4 * (history // 16), append_map_bytes=4 * ((len(k) - history) // 16),
                ids_sha256=digest(ids), scores_sha256=digest(scores))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--package", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if not __debug__ or sys.byteorder != "little":
        raise RuntimeError("Use little-endian Python with assertions enabled")
    sys.path.insert(0, str(args.package.resolve()))
    import capture
    hashes = capture.sources()
    import torch
    from reference import metadata
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5080"
    torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(device=metadata(), source_hashes=hashes,
                  layout_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  layouts=["contiguous", "reverse_mapped"], partial=dict(history=15, count=35), cases=[])
    for length in capture.LENGTHS:
        for name in capture.PROFILES:
            path = args.reference / str(length) / (name + ".json")
            base = json.loads(path.read_text())
            assert (base["workload"], base["context"], base["rows"]) == (name, length, capture.ROWS)
            assert base["source_hashes"] == hashes and base["replay_exact"]
            record = check(torch, base)
            result["cases"].append(record)
            print(name, length, "passed", flush=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()

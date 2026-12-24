"""Collect chronological, disaggregated Lite measurements with a streamed real prefix."""

import argparse
import gc
import gzip
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from selector_trace import reduce_tile, reducer

import lite_ops as ops
from layer import BATCHES, SHAPES, Layer, digest, policies, timer
from lite_model import Q
from lite_ops import U8, bf, gpu
from tokens import FULL_BANK, INDEX, REVISION, sha

# SHA-256 LFS object IDs for the pinned checkpoint. Only tensors are loaded.
SHARDS = [
    "2048051a2ad22c7befb54922215f3d1d3246f52c341fdc9caaefe949a3297561",
    "e99df54e3bdb9c83c900ee8df426908896d0b25af2db780ac84ff09a50f5637d",
    "6755ebf04c196bfbede4bf0a0c20baa3718a22c02583dd0ecf67190325a102fe",
    "ccd4f9f05ff9a0a4490f7f42038c7716466da5450cea32fdcf8707fd2b6a7067",
    "7bf283fe6c6f688483e151a90f9fe1ac4aacc50da1cfcf745707416b69aace03",
    "cdddedf0c1451aea40049783f9ccd40099b72e0832cd5cac353836c2c13de4fb",
    "f12569e62903c281b9174622e93d69543c8c33c316bf461ef8964f2fa659ad6c",
    "6dfdf041afdb5e8bd7d33c330e3f86434387d096ede08294d714e5fc1ec06686",
]


def inputs(a):
    weights = a.weights
    assert sha(weights / "tokens.bin") == FULL_BANK
    assert sha(weights / "model.safetensors.index.json") == INDEX
    original = {f"model-{i:05}-of-00008.safetensors": h for i, h in enumerate(SHARDS, 1)}
    for name, h in original.items():
        if sha(weights / name) != h:
            raise ValueError(f"Checkpoint digest mismatch for {name}")
    (a.output / "verified.json").write_text(json.dumps(original, indent=2))
    flat = torch.from_numpy(np.fromfile(weights / "tokens.bin", dtype="<i4").reshape(8, 131072)).long()
    assert flat.min() >= 0 and flat.max() < 102400
    return torch.cat((torch.full((8, 1), 100000, dtype=torch.long), flat), 1).cuda()


@contextmanager
def group(m, left, right):
    save = m.kv, m.k, m.ks
    try:
        m.kv, m.k, m.ks = [x[:, left:right] for x in save]
        yield
    finally:
        m.kv, m.k, m.ks = save


def advance(m, x, end):
    # The history pass is untimed. Restore this suffix's group-of-four K and KV
    # before advancing to the next chunk or decoder layer.
    for first in range(0, len(x), 4):
        sub = x[first : first + 4]
        b = len(sub)
        with group(m, first, first + b):
            flat = sub.view(-1, 2048)
            pack = m.prepare(0, flat, b, end)
            m.sparse(pack, b, end, selector=3 if end > 65536 else 0)
            flat.copy_(m.ffn(m.project(flat, pack[-1])))


def save_ids(file, data):
    # Deltas can exceed 65535 at 128 Ki. Avoid any narrowing there.
    delta = np.diff(data, axis=1, prepend=np.zeros((Q, 1), dtype=np.int32))
    assert delta.min() >= 0
    delta = delta.astype("<u4" if delta.max() > 65535 else "<u2")
    assert np.array_equal(delta.cumsum(axis=1, dtype=np.int32), data)
    with ZipFile(file, "x", compression=ZIP_DEFLATED, compresslevel=1) as z, z.open("delta.npy", "w") as f:
        np.save(f, delta, allow_pickle=False)
    return {"file": file.name, "sha256": sha(file), "dtype": delta.dtype.str}


def displacement(m, fn, reps):
    g = ops.capture(fn)
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for begin, end in pairs:
        m.flush.add_(1)
        begin.record()
        g.replay()
        end.record()
    torch.cuda.synchronize()
    g.reset()
    values = [round(begin.elapsed_time(end) * 1000, 4) for begin, end in pairs]
    assert min(values) > 0
    return values


def emit(stream, row):
    print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream, flush=True)


def benchmark(a, m, x, n, b, files, pool):
    # One shape allocates dozens of private graph pools. Retire the prior
    # shape before the next capture, outside any timed region.
    gc.collect()
    torch.cuda.empty_cache()
    j = m.j
    pack = m.prepare(0, x, b, n)
    q, qs, k, ks, w, mq, kv, y = pack
    ids = m.ids[:b]
    m.sparse(pack, b, n)
    refids = ids.clone()
    refout = y.clone()
    checks = m.check(pack, b, n)
    expected = digest(ids)
    # These maps are paired with the activation of this specific batch and layer.
    data = ids.cpu().numpy()
    maps = []
    for req, tokens in enumerate(data):
        rec = {
            "request": req,
            "ids_sha256": hashlib.sha256(tokens.tobytes()).hexdigest(),
            "first": int(tokens[0, 0]),
            "last": int(tokens[-1, -1]),
            "max_id": int(tokens[:, -1].max()),
        }
        name = f"ids-{n}-{b}-{j}-{req}.npz"
        rec.update(save_ids(a.output / name, tokens))
        maps.append(rec)
    # Request zero also supplies the V7 selector replay and score-order check.
    scores = m.scr[: Q * n].view(Q, n).cpu().numpy()
    pending = [
        pool.submit(
            reduce_tile, scores[i : i + 8], data[0, i : i + 8], n - Q + i + 8, heads=32, continuous=True
        )
        for i in range(0, Q, 8)
    ]

    def bench(fn):
        return timer(fn, a.reps, a.warm)

    def pad():
        ops.pad(q, qs, k[:, n - Q : n], ks[:, n - Q : n], w, m.buf, m.tail, m.stride)

    def grid():
        ops.main_attn(mq[:1], kv[:1], ids[:1], m.mapped[:1], y[:1])

    def index(mode):
        ops.index(q, qs, k, ks, w, m.scr, ids, n, m.stride, mode=mode)

    def main_batch():
        ops.main_attn(mq, kv, ids, m.mapped[:b], y)

    # Time split kernels and preserve the combined schedules independently.
    split = {"score": bench(lambda: index(2))}
    for name, mode in [("legacy", 1), ("stream", 4)] if n <= 65536 else [("stream", 4), ("bucket", 6)]:
        split[name + "_topk"] = bench(lambda mode=mode: index(mode))
        assert torch.equal(ids, refids)
    split["main_batch"] = bench(main_batch)
    assert torch.equal(y, refout)
    native = {}
    candidates = policies(b, n)
    offset = (j + b) % len(candidates)
    order = candidates[offset:] + candidates[:offset]
    for label, policy, selector in order:
        ids.fill_(-1)
        y.fill_(float("nan"))
        native[label] = bench(lambda mode=policy, algo=selector: m.sparse(pack, b, n, mode, algo))
        assert torch.equal(ids, refids) and torch.equal(y, refout), label
    padding = bench(pad)
    attention = bench(grid)
    displaced = displacement(m, grid, a.reps)
    assert torch.equal(y, refout)
    # Verify the graph decomposition directly on the same resident data.
    residual = m.project(x, y)
    nxt = m.ffn(residual)
    assert nxt.isfinite().all()
    fixed = {
        "prepare": bench(lambda: m.prepare(0, x, b, n)),
        "finish": bench(lambda: m.project(x, y)),
        "ffn": bench(lambda: m.ffn(residual)),
    }

    def common():
        m.prepare(0, x, b, n)
        return m.ffn(m.project(x, y))

    def whole():
        local = m.prepare(0, x, b, n)
        m.sparse(local, b, n, "batch", selector=3 if n > 65536 else 0)
        return m.ffn(m.project(x, local[-1]))

    default = "stream_batch" if n > 65536 else "legacy_batch"
    control = {"common": bench(common), "whole": bench(whole), "layer_policy": default}
    assert torch.equal(whole(), nxt) and torch.equal(common(), nxt)
    assert digest(ids) == expected
    meta = {"n": n, "b": b, "layer": j, "seed": a.seed, "fake": False, "weights": REVISION}
    emit(
        files["components"],
        dict(
            **meta,
            **fixed,
            **control,
            split=split,
            candidates=native,
            input_sha256=digest(x),
            output_sha256=digest(nxt),
        ),
    )
    # For legacy readers, the sparse alias names the pinned batch policy.
    # Select one policy over the 27-layer sum offline using all raw candidates.
    emit(
        files["traces"],
        dict(
            **meta,
            attn_us=attention["us"],
            pad_us=padding["us"],
            native_us=native[default]["us"],
            policy=default,
            sparse=native[default],
            candidates=native,
            isolated=attention,
            layout=padding,
            displaced_us=median(displaced),
            displaced_samples=displaced,
            checks=checks,
            ids_sha256=expected,
            requests=maps,
            traces=[f.result()[0] for f in pending],
        ),
    )
    return nxt


def run(a):
    a.output.mkdir()
    device = ops.device()
    source = inputs(a)
    reducer()
    bmax = max(a.batch)
    nmax = max(a.length)
    config = {
        "args": {k: v for k, v in vars(a).items() if not isinstance(v, Path)},
        "inputs": FULL_BANK,
        **device,
        "so": sha(ops.LIBRARY),
        "matrix": [{"n": n, "b": b} for n in a.length for b in a.batch],
    }
    (a.output / "info.json").write_text(json.dumps(config, indent=2))
    m = Layer(a.weights, bmax, nmax)
    m.flush = torch.zeros(192 * 1024**2, device=gpu, dtype=U8)
    # [chunk, request, token, hidden] holds one generation at a time.
    states = torch.empty(nmax // Q, bmax, Q, 2048, device=gpu, dtype=bf)
    for end in range(Q, nmax + 1, Q):
        states[end // Q - 1].copy_(m.embed(source[:bmax, end - Q : end]).view(bmax, Q, 2048))
    active = {}
    meta = {}
    for n in a.length:
        for b in a.batch:
            tok = source[:b, n - Q : n]
            hidden = m.embed(tok)
            active[n, b] = hidden
            e = timer(lambda tokens=tok: m.embed(tokens), a.reps, a.warm)
            meta[n, b] = {
                "n": n,
                "b": b,
                "depth": a.layers,
                "seed": a.seed,
                "fake": a.fake,
                "token_sha256": digest(source[:b, :n]),
                "embedding": e,
            }
    started = time.monotonic()
    with (
        ThreadPoolExecutor(a.workers) as pool,
        (a.output / "components.jsonl").open("x") as common,
        gzip.open(a.output / "traces.jsonl.gz", "xt", compresslevel=2) as traces,
    ):
        files = {"components": common, "traces": traces}
        for j in range(a.layers):
            m.load(j)
            for end in range(Q, nmax + 1, Q):
                if end in a.length:
                    for b in a.batch:
                        active[end, b] = benchmark(a, m, active[end, b], end, b, files, pool)
                if end < nmax:
                    advance(m, states[end // Q - 1], end)
            torch.cuda.synchronize()
            print(
                "completed layer",
                j,
                "elapsed",
                round(time.monotonic() - started, 2),
                "peak GiB",
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
                flush=True,
            )
    with (a.output / "endpoints.jsonl").open("x") as f:
        for k, x in active.items():
            row = meta[k]
            ids, logits = m.head(x)
            assert logits.isfinite().all()
            head = timer(lambda hidden=x: m.head(hidden), a.reps, a.warm)
            emit(
                f,
                dict(
                    **row,
                    head=head,
                    token_ids=ids.tolist(),
                    logit_sha256=digest(logits),
                    endpoint_us=head["us"] + row["embedding"]["us"],
                ),
            )
    (a.output / "done.json").write_text(
        json.dumps(
            {
                "layers": a.layers,
                "shapes": len(meta),
                "elapsed": time.monotonic() - started,
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
            },
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.set_defaults(
        length=SHAPES,
        batch=BATCHES,
        workers=5,
        seed=1204,
        reps=9,
        warm=3,
        layers=27,
        all_ids=True,
        no_v7=False,
        fake=False,
    )
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Input and correctness checks require assertions")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        run(args)


if __name__ == "__main__":
    main()

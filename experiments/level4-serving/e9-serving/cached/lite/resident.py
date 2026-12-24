"""Time independent, resident 27-layer graphs, including all eligible GPU policies."""

import argparse
import gc
import hashlib
import json
import random
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import ax_common
import dsa
import numpy as np
import torch
from torch.nn import functional as F

import lite_model as lm
import lite_moe as moe
import lite_ops as ops
from collect import advance
from layer import Layer, digest, policies
from lite_model import Q, rms
from lite_ops import I32, bf, gpu
from tokens import FULL_BANK, INDEX, REVISION, TEST_BANK, sha


class Complete(lm.Lite):
    """Time only the fully resident suffix. Never read component timings."""

    def __init__(self, weights, extra):
        torch.manual_seed(1204)
        super().__init__(weights, 27, 8 if extra else 4)
        x = np.fromfile(weights / "tokens.bin", dtype="<i4").reshape(8, 131072)
        if not extra:
            x = x[:4, :65536].copy()
            assert hashlib.sha256(x).hexdigest() == TEST_BANK
            torch.cuda.empty_cache()
            self.buffers(27, 4, 65536)
        bos = torch.full((len(x), 1), 100000, dtype=I32)
        self.tokens = torch.cat((bos, torch.from_numpy(x)), dim=1).long().to(gpu)

    def history(self, n, b):
        # Offload the untimed prefix stores only. No component runner data enters this measurement.
        assert (n, b) in [(32768, 8), (131072, 2)]
        count = max(b, 4)
        m = Layer(self.weights, count, n)
        states = torch.empty(n // Q - 1, count, Q, 2048, device=gpu, dtype=bf)
        for end in range(Q, n, Q):
            states[end // Q - 1].copy_(m.embed(self.tokens[:count, end - Q : end]).view(count, Q, 2048))
        host = [torch.empty((27, b, *x.shape[2:]), device="cpu", dtype=x.dtype) for x in (m.kv, m.k, m.ks)]
        for j in range(27):
            m.j = j
            m.layers = [self.layers[j]]
            for end in range(Q, n, Q):
                advance(m, states[end // Q - 1], end)
            for buf, tensor in zip(host, (m.kv, m.k, m.ks), strict=True):
                buf[j].copy_(tensor[0, :b])
            del buf, tensor
            if j % 4 == 0:
                print("history", n, j, flush=True)
        torch.cuda.synchronize()
        del m, states
        gc.collect()
        torch.cuda.empty_cache()
        self.buffers(27, b, n, host)
        torch.cuda.synchronize()
        print("suffix resident GiB", n, torch.cuda.memory_allocated() / 2**30, flush=True)

    def retire(self):
        torch.cuda.synchronize()
        del self.ys, self.kv, self.k, self.ks, self.ids, self.mapped, self.cs, self.scr
        gc.collect()
        torch.cuda.empty_cache()

    def run(self, b, n, schedule="batch", selector=0, inspect=None):
        t = b * Q
        x = F.embedding(self.tokens[:b, n - Q : n], self.emb).view(t, 2048)
        for j, p in enumerate(self.layers):
            pack = self.prepare(j, x, b, n)
            if schedule != "common":
                self.sparse(pack, b, n, schedule, selector)
            if inspect is not None:
                inspect(j, self.ids[:b])
            y = torch.bmm(pack[-1].view(t, 16, 512).transpose(0, 1), p["wv"])
            x = x + F.linear(y.transpose(0, 1).reshape(t, 2048), p["o"])
            a = rms(x, p["post"])
            if j == 0:
                x = x + moe.mlp(a, p["ffn"])
            else:
                x = moe.forward(a, x, p["ffn"], self.ranges, self.offsets[: t * 6])
        scores = F.linear(rms(x[Q - 1 :: Q].contiguous(), self.norm), self.lm)
        return scores.argmax(-1), scores


def verify_ids(model, n, b, writer):
    """Check every winner between both selectors outside graph timing."""
    prior = []
    frontier = torch.arange(n - Q + 1, n + 1, device=gpu)

    def inspect(j, ids):
        assert (ids[:, :, 1:] > ids[:, :, :-1]).all()
        assert ids.min() >= 0 and (ids[:, :, -1] < frontier).all()
        data = ids.cpu().numpy().astype("<i4", copy=False)
        row = {
            "n": n,
            "b": b,
            "layer": j,
            "ids_sha256": hashlib.sha256(data).hexdigest(),
            "per_request_sha256": [hashlib.sha256(part).hexdigest() for part in data],
        }
        if len(prior) < 27:
            assert len(prior) == j
            prior.append(row)
        else:
            assert prior[j] == row, (n, b, j, "selector disagreement")
            print(json.dumps(row), file=writer, flush=True)

    token, reference = model.run(b, n, selector=3 if n > 65536 else 0, inspect=inspect)
    assert len(prior) == 27 and reference.isfinite().all()
    other, logits = model.run(b, n, selector=5 if n > 65536 else 3, inspect=inspect)
    assert torch.equal(token, other) and torch.equal(logits, reference)
    return token, reference


def capture(model, b, n, schedule, selector, reference, reps, warm):
    torch.cuda.reset_peak_memory_stats()
    # New capture in each block. Every graph sees the identical prefix.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        tok, logits = model.run(b, n, schedule, selector)
    samples = ops.samples(graph.replay, reps, warm)
    assert torch.equal(logits, reference) and torch.equal(tok, reference.argmax(-1))
    assert len(samples) == reps and 0 < min(samples) <= max(samples) < float("inf")
    result = {
        "samples_us": samples,
        "median_us": median(samples),
        "logit_sha256": digest(logits),
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserve_gib": torch.cuda.max_memory_reserved() / 2**30,
    }
    graph.reset()
    return result


def bench(model, b, n, args, writers):
    token, ref = verify_ids(model, n, b, writers["ids"])
    choices = policies(b, n)
    assert len(choices) == (2 if b == 1 else 10)
    timing = defaultdict(list)
    order = random.Random(args.order_seed + n + b)
    for block in range(args.blocks):
        sequence = choices + [("common", "common", 0)]
        order.shuffle(sequence)
        for ix, (label, schedule, selector) in enumerate(sequence):
            if args.extra and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 2**30:
                torch.cuda.empty_cache()
            record = capture(model, b, n, schedule, selector, ref, args.reps, args.warm)
            timing[label].append(record)
            print(
                json.dumps(dict(n=n, b=b, block=block, order=ix, label=label, **record)),
                file=writers["blocks"],
                flush=True,
            )
        print("finished timing block", n, b, block, flush=True)
    clocks = {}
    logit_digest = digest(ref)
    for label, rows in timing.items():
        assert all(r["logit_sha256"] == logit_digest for r in rows)
        blocks = [r["samples_us"] for r in rows]
        samples = [sample for block in blocks for sample in block]
        clocks[label] = {
            "median_us": median(samples),
            "samples_us": samples,
            "blocks_us": blocks,
            "peak_gib": max(r["peak_gib"] for r in rows),
            "reserve_gib": max(r["reserve_gib"] for r in rows),
            "logit_sha256": logit_digest,
        }
    eligible = [label for label, _, _ in choices]
    best = min(eligible, key=lambda k: clocks[k]["median_us"])
    row = {
        "n": n,
        "b": b,
        "seed": 1204,
        "depth": 27,
        "fake": False,
        "token_ids": token.tolist(),
        "expected_next": model.tokens[:b, n].tolist(),
        "token_sha256": digest(model.tokens[:b, :n]),
        "logit_sha256": logit_digest,
        "clocks": clocks,
        "best": best,
    }
    print(json.dumps(row), file=writers["full"], flush=True)
    print("winner", n, b, best, clocks[best]["median_us"], "us", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--extra", action="store_true", help="Time 128K B=1/2 and 32K B=8 in a separate process"
    )
    parser.set_defaults(blocks=3, warm=1, reps=3, order_seed=2412)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Graph and output checks require assertions")
    args.output.mkdir()
    begin = time.monotonic()
    code = Path(__file__).resolve().parent
    files = [
        ops.LIBRARY,
        code / "lite.cu",
        code / "bucket.cuh",
        *sorted(code.glob("*.py")),
        Path(dsa.__file__),
        Path(ax_common.__file__),
        args.weights / "model.safetensors.index.json",
        args.weights / "tokens.bin",
    ]
    hashes = {f.name: sha(f) for f in files}
    assert hashes["tokens.bin"] == FULL_BANK and hashes["model.safetensors.index.json"] == INDEX
    report = {
        **ops.device(),
        "input_sha256": FULL_BANK if args.extra else TEST_BANK,
        "checkpoint": REVISION,
        "files": hashes,
        "blocks": args.blocks,
        "warm": args.warm,
        "reps": args.reps,
        "order_seed": args.order_seed,
    }
    print(json.dumps(report), flush=True)
    (args.output / "info.json").write_text(json.dumps(report, indent=2) + "\n")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()), ExitStack() as stack:
        writers = {
            k: stack.enter_context((args.output / (k + ".jsonl")).open("x")) for k in ("blocks", "ids", "full")
        }
        model = Complete(args.weights, args.extra)
        if args.extra:
            for n, batches in [(131072, (1, 2)), (32768, (8,))]:
                model.history(n, max(batches))
                for b in batches:
                    bench(model, b, n, args, writers)
                model.retire()
        else:
            for n in range(Q, 65537, Q):
                if n in (32768, 65536):
                    # The final B=4 policy restores all requests before the next chunk.
                    for b in (1, 2, 4):
                        bench(model, b, n, args, writers)
                else:
                    _, logits = model.run(4, n)
                    if n % (8 * Q) == 0 or n == Q:
                        assert logits.isfinite().all()
        torch.cuda.synchronize()
    report.update(status="passed", elapsed=time.monotonic() - begin, shapes=3 if args.extra else 6)
    (args.output / "status.json").write_text(json.dumps(report, indent=2) + "\n")
    print("all full graphs passed", round(report["elapsed"], 2), flush=True)


if __name__ == "__main__":
    main()

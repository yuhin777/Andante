"""One active Lite layer with independently addressable component boundaries."""

import hashlib
import math
from statistics import median

import torch
from torch.nn import functional as F

import lite_model as lm
import lite_moe as moe
import lite_ops as ops
from lite_model import Q, rms
from lite_ops import U8, gpu

SHAPES = (32768, 65536, 131072)
BATCHES = (4, 8, 1, 2)


def digest(x):
    a = x.contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(a)).hexdigest()


def timer(fn, reps, warm):
    graph = ops.capture(fn)
    try:
        values = ops.samples(graph.replay, reps, warm)
    finally:
        graph.reset()
    # Reclaim inactive pools once they exceed the headroom on this board.
    if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 2**31:
        torch.cuda.empty_cache()
    assert len(values) == reps and min(values) > 0 and math.isfinite(max(values))
    return {"samples_us": values, "us": median(values)}


def policies(b, n):
    schedules = ["batch", "serial", "chain", "split", "barrier"] if b > 1 else ["batch"]
    methods = [("legacy", 0), ("stream", 3)] if n <= 65536 else [("stream", 3), ("bucket", 5)]
    return [(f"{algo}_{mode}", mode, flag) for algo, flag in methods for mode in schedules]


class Layer(lm.Lite):
    def __init__(self, weights, b, n):
        torch.manual_seed(1204)
        super().__init__(weights, 0, b)
        self.buffers(1, b, n)
        self.buf = torch.empty((b * Q, 2304), device=gpu, dtype=U8)
        self.tail = torch.empty((b * Q // 16, 1088), device=gpu, dtype=U8)

    def load(self, j):
        self.layers.clear()
        self.j = j
        self.layers = lm.read_model(self.weights, 1, first=j, with_endpoints=False)[1]

    def embed(self, tok):
        return F.embedding(tok, self.emb).flatten(0, 1)

    def project(self, x, y):
        p = self.layers[0]
        z = torch.bmm(y.view(len(x), 16, 512).transpose(0, 1), p["wv"]).transpose(0, 1).reshape(len(x), 2048)
        return x + F.linear(z, p["o"])

    def ffn(self, residual):
        p = self.layers[0]
        h = rms(residual, p["post"])
        if self.j == 0:
            return residual + moe.mlp(h, p["ffn"])
        return moe.forward(h, residual, p["ffn"], self.ranges, self.offsets[: len(h) * 6])

    def head(self, x):
        logits = F.linear(rms(x[Q - 1 :: Q].contiguous(), self.norm), self.lm)
        return logits.argmax(-1), logits

    def check(self, pack, b, n):
        q, qs, k, ks, w, mq, kv, y = pack
        ids = self.ids[:b]
        assert torch.all(ids[:, :, 1:] > ids[:, :, :-1]) and ids.min() >= 0
        assert (ids[:, :, -1] < torch.arange(n - Q + 1, n + 1, device=gpu)).all()
        assert y.isfinite().all()
        z = ops.verify(q, qs, k, ks, w, self.scr, ids, mq, kv, y, n)
        # Independently sort sampled rows by score and descending token ID.
        for s, t in [(0, 0), (0, Q - 1), (b - 1, Q // 2), (b - 1, Q - 1)]:
            end = n - Q + 1 + t
            score = self.scr[: b * Q * n].view(b, Q, n)[s, t, :end]
            order = torch.argsort(score.flip(0), stable=True, descending=True)[:2048]
            assert torch.equal(torch.sort(end - 1 - order).values, ids[s, t].long())
        return z

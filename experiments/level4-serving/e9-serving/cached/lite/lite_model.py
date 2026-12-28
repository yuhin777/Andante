"""Checkpoint loader and causal Lite-DSA forward operations shared by both timers."""

import json
import math
from contextlib import ExitStack

import torch
from ax_common import pack_mx
from torch.nn import functional as F

import lite_moe as moe
import lite_ops as ops
from lite_ops import I32, U8, bf, gpu

Q = 1024


def rms(x, w):
    return F.rms_norm(x, (x.shape[-1],), w, eps=1e-6)


def mx(x):
    shape = x.shape[:-1]
    y = torch.empty((*shape, 64), device=gpu, dtype=U8)
    s = torch.empty((*shape, 4), device=gpu, dtype=U8)
    pack_mx[(x.numel() // 1024,)](x, y, s)
    return y, s


def read_model(weights, count, first=0, with_endpoints=True):
    # Read only tensor files. No checkpoint scripts or dynamic modules run.
    layers = []
    mapping = json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"]
    from safetensors import safe_open

    with ExitStack() as stack:
        shards = {
            n: stack.enter_context(safe_open(str(weights / n), framework="pt", device="cpu"))
            for n in sorted(set(mapping.values()))
        }

        def read(name, *shape):
            v = shards[mapping[name]].get_tensor(name)
            assert v.shape == shape and v.dtype == bf
            return v.to(gpu, non_blocking=True)

        def w(name, *shape):
            return read(prefix + name + ".weight", *shape)

        def linear_mlp(name, d):
            return torch.cat((w(name + "gate_proj", d, 2048), w(name + "up_proj", d, 2048))), w(
                name + "down_proj", 2048, d
            )

        def experts(up):
            n, k = (2816, 2048) if up else (2048, 1408)
            dest = torch.empty((64, n, k), device=gpu, dtype=moe.fp8)
            sc = torch.empty((64, n // 128, k // 128), device=gpu)
            for start in range(0, 64, 8):
                seq = []
                for j in range(start, start + 8):
                    name = f"mlp.experts.{j}."
                    if up:
                        seq.append(
                            torch.cat((w(name + "gate_proj", 1408, 2048), w(name + "up_proj", 1408, 2048)))
                        )
                    else:
                        seq.append(w(name + "down_proj", 2048, 1408))
                wt, s = moe.weights(torch.stack(seq))
                dest[start : start + 8].copy_(wt)
                sc[start : start + 8].copy_(s)
            return dest, sc

        emb = read("model.embed_tokens.weight", 102400, 2048) if with_endpoints else None
        norm = read("model.norm.weight", 2048) if with_endpoints else None
        lm = read("lm_head.weight", 102400, 2048) if with_endpoints else None
        for i in range(first, first + count):
            prefix = f"model.layers.{i}."
            a = "self_attn."
            iq = a + "indexer."
            wk, wv = w(a + "kv_b_proj", 4096, 512).view(16, 256, 512).chunk(2, dim=1)
            layer = {
                "ln": w("input_layernorm", 2048),
                "post": w("post_attention_layernorm", 2048),
                "q": w(a + "q_proj", 3072, 2048),
                "kv": w(a + "kv_a_proj_with_mqa", 576, 2048),
                "kvln": w(a + "kv_a_layernorm", 512),
                "wk": wk,
                "wv": wv.transpose(1, 2),
                "o": w(a + "o_proj", 2048, 2048),
                "iq": w(iq + "wq_b", 1024, 2048),
                "ik": w(iq + "wk", 128, 2048),
                "iw": w(iq + "weights_proj", 8, 2048),
                "gain": w(iq + "k_norm", 128),
                "bias": read(prefix + iq + "k_norm.bias", 128),
            }
            if i == 0:
                layer["ffn"] = linear_mlp("mlp.", 10944)
            else:
                layer["ffn"] = (
                    w("mlp.gate", 64, 2048).float(),
                    linear_mlp("mlp.shared_experts.", 2816),
                    experts(True),
                    experts(False),
                )
            layers.append(layer)
    return emb, layers, norm, lm


def rot_params(n):
    def corr(beta):
        return 64 * math.log(4096 / (beta * 2 * math.pi)) / (2 * math.log(10000))

    lo, hi = math.floor(corr(32)), math.ceil(corr(1))
    f = 1.0 / 10000 ** (torch.arange(32, device=gpu).float() / 32)
    ramp = ((torch.arange(32, device=gpu).float() - lo) / (hi - lo)).clamp(0, 1)
    angles = torch.arange(n, device=gpu).float()[:, None] * (f * (1 - ramp) + f / 40 * ramp)
    return angles.cos().to(bf)[None, :, None, :], angles.sin().to(bf)[None, :, None, :]


def rot(x, cs):
    c, s = cs
    p = x[..., 0::2]
    q = x[..., 1::2]
    return torch.cat((p * c - q * s, q * c + p * s), dim=-1)


def hadamard():
    a = torch.ones(1, 1, device=gpu)
    for _ in range(7):
        a = torch.cat((torch.cat((a, a), 1), torch.cat((a, -a), 1)), 0)
    return a.float()


class Lite:
    def __init__(self, weights, count, batch):
        self.weights = weights
        self.worker = torch.cuda.Stream()
        self.emb, self.layers, self.norm, self.lm = read_model(weights, count)
        self.had = hadamard()
        self.ranges = torch.arange(65, device=gpu, dtype=I32)
        self.offsets = torch.arange(batch * Q * 6, device=gpu, dtype=I32)

    def buffers(self, depth, b, n, history=None):
        self.stride = n
        self.cs = rot_params(n)
        if history is None:
            self.kv = torch.zeros((depth, b, n, 576), device=gpu, dtype=bf)
            self.k = torch.zeros((depth, b, n, 64), device=gpu, dtype=U8)
            self.ks = torch.full((depth, b, n, 4), 127, device=gpu, dtype=U8)
        else:
            self.kv, self.k, self.ks = [v.to(gpu) for v in history]
        self.scr = torch.empty(b * Q * n, device=gpu)
        self.ids = torch.empty((b, Q, 2048), device=gpu, dtype=I32)
        self.mapped = torch.empty_like(self.ids)
        # Preserve per-layer attention output for the common-only graph.
        self.ys = torch.empty((depth, b, Q, 16, 512), device=gpu, dtype=bf)

    def prepare(self, i, x, b, end):
        """Append the suffix to both historical caches and return sparse operands."""
        t = b * Q
        p = self.layers[i]
        sl = slice(end - Q, end)
        cs = self.cs[0][:, sl], self.cs[1][:, sl]
        x = rms(x, p["ln"])
        q = F.linear(x, p["q"]).view(b, Q, 16, 192)
        qm = (
            torch.bmm(q[..., :128].view(t, 16, 128).transpose(0, 1), p["wk"])
            .transpose(0, 1)
            .view(b, Q, 16, 512)
        )
        qt = torch.cat((qm, rot(q[..., 128:], cs)), -1)
        z = F.linear(x, p["kv"]).view(b, Q, 1, 576)
        latent = rms(z[..., :512].contiguous(), p["kvln"])
        self.kv[i, :b, sl].copy_(torch.cat((latent, rot(z[..., 512:], cs)), -1).squeeze(2))

        def transform(z):
            v = torch.cat((z[..., :64], rot(z[..., 64:], cs)), -1)
            return F.linear(v.float(), self.had).mul_(128**-0.5).to(bf)

        iq, iqs = mx(transform(F.linear(x, p["iq"]).view(b, Q, 8, 128)))
        ik = F.layer_norm(F.linear(x, p["ik"]).float(), (128,), p["gain"].float(), p["bias"].float(), 1e-6).to(
            bf
        )
        ik, iks = mx(transform(ik.view(b, Q, 1, 128)).squeeze(2))
        self.k[i, :b, sl].copy_(ik)
        self.ks[i, :b, sl].copy_(iks)
        w = (F.linear(x, p["iw"]) * 8**-0.5 * 128**-0.5).float().view(b, Q, 8)
        return iq, iqs, self.k[i, :b], self.ks[i, :b], w, qt, self.kv[i, :b], self.ys[i, :b]

    def sparse(self, pack, b, end, policy="batch", selector=0):
        iq, iqs, k, ks, w, qt, kv, y = pack
        # Only the score grid is rounded. The selection frontier stays causal.
        n = max(4096, 1 << (end - 1).bit_length())

        def run(sl, mode):
            ids = self.ids[sl]
            if mode != "attn":
                ops.index(
                    iq[sl],
                    iqs[sl],
                    k[sl],
                    ks[sl],
                    w[sl],
                    self.scr,
                    ids,
                    n,
                    self.stride,
                    valid=end,
                    mode=selector,
                )
            if mode != "index":
                ops.main_attn(qt[sl], kv[sl], ids, self.mapped[sl], y[sl])

        if policy == "batch":
            run(slice(0, b), "both")
        elif policy == "serial":
            for j in range(b):
                run(slice(j, j + 1), "both")
        elif policy == "split":
            run(slice(0, b), "index")
            for j in range(b):
                run(slice(j, j + 1), "attn")
        elif policy == "barrier":
            for j in range(b):
                run(slice(j, j + 1), "index")
            for j in range(b):
                run(slice(j, j + 1), "attn")
        elif policy == "chain":
            for j in range(b):
                run(slice(j, j + 1), "index")
                current = torch.cuda.current_stream()
                self.worker.wait_stream(current)
                with torch.cuda.stream(self.worker):
                    run(slice(j, j + 1), "attn")
            current.wait_stream(self.worker)
        else:
            raise ValueError(policy)

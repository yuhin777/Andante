"""Synthetic hidden-state to latent-attention requests. Import beside package4."""

from dataclasses import replace
from functools import lru_cache
import math
from pathlib import Path
import sys

ROWS = 1024
LENGTHS = (131072, 262144, 524288, 1048576)
# Hidden width, query adapter rank (zero means direct Q), nonrotary Q width.
SHAPES = {"glm": (4096, 1536, 256), "ernie": (4096, 1024, 192),
          "kimi": (7168, 1536, 128), "mistral": (6144, 0, 64),
          "ax": (7168, 1536, 128), "dots_bf": (5120, 1024, 128)}
# Unpooled D128 MXFP4 with 64 index heads, keyed by main head count.
TOKEN_HEADS = {"ax": 64, "dots_bf": 128}
CSA_FIELDS = ("q_a", "q_b", "kv", "q_index", "head_weights", "sink", "hadamard")


@lru_cache(maxsize=1)
def _parameters(torch, name, c):
    """Immutable model tensors shared by requests, keyed independently of their seeds."""
    from batch import digest
    if name == "csa":
        from prep import Prepared
        base = Prepared(1, ROWS, 131072 - ROWS, 713, model_seed=1000713)
        p = {key: getattr(base, key) for key in CSA_FIELDS}
        for width, gain in base.gains.items():
            p[f"gain{width}"] = gain
        for width, (matrix, _, bias) in base.compressors.items():
            p[f"compress{width}"], p[f"bias{width}"] = matrix, bias
        return p, digest(*p.values())

    hidden, rank, nope = SHAPES[name]
    rng = torch.Generator(device="cuda").manual_seed(1000713)

    def matrix(*shape, gain=1.):
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)
        return x.mul_(gain * shape[-1]**-.5)

    p = {"q": matrix(c.heads * (nope + c.rope), rank or hidden, gain=.6),
         "absorb": matrix(c.heads, 512, nope),
         "kv": matrix(512 + c.rope, hidden, gain=.6),
         "kv_gain": torch.full((512,), .6, device="cuda", dtype=torch.bfloat16),
         "iq": matrix(c.index_heads * 128, rank or hidden),
         "ik_weight": matrix(128 + c.index_heads, hidden)}
    if rank:
        p["qa"] = matrix(rank, hidden)
    if name == "glm":
        p["gate"] = matrix(128, hidden)
        p["ape"] = matrix(4, 128).float()
    if name in ("glm", "ernie") or name in TOKEN_HEADS:
        h = torch.ones((1, 1), device="cuda")
        for _ in range(7):
            h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
        p["hadamard"] = (h / math.sqrt(128)).bfloat16()
    if name == "ax":
        # Keep the screening RNG order, including the initial unfused Q draw.
        p["q"] = matrix(c.heads * (nope + c.rope + 128), 2 * rank, gain=.6)
    if name == "ernie":
        p["sink"] = torch.empty(c.heads, device="cuda").uniform_(3, 7, generator=rng)
    if name == "mistral":
        for key, n in (("index", c.index_heads), ("main", c.heads)):
            p[key + "_scale"] = matrix(n, gain=.05)
            p[key + "_bias"] = matrix(n, gain=.1).add_(1)
    return p, digest(*p.values())


class _Request:
    def finish(self, name, length, seed, model_hash, validation, inputs):
        from batch import digest
        self.results = [self.ids, *self.maps.values(), self.output]
        if self.lse is not None:
            self.results.append(self.lse)
        self.record = dict(
            workload=name, context=length, rows=ROWS, seed=seed,
            contract=("csa" if name == "csa" else "dsa") + "_synthetic_hidden_to_latent_v1",
            weights_sha256=model_hash, inputs_sha256=digest(*inputs), hidden_sha256=digest(self.hidden),
            ids_sha256=digest(self.ids), maps_sha256={k: digest(v) for k, v in self.maps.items()},
            output_sha256=digest(self.output), lse_sha256=None if self.lse is None else digest(self.lse),
            results_sha256=digest(*self.results), validation=validation)
        self.inputs = inputs

    def poison(self):
        for tensor in self.results:
            tensor.fill_(float("nan") if tensor.is_floating_point() else -2)
        for tensor in self.prepared:
            tensor.fill_(float("nan") if tensor.is_floating_point() else 255)


class _CSA(_Request):
    # The separate local window does not reduce the compressed index bound.
    geometry = dict(model="csa", index_heads=64, heads=64, k=512, ratio=4, local=0,
                    window=128, rope=64, fp4=True)

    def __init__(self, torch, length, seed, collector):
        from batch import Batch, digest
        from flashinfer.mla import SparseMLASm120Wrapper
        p, signature = _parameters(torch, "csa", None)
        case = self.case = Batch(1, length, seed, rows=ROWS, compact=True)
        prep = case.prep
        self.hidden = prep.hidden
        for key in CSA_FIELDS:
            setattr(prep, key, p[key])
        for width in prep.gains:
            prep.gains[width] = p[f"gain{width}"]
        for width in prep.compressors:
            matrix = p[f"compress{width}"]
            previous = torch.mm(prep.request0_previous_hidden, matrix.T, out_dtype=torch.float32)
            prep.compressors[width] = matrix, previous, p[f"bias{width}"]
        validation = case.validate(collector=collector)[0]
        self.kv = case.pools[1]
        self.runner = SparseMLASm120Wrapper(max_num_tokens=ROWS, max_num_heads=64,
                                           device=case.ids.device, backend="sparse")
        self.ids, self.output = case.ids, case.out
        self.maps = dict(local=case.local, compressed=case.extra)
        self.lse = torch.empty((ROWS, 64), device="cuda", dtype=torch.float32)
        self.pages = [table[0, offset // 64:].long() for table, offset in
                      zip(case.tables, (case.first, case.first // 4), strict=True)]
        self.prepared = [case.q_index, case.qs, case.k[case.first // 4:], case.ks[case.first // 4:]]
        self.mapping = case.count_and_map
        # Different producer graphs feed a single consumer graph. Keep both
        # pointers stable and include these materializations in preparation.
        self.query = torch.empty_like(case.out)
        self.weights = torch.empty((ROWS, 64), device="cuda", dtype=torch.float32)
        self.prepare()
        self.index()
        self.mapping()
        self.attention()
        if digest(self.ids) != validation["ids_sha256"] or digest(self.output) != validation["output_sha256"]:
            raise ValueError("Direct CSA consumer differs from validated batch API")

        local, extra = [pool[0].to(self.ids.device) for pool in case.history]
        expected = torch.empty_like(self.lse)
        start = case.first - case.main_start - 127
        for first in range(0, ROWS, 16):
            sl = slice(first, first + 16)
            ix = torch.arange(start + first, start + first + 143, device="cuda").unfold(0, 128, 1)
            keys = torch.cat((local[ix], extra[self.ids[sl].long()]), 1)
            scores = self.query[sl, 0].float() @ keys.float().transpose(1, 2) * 512**-.5
            scores = torch.cat((scores, prep.sink[None, :, None].expand(16, -1, -1)), 2)
            expected[sl] = torch.logsumexp(scores, 2) / math.log(2)
        torch.testing.assert_close(self.lse, expected, atol=1e-5, rtol=0)
        validation["lse"] = dict(base=2, atol=1e-5, max_abs=float((self.lse - expected).abs().max()))
        del case.history, case.workspace
        self.finish("csa", length, seed, signature, validation,
                    [case.q_index, case.qs, case.k, case.ks, self.weights, self.query,
                     *case.pools, prep.sink, *case.tables])

    def prepare(self):
        query, weights = self.case.prepare()
        self.query.copy_(query)
        self.weights.copy_(weights)

    def index(self):
        self.case.select(self.weights)

    def attention(self):
        c = self.case
        self.runner.run(self.query, c.pools[0], c.local, c.out, 512**-.5,
                        topk_length=c.lens, attn_sink=c.prep.sink, extra_kv_cache=c.pools[1],
                        extra_indices=c.extra, extra_topk_length=c.counts, out_lse=self.lse, lse_scale=1.)

    def poison(self):
        super().poison()
        self.query.fill_(float("nan"))
        self.weights.fill_(float("nan"))
        self.case.counts.zero_()
        self.case.lens.zero_()
        for pool, pages in zip(self.case.pools, self.pages, strict=True):
            pool.index_fill_(0, pages, 255)


class _DSA(_Request):
    def __init__(self, torch, name, length, seed, collector):
        import dsa
        from batch import pack_index
        from dsa_native import NativeFP8Consumer
        from dsa_sglang import SGLangBF16Consumer
        self.torch, self.name, self.length = torch, name, length
        if name in TOKEN_HEADS:
            c = replace(dsa.CONTRACTS["kimi"], model=name, revision="shape-only",
                        index_heads=64, heads=TOKEN_HEADS[name], scale=192**-.5)
        elif name == "mistral":
            c = replace(dsa.CONTRACTS["kimi"], heads=64, scale=128**-.5)
        else:
            c = dsa.CONTRACTS["glm_mxfp4" if name == "glm" else name]
        self.c = c
        self.geometry = dict(vars(c), model=name)
        self.p, signature = _parameters(torch, name, c)
        rng = torch.Generator(device="cuda").manual_seed(seed)

        def buf(*shape, dtype=torch.bfloat16):
            return torch.empty(shape, device="cuda", dtype=dtype)

        self.hidden = buf(ROWS, SHAPES[name][0]).normal_(generator=rng)
        position = torch.arange(length - ROWS, length, device="cuda").float()
        phase = position[:, None] / 10000 ** (torch.arange(32, device="cuda") / 32.)
        self.cos, self.sin = phase.cos(), phase.sin()
        self.logpos = (position + 1).log().bfloat16()[:, None]
        self.q = buf(ROWS, c.index_heads, 64, dtype=torch.uint8)
        self.qs = buf(ROWS, c.index_heads, 4, dtype=torch.uint8)
        n, old = length // c.ratio, (length - ROWS) // c.ratio
        self.k = buf(n, 64, dtype=torch.uint8)
        self.ks = buf(n, 4, dtype=torch.uint8)
        history = buf(old, 128).normal_(std=.6 if name == "glm" else 1., generator=rng)
        pack_index[(old,)](history, self.k, self.ks, old, n, 0)
        del history
        self.query = buf(ROWS, c.heads, 512 + c.rope)
        kv = buf(length, 512 + c.rope).normal_(std=.6, generator=rng)
        self.output = buf(ROWS, c.heads, 512)
        self.ids = buf(ROWS, c.k, dtype=torch.int32)
        self.maps = {}
        if c.local or c.ratio > 1:
            self.maps["mapped"] = buf(ROWS, 2176, dtype=torch.int32)
        self.support = self.maps.get("mapped", self.ids)
        self.lse = None
        self.consumer = None
        if name in ("glm", "mistral", "ax"):
            self.consumer = NativeFP8Consumer(c, self.query, kv, self.support, self.output)
            self.kv = self.consumer.packed.view(length, -1)
        else:
            self.kv = kv
            if name in ("kimi", "dots_bf"):
                SGLangBF16Consumer.requested_heads = 32
                self.consumer = SGLangBF16Consumer(c, self.query, kv, self.ids, self.output)
        del kv
        self.cuq, self.cuk = self.ids.new_tensor([0, ROWS]), self.ids.new_tensor([0, n])
        self.offset = torch.tensor([length - ROWS - c.local], device="cuda", dtype=torch.int64)
        self.weights = buf(ROWS, c.index_heads, dtype=torch.float32)
        self.prepared = [self.q, self.qs, self.k[old:], self.ks[old:], self.query, self.weights, self.kv[-ROWS:]]
        self.prepare(check=True)
        self.index()
        self.mapping()
        self.attention()
        validation = self._validate(collector)
        self.finish(name, length, seed, signature, validation,
                    [self.q, self.qs, self.k, self.ks, self.weights, self.query, self.kv]
                    + ([self.p["sink"]] if c.local else []))

    def _rotate(self, x):
        t = self.torch
        shape = (ROWS,) + (1,) * (x.ndim - 2) + (32,)
        cos, sin = self.cos.view(shape), self.sin.view(shape)
        a, b = x[..., ::2].float(), x[..., 1::2].float()
        return t.cat((a * cos - b * sin, a * sin + b * cos), -1).bfloat16()

    def _ssmax(self, x, key):
        scale = self.logpos * self.p[key + "_scale"] + self.p[key + "_bias"]
        return x * scale[:, :, None]

    def prepare(self, check=False):
        from batch import pack_index, check_index_packing
        t, c, p = self.torch, self.c, self.p
        fn = t.nn.functional
        width, rank, nope = SHAPES[self.name]
        eps = 1e-6 if self.name == "ernie" else 1e-5
        h = self.hidden
        raw_latent = (h @ p["qa"].T) if rank else h
        latent = fn.rms_norm(raw_latent, (rank,), eps=eps) if rank else h
        if self.name == "dots_bf":
            latent = latent * math.sqrt(width / rank)
        source = latent if rank else fn.layer_norm(h, (width,), eps=1e-6)
        iq = (source @ p["iq"].T).view(ROWS, c.index_heads, 128)
        projected = h @ p["ik_weight"].T
        ik = fn.layer_norm(projected[:, :128], (128,), eps=1e-6)
        t.mul(projected[:, 128:].float(), (128 * c.index_heads)**-.5, out=self.weights)
        if self.name == "mistral":
            iq = self._ssmax(iq, "index")
        if self.name in ("mistral", "ernie") or self.name in TOKEN_HEADS:
            iq = t.cat((self._rotate(iq[..., :64]), iq[..., 64:]), -1)
            ik = t.cat((self._rotate(ik[:, :64]), ik[:, 64:]), -1)
        if self.name == "glm":
            gate = (h @ p["gate"].T).view(-1, 4, 128).float() + p["ape"]
            ik = (gate.softmax(1) * ik.view(-1, 4, 128)).sum(1).bfloat16()
        if "hadamard" in p:
            iq, ik = iq @ p["hadamard"], ik @ p["hadamard"]
        nq, nk = ROWS * c.index_heads, ROWS // c.ratio
        pack_index[(nq,)](iq, self.q, self.qs, nq, nq, 0)
        pack_index[(nk,)](ik, self.k, self.ks, nk, len(self.k), len(self.k) - nk)
        if check:
            check_index_packing(iq, self.q, self.qs)
            check_index_packing(ik, self.k[-nk:], self.ks[-nk:])

        if self.name == "ax":
            fused = t.cat((latent, raw_latent), -1) @ p["q"].T
            rawq = fused.view(ROWS, c.heads, nope + c.rope + 128)[:, :, :nope + c.rope]
        else:
            rawq = (latent @ p["q"].T).view(ROWS, c.heads, nope + c.rope)
        if self.name == "mistral":
            rawq = self._ssmax(rawq, "main")
        t.bmm(rawq[..., :nope].transpose(0, 1), p["absorb"].transpose(1, 2),
              out=self.query[..., :512].transpose(0, 1))
        rawkv = h @ p["kv"].T
        kv = fn.rms_norm(rawkv[:, :512], (512,), weight=p["kv_gain"], eps=eps)
        if c.rope:
            self.query[..., 512:].copy_(self._rotate(rawq[..., nope:]))
            tail = rawkv[:, 512:]
            if self.name == "dots_bf":
                # Fold the static KV LoRA gain into the synthetic norm weights.
                tail = fn.rms_norm(tail, (64,), eps=eps)
            kv = t.cat((kv, self._rotate(tail)), -1)
        dst = self.kv[-ROWS:]
        if dst.dtype == t.uint8:
            block = kv[:, :512].reshape(ROWS, 4, 128).float()
            scale = block.abs().amax(2).clamp_min(1e-4) / 448
            if c.rope:
                scale = t.exp2(t.ceil(t.log2(scale)))
            dst[:, :512].copy_((block / scale[..., None]).clamp(-448, 448).to(
                t.float8_e4m3fn).view(t.uint8).reshape(ROWS, 512))
            dst[:, 512:528].copy_(scale.view(t.uint8))
            if c.rope:
                dst[:, 528:].copy_(kv[:, 512:].view(t.uint8))
        else:
            dst.copy_(kv)

    def index(self, scored=False):
        from flashinfer.dsa_indexer import dsa_indexer_det_topk
        return dsa_indexer_det_topk(
            self.q, self.k, self.weights, self.cuq, self.cuk, top_k=self.c.k, ratio=self.c.ratio,
            q_causal_offsets=self.offset, max_seqlen_k=len(self.k), indices=self.ids,
            k_scale=self.ks.view(self.torch.int32).squeeze(-1),
            q_scale=self.qs.view(self.torch.int32).squeeze(-1), backend="sm120", return_scores=scored)

    def mapping(self):
        import dsa
        if self.maps:
            dsa.map_ids_kernel[(ROWS, 17)](self.ids, self.support, self.length, ROWS, self.c.k,
                                          self.c.ratio, self.c.local, 2176, 128)

    def attention(self):
        import dsa
        if self.consumer is None:
            c = self.c
            dsa.sparse_mla_kernel[(ROWS, c.heads // 16)](
                self.query, self.kv, self.support, self.p["sink"], self.output,
                c.heads, c.rope, 2176, c.scale, True, 16, 32, num_warps=4, num_stages=1)
        else:
            self.consumer.launch()

    def _validate(self, collector):
        from batch import digest
        from reference import ordered_head_scores
        from dsa import unpack
        t, c = self.torch, self.c
        frozen = self.ids.clone()
        self.ids.fill_(-2)
        _, scores = self.index(True)
        t.testing.assert_close(self.ids, frozen, rtol=0, atol=0)
        keys = t.cat([unpack(self.k[i:i+8192], self.ks[i:i+8192].view(t.int32).flatten(), True)
                      for i in range(0, len(self.k), 8192)])
        queries = unpack(self.q, self.qs.view(t.int32).squeeze(-1), True)
        positions = t.arange(len(keys), device="cuda")
        visible = t.arange(self.length - ROWS + 1, self.length + 1, device="cuda")
        bound = (visible - c.local) // c.ratio
        # Above 512 Ki even one query exceeds the usual oracle tile budget.
        step = max(1, min(8, 524288 // len(keys)))
        for first in range(0, ROWS, step):
            sl = slice(first, first + step)
            dots = (queries[sl].flatten(0, 1) @ keys.T).view(step, c.index_heads, -1).relu_()
            w = self.weights[sl]
            # The shared oracle operates on 64 heads. Zero extra pairs leave
            # each FP32 lane unchanged before its final ordered reduction.
            if c.index_heads == 32:
                dots = t.nn.functional.pad(dots, (0, 0, 0, 32))
                w = t.nn.functional.pad(w, (0, 32))
            dense = ordered_head_scores(dots, w)
            if collector is not None:
                collector.add(first, dense, self.ids, heads=c.index_heads, ratio=c.ratio, local=c.local)
            dense.masked_fill_(positions[None] >= bound[sl, None], -t.inf)
            cutoff = dense.topk(c.k, sorted=False).values.amin(1, keepdim=True)
            ties = dense == cutoff
            discard = (dense >= cutoff).sum(1, keepdim=True) - c.k
            selected = (dense > cutoff) | (ties & (ties.cumsum(1) > discard))
            ids = selected.nonzero()[:, 1].reshape(step, c.k)
            t.testing.assert_close(self.ids[sl].long(), ids, rtol=0, atol=0)
            t.testing.assert_close(scores[sl].view(t.int32), dense.gather(1, ids).view(t.int32),
                                   rtol=0, atol=0)

        support = (self.ids.long()[:, :, None] * c.ratio + t.arange(c.ratio, device="cuda")).flatten(1)
        if self.maps:
            tail = bound[:, None] * c.ratio + t.arange(128, device="cuda")
            support = t.cat((support, tail.masked_fill(tail >= visible[:, None], -1)), 1)
            t.testing.assert_close(support, self.support.long(), rtol=0, atol=0)
        atol, rtol = ((.0015, .015) if self.consumer is None else
                      (self.consumer.atol, self.consumer.rtol))
        maximum = 0.
        for first in range(0, ROWS, 8):
            sl = slice(first, first + 8)
            tokens = support[sl]
            ix = tokens.clamp_min(0).flatten()
            data = self.kv[ix].float() if self.consumer is None else self.consumer.unpack(ix)
            data = data.view(8, tokens.shape[1], -1)
            logits = (self.query[sl].float() @ data.transpose(1, 2)) * c.scale
            logits.masked_fill_(tokens[:, None] < 0, -t.inf)
            if c.local:
                logits = t.cat((logits, self.p["sink"][None, :, None].expand(8, -1, -1)), 2)
            expected = logits.softmax(2)[:, :, :tokens.shape[1]] @ data[:, :, :512]
            t.testing.assert_close(self.output[sl].float(), expected, rtol=rtol, atol=atol)
            maximum = max(maximum, float((self.output[sl].float() - expected).abs().max()))
        return dict(rows=ROWS, heads=c.heads, ids_exact=True, mapped_support_exact=True,
                    selected_score_bits_sha256=digest(scores), attention_atol=atol,
                    attention_rtol=rtol, max_abs=maximum, incoming=int((self.ids >=
                    (self.length - ROWS) // c.ratio).sum()),
                    backend=self.consumer.backend if self.consumer else "E01 Triton with sink")


def make_request(torch, name, length, seed, *, collector=None):
    if (not __debug__ or name not in (*SHAPES, "csa") or length not in LENGTHS
            or type(seed) is not int or not 0 <= seed < 2**31):
        raise ValueError("Expected a supported 1024-row fixture and integer seed with assertions enabled")
    package = Path(__file__).resolve().with_name("package4")
    if package.is_dir() and str(package) not in sys.path:
        sys.path.insert(0, str(package))
    torch.backends.cuda.matmul.allow_tf32 = False
    if name == "csa":
        return _CSA(torch, length, seed, collector)
    return _DSA(torch, name, length, seed, collector)

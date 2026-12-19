"""Full-batch CSA cache updates, dynamic selection, mapping and sparse MLA."""

import hashlib

import torch
import triton
import triton.language as tl
from flashinfer.dsa_indexer import dsa_indexer_det_topk
from flashinfer.mla import trtllm_batch_decode_sparse_mla_dsv4

import reference as ref
from prep import Prepared


@triton.jit
def pack_index(source, packed, scales, per_request: tl.constexpr, stride: tl.constexpr,
               first: tl.constexpr):
    row = tl.program_id(0)
    dst = row // per_request * stride + first + row % per_request
    lane = tl.arange(0, 128)
    x = tl.load(source + row * 128 + lane).to(tl.float32)
    group = tl.reshape(x, (4, 32))
    maximum = tl.max(tl.abs(group), 1)
    exponent = tl.ceil(tl.log2(tl.maximum(maximum, 6. * (2. ** -126)) / 6.0))
    tl.store(scales + dst * 4 + tl.arange(0, 4), (exponent + 127).to(tl.uint8))
    value = tl.reshape(group * tl.exp2(-exponent[:, None]), (128,))
    # NVIDIA's native round-to-nearest-even conversion packs adjacent E2M1 lanes.
    lo, hi = tl.split(tl.reshape(value, (64, 2)))
    byte = tl.inline_asm_elementwise(
        asm="{ .reg .b8 a; cvt.rn.satfinite.e2m1x2.f32 a, $2, $1; mov.b32 $0, {a,0,0,0}; }",
        constraints="=r,f,f", args=[lo, hi], dtype=tl.int32, is_pure=True, pack=1)
    tl.store(packed + dst * 64 + tl.arange(0, 64), byte.to(tl.uint8))


@triton.jit
def append_cache(source, table, cache, rows: tl.constexpr, pages: tl.constexpr,
                 first: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 512)
    pos = first + row % rows
    page = tl.load(table + (row // rows) * pages + pos // 64)
    base = cache + page.to(tl.int64) * (64 * 584)
    payload = base + (pos % 64) * 576
    value = tl.load(source + row * 512 + lane)
    group = tl.reshape(value.to(tl.float32), (8, 64))
    exp = tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(group), 1), 1.e-4) / 448.))
    fp8 = tl.reshape((group * tl.exp2(-exp[:, None])).to(tl.float8e4nv), (512,))
    tl.store(payload + lane, fp8.to(tl.uint8, bitcast=True), lane < 448)
    bits = value.to(tl.uint16, bitcast=True)
    tl.store(payload + 448 + (lane - 448) * 2, bits.to(tl.uint8), lane >= 448)
    tl.store(payload + 449 + (lane - 448) * 2, (bits >> 8).to(tl.uint8), lane >= 448)
    scale_lane = tl.arange(0, 8)
    tl.store(base + 64 * 576 + pos % 64 * 8 + scale_lane,
             tl.where(scale_lane < 7, exp + 127, 0).to(tl.uint8))


@triton.jit
def map_batch(ids, counts, main_pages, extra_pages, local, extra, lens,
              rows: tl.constexpr, first: tl.constexpr, mp: tl.constexpr, ep: tl.constexpr):
    row = tl.program_id(0)
    req = row // rows
    lane = tl.arange(0, 512)
    logical = tl.load(ids + row * 512 + lane)
    valid = (logical >= 0) & (lane < tl.load(counts + row))
    page = tl.load(extra_pages + req * ep + logical // 64, valid, 0)
    tl.store(extra + row * 512 + lane, tl.where(valid, page * 64 + logical % 64, -1))
    end = first + row % rows + 1
    length = tl.minimum(end, 128)
    lane_w = tl.arange(0, 128)
    token = end - length + lane_w
    page = tl.load(main_pages + req * mp + token // 64, lane_w < length, 0)
    tl.store(local + row * 128 + lane_w, tl.where(lane_w < length, page * 64 + token % 64, -1))
    tl.store(lens + row, length)


def digest(*values):
    checksum = hashlib.sha256()
    for value in values:
        checksum.update(value.detach().contiguous().view(torch.uint8).cpu().numpy())
    return checksum.hexdigest()


def rounded_cache(value):
    groups = value[..., :448].float().reshape(*value.shape[:-1], 7, 64)
    scale = (groups.abs().amax(-1, keepdim=True).clamp_min(1.e-4) / 448).log2().ceil().exp2()
    fp = (groups / scale).to(torch.float8_e4m3fn)
    return torch.cat(((fp.float() * scale).flatten(-2).bfloat16(), value[..., 448:]), -1)


def check_index_packing(original, packed, scales):
    source = original.reshape(-1, 128)
    packed, scales = packed.reshape(-1, 64), scales.reshape(-1, 4)
    for first in range(0, len(source), 4096):
        rows = slice(first, first + 4096)
        _check_index_packing_chunk(source[rows], packed[rows], scales[rows])


def _check_index_packing_chunk(original, packed, scales):
    groups = original.double().reshape(-1, 4, 32)
    # For m * 2**k, 0.5 <= m < 1, the 6 * 2**(k-3) cutoff is exactly
    # m = 0.75. A rounded log2 just above an integer would raise the scale.
    m, k = torch.frexp(groups.abs().amax(-1).clamp_min(6. * (2. ** -126)))
    exp = (k - 3 + (m > .75).int()).double()
    torch.testing.assert_close(scales.reshape(-1, 4), (exp + 127).byte(), atol=0, rtol=0)
    magnitude = (groups / exp.exp2().unsqueeze(-1)).abs()
    # Threshold comparison assigns half-way values to the even adjacent code.
    code = torch.zeros_like(magnitude, dtype=torch.uint8)
    for i, threshold in enumerate((.25, .75, 1.25, 1.75, 2.5, 3.5, 5.)):
        code += (magnitude >= threshold if i % 2 else magnitude > threshold).byte()
    code |= torch.signbit(groups).byte() * 8
    code = code.reshape(-1, 128)
    torch.testing.assert_close(packed.reshape(-1, 64), code[:, ::2] | code[:, 1::2] << 4,
                               atol=0, rtol=0)


class Batch:
    def __init__(self, batch, length, seed, rows=128, compact=False):
        self.batch, self.rows, self.length = batch, rows, length
        self.first, self.nkeys = length - rows, length // 4
        # All chunk queries can address the union of their causal sliding windows.
        earliest = max(0, self.first + 1 - ref.WINDOW)
        self.main_start = earliest // ref.PAGE * ref.PAGE if compact else 0
        self.nr = batch * rows
        self.prep = Prepared(batch, rows, self.first, seed,
                             model_seed=seed + 1_000_000 if compact else None)
        def storage(shape, dtype=torch.uint8):
            return torch.empty(shape, device="cuda", dtype=dtype)
        self.k = storage((batch * self.nkeys, 64))
        self.ks = storage((batch * self.nkeys, 4))
        # Each compact fixture generates the same request from the same stream at either batch size.
        requests_per_draw = 1 if compact else batch
        for b in range(0, batch, requests_per_draw):
            n = requests_per_draw * self.nkeys
            keys = torch.randn((requests_per_draw, self.nkeys, 128), device="cuda",
                               dtype=torch.bfloat16, generator=ref.gen(seed + 101 + 97 * b))
            start = b * self.nkeys
            pack_index[(n,)](keys, self.k[start:start + n], self.ks[start:start + n],
                             self.nkeys, self.nkeys, 0)
        del keys
        self.q_index = storage((self.nr, 64, 64))
        self.qs = storage((self.nr, 64, 4))
        self.history = []
        self.tables, self.pools = [], []
        for items, start, salt in [(length, self.main_start, 11), (self.nkeys, 0, 13)]:
            first_page = start // ref.PAGE
            total_pages = triton.cdiv(items, ref.PAGE)
            resident_pages = total_pages - first_page
            table = torch.full((batch, total_pages), -1, device="cuda", dtype=torch.int32)
            pool = storage((batch * resident_pages, 1, ref.PAGE, 584))
            history = []
            for b in range(batch):
                base = b * resident_pages
                page_map, _, logical = ref.cache_pool(
                    items - start, seed + salt + b * 97, pool[base:base + resident_pages],
                    oracle_device="cpu" if compact else "cuda")
                table[b, first_page:] = page_map + base
                history.append(logical)
            self.tables.append(table)
            self.pools.append(pool)
            self.history.append(history)
        self.qb = ref.int32(*(r * rows for r in range(batch + 1)))
        self.kb = ref.int32(*(r * self.nkeys for r in range(batch + 1)))
        self.offset = torch.full((batch,), self.first, device="cuda", dtype=torch.int64)
        self.ids, self.counts, self.local, self.extra, self.lens = ref.allocated(self.nr)
        self.out = storage((self.nr, 1, 64, 512), torch.bfloat16)
        self.workspace = storage((128 * 1024**2,))

    def fixture_fingerprints(self):
        """Hash shared parameters and request-zero inputs of a freshly built compact fixture."""
        prep = self.prep
        model = [prep.q_a, prep.q_b, prep.kv, prep.q_index, prep.head_weights, prep.sink]
        model.extend(prep.gains.values())
        for weights, _, bias in prep.compressors.values():
            model.extend((weights, bias))
        history = self.first // 4
        return dict(
            model_sha256=digest(*model),
            request0_hidden_sha256=digest(prep.hidden[:self.rows]),
            request0_previous_hidden_sha256=digest(prep.request0_previous_hidden),
            request0_historical_index_sha256=digest(self.k[:history], self.ks[:history]),
            request0_kv_sha256=digest(self.tables[0][0], self.pools[0][:len(self.pools[0]) // self.batch],
                                      self.tables[1][0], self.pools[1][:len(self.pools[1]) // self.batch]),
        )

    def prepare(self):
        q, local, extra, index_q, new_k, weights = self.prep.run()
        pack_index[(self.nr * 64,)](index_q, self.q_index, self.qs, self.nr * 64, self.nr * 64, 0)
        pack_index[(self.nr // 4,)](new_k, self.k, self.ks, self.rows // 4,
                                    self.nkeys, self.first // 4)
        for x, table, pool, first, rows in zip(
            (local, extra), self.tables, self.pools, (self.first, self.first // 4),
            (self.rows, self.rows // 4), strict=True
        ):
            append_cache[(self.batch * rows,)](x, table, pool, rows, table.shape[1], first)
        return q, weights

    def select(self, weights, scores=None):
        dsa_indexer_det_topk(
            self.q_index, self.k, weights, self.qb, self.kb, top_k=512, backend="sm120",
            ratio=4, q_causal_offsets=self.offset, max_seqlen_k=self.nkeys,
            k_scale=self.ks.view(torch.int32).squeeze(-1), q_scale=self.qs.view(torch.int32).squeeze(-1),
            indices=self.ids, scores=scores, return_scores=scores is not None)

    def score(self, weights, scores=None):
        self.select(weights, scores)
        ref.count_ids[(self.nr,)](self.ids, self.counts, 512)

    def count_and_map(self):
        ref.count_ids[(self.nr,)](self.ids, self.counts, 512)
        self._map()

    def _map(self):
        mp, ep = self.tables
        map_batch[(self.nr,)](self.ids, self.counts, mp, ep, self.local, self.extra, self.lens,
                              self.rows, self.first, mp.shape[1], ep.shape[1])

    def consume(self, q):
        self._map()
        self.attend(q)

    def attend(self, q):
        trtllm_batch_decode_sparse_mla_dsv4(
            query=q, swa_kv_cache=self.pools[0], workspace_buffer=self.workspace,
            sparse_indices=self.local, compressed_kv_cache=self.pools[1], swa_topk_lens=self.lens,
            extra_sparse_indices=self.extra, extra_sparse_topk_lens=self.counts, out=self.out,
            bmm1_scale=512**-0.5, sinks=self.prep.sink, backend="sparse", kv_layout="HND",
            kv_cache_format="fp8")

    def full(self):
        q, weights = self.prepare()
        self.select(weights)
        self.count_and_map()
        self.attend(q)

    def validate(self, *, collector=None):
        self.full()
        q, local, extra, ixq, ixk, weights = self.prep.run()
        check_index_packing(ixq, self.q_index, self.qs)
        kr = self.k.view(self.batch, self.nkeys, 64)[:, self.first // 4:]
        ks = self.ks.view(self.batch, self.nkeys, 4)[:, self.first // 4:]
        check_index_packing(ixk, kr, ks)
        del ixq, ixk
        actual = self.out
        scores = torch.empty_like(self.ids, dtype=torch.float32)
        selected = self.ids.clone()
        self.score(weights, scores)
        torch.testing.assert_close(self.ids, selected, rtol=0, atol=0)
        results = []
        for b in range(self.batch):
            r = slice(b * self.rows, (b + 1) * self.rows)
            k = slice(b * self.nkeys, (b + 1) * self.nkeys)
            x = dict(q=self.q_index[r], q_scales=self.qs[r], k=self.k[k], k_scales=self.ks[k],
                     weights=weights[r])
            arithmetic = {}
            ref.check_index(x, self.ids[r], self.counts[r], scores[r], self.first, arithmetic,
                            collector=collector if b == 0 else None)
            trace = ref.verify_map(self.ids[r], self.counts[r], self.tables[0][b], self.tables[1][b],
                                   self.local[r], self.extra[r], self.lens[r], self.first)
            for logical, raw, first, start, table, pool in zip(
                    self.history, (local, extra), (self.first, self.first // 4),
                    (self.main_start, 0), self.tables, self.pools, strict=True):
                rounded = rounded_cache(raw[b])
                logical[b][first - start:first - start + len(rounded)].copy_(rounded)
                # Check every new slot even when the selector does not consume it.
                token = torch.arange(first, first + len(rounded), device="cuda")
                data = pool.view(-1, 64 * 584)[table[b, token // 64].long()]
                payload = data.gather(1, (token % 64)[:, None] * 576 +
                                      torch.arange(576, device="cuda"))
                footer = data.gather(1, 64 * 576 + (token % 64)[:, None] * 8 +
                                     torch.arange(8, device="cuda"))
                fp8 = payload[:, :448].contiguous().view(torch.float8_e4m3fn).float().view(-1, 7, 64)
                unpacked = torch.cat(((fp8 * (footer[:, :7].float() - 127).exp2()[:, :, None])
                                      .flatten(1).bfloat16(),
                                      payload[:, 448:].contiguous().view(torch.bfloat16)), -1)
                torch.testing.assert_close(unpacked, rounded, rtol=0, atol=0)
                assert not footer[:, 7].any()
            error = ref.attention_oracle(
                q[r], self.history[0][b].to(q.device), self.history[1][b].to(q.device),
                trace, actual[r], self.prep.sink, fp8_weight_check=True, main_start=self.main_start)
            results.append(dict(rows=self.rows, ids_sha256=digest(self.ids[r]),
                                selected_score_bits_sha256=digest(scores[r]),
                                slots_sha256=digest(self.extra[r]), output_sha256=digest(actual[r]),
                                unique_winner_lists=len({tuple(t["global_ids"]) for t in trace}),
                                selected_incoming=int((self.ids[r] >= self.first // 4).sum()),
                                index_arithmetic=arithmetic, attention=error))
        assert len({v["ids_sha256"] for v in results}) == self.batch
        assert all(v["unique_winner_lists"] == self.rows for v in results)
        return results

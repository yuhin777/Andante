"""Prepared DSA batches with a single ragged index call and batch-wide consumer grids.

The fixture materializes ready operands in the layout a serving system would
allocate before preparation. IDs, address translations and attention outputs
are regenerated in the captured path. No consumer reads a fixture's results.
"""

from pathlib import Path
import sys

import torch
import triton
import triton.language as tl
from flashinfer.dsa_indexer import dsa_indexer_det_topk
from flashinfer.mla import SparseMLASm120Wrapper

from operator_input import LENGTHS, ROWS, SHAPES

package = Path(__file__).resolve().with_name("package4")
if package.is_dir() and str(package) not in sys.path:
    sys.path.insert(0, str(package))

from dsa import sparse_mla_kernel
from dsa_sglang import load_upstream

_sglang = load_upstream()
_prefill = _sglang._sparse_mla_prefill_kernel


@triton.jit
def _map(ids, slots, N: tl.constexpr, Q: tl.constexpr, K: tl.constexpr,
         RATIO: tl.constexpr, LOCAL: tl.constexpr, WIDTH: tl.constexpr,
         FLAT: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    # Local causal coordinates restart at every private request.
    visible = N - Q + row % Q + 1
    bound = (visible - LOCAL) // RATIO
    remote = tl.minimum(K, bound) * RATIO
    group = tl.load(ids + row * K + col // RATIO, mask=col < remote, other=0)
    slot = tl.where(col < remote, group * RATIO + col % RATIO,
                    tl.where(col < remote + visible - bound * RATIO,
                             bound * RATIO + col - remote, -1))
    if FLAT:
        slot = tl.where(slot >= 0, slot + (row // Q) * N, -1)
    tl.store(slots + row * WIDTH + col, slot)


@triton.jit
def _private_kv(bases, Q: tl.constexpr):
    # The full BF16 pool would exceed 2^31 elements at B=8, 512 Ki.
    # Select a 64-bit base before indexing. Each local row times 576 is
    # bounded by 1 Mi * 576 elements and never spans a second request.
    address = tl.load(bases + tl.program_id(0) // Q)
    return tl.multiple_of(address.to(tl.pointer_type(tl.bfloat16)), 16)


@triton.jit
def _sink_attention(q, bases, slots, sink, out, Q: tl.constexpr,
                    HEADS: tl.constexpr, SCALE: tl.constexpr):
    sparse_mla_kernel(q, _private_kv(bases, Q), slots, sink, out,
                      HEADS, 64, 2176, SCALE, True, 16, 32)


@triton.jit
def _bf16_attention(q, bases, ids, lengths, out, scale, topk,
                    Q: tl.constexpr, HEADS: tl.constexpr, BN: tl.constexpr):
    # The pinned base kernel addresses t * 32 heads from its arguments.
    # Add the rest of the row stride and the head partition here. One CTA
    # writes its 32 heads directly into the final [B*Q, heads, 512] tensor.
    t = tl.program_id(0).to(tl.int64)
    offset = t * (HEADS - 32) + tl.program_id(1) * 32
    _prefill(q + offset * 576, _private_kv(bases, Q), ids, lengths,
             out + offset * 512, scale, topk, 32, 32, 576, 512, BN, False)


class BatchedDSA:
    """All requests have the same geometry and independent, prepared prefixes."""

    def __init__(self, ops):
        b = len(ops)
        if not 1 <= b <= 8:
            raise ValueError("Expected one to eight prepared requests")
        first = ops[0]
        self.name, self.n, self.c = first.name, first.length, first.c
        c, n, dev = self.c, self.n, first.q.device
        if (self.name not in SHAPES or n not in LENGTHS
                or any((x.name, x.length, x.c, x.q.device) != (self.name, n, c, dev) for x in ops)
                or len({x.record["seed"] for x in ops}) != b
                or any(x.record["weights_sha256"] != first.record["weights_sha256"] for x in ops)
                or len({x.kv.data_ptr() for x in ops}) != b
                or any(not x.kv.is_contiguous() or x.kv.data_ptr() % 32 for x in ops)):
            raise ValueError("Incompatible DSA geometry or non-private KV storage")
        self.batch, self.rows, self.nr = b, ROWS, b * ROWS
        self.flat = self.name in ("glm", "mistral", "ax")

        def resident(attr):
            values = [getattr(x, attr) for x in ops]
            return values[0] if b == 1 else torch.cat(values)

        self.q, self.qs = resident("q"), resident("qs")
        self.k, self.ks = resident("k"), resident("ks")
        self.weights, self.query = resident("weights"), resident("query")
        self.nkeys = n // c.ratio
        self.cuq = torch.arange(b + 1, device=dev, dtype=torch.int32) * ROWS
        self.cuk = torch.arange(b + 1, device=dev, dtype=torch.int32) * self.nkeys
        self.offset = torch.full((b,), n - ROWS - c.local, device=dev, dtype=torch.int64)
        self.ids = torch.empty((self.nr, c.k), device=dev, dtype=torch.int32)
        self.output = self.query.new_empty((self.nr, c.heads, 512))
        self.has_map = bool(c.local or c.ratio > 1)
        self.width = 2176 if self.has_map else c.k
        self.slots = (self.ids.new_empty((self.nr, self.width))
                      if self.has_map or (self.flat and b > 1) else self.ids)
        self.sink = first.p["sink"] if c.local else None

        if self.flat:
            # Prepacked 64-token pages. FlashInfer SM120 prefill multiplies
            # the int32 physical slot (< 2^23) by the row stride in size_t.
            kv = resident("kv")
            self.kvs = kv.split(n)
            self.pool = kv.view(-1, 64, 1, kv.shape[-1])
            self.lengths = torch.cat([x.consumer.lengths for x in ops])
            self.lse = torch.empty((self.nr, c.heads), device=dev, dtype=torch.float32)
            self.runner = SparseMLASm120Wrapper(
                max_num_tokens=self.nr, max_num_heads=c.heads,
                kv_scale_format="arbitrary_fp32" if c.ratio == 4 else "auto",
                device=dev, backend="sparse")
        else:
            self.kvs = [x.kv for x in ops]
            self.bases = torch.tensor([x.data_ptr() for x in self.kvs], device=dev, dtype=torch.int64)
            if self.sink is None:
                if any(x.consumer.chunk != 32 for x in ops):
                    raise ValueError("Expected the validated 32-head SGLang partition")
                self.lengths = torch.cat([x.consumer.counts for x in ops])
                self.bn, self.stages = _sglang._FIT_TILE[("base", 32, 0, dev.index)]
                self.warps = first.consumer.config[1]

        self.inputs, self.results = [], []
        for i in range(b):
            r = slice(i * ROWS, (i + 1) * ROWS)
            k = slice(i * self.nkeys, (i + 1) * self.nkeys)
            inputs = [self.q[r], self.qs[r], self.k[k], self.ks[k], self.weights[r],
                      self.query[r], self.kvs[i]]
            if self.sink is not None:
                inputs.append(self.sink)
            self.inputs.append(inputs)
            self.results.append([self.ids[r], *([self.slots[r]] if self.has_map else []),
                                 self.output[r]])

    def index(self, scored=False):
        c = self.c
        return dsa_indexer_det_topk(
            self.q, self.k, self.weights, self.cuq, self.cuk, top_k=c.k, ratio=c.ratio,
            q_causal_offsets=self.offset, max_seqlen_k=self.nkeys, indices=self.ids,
            k_scale=self.ks.view(torch.int32).squeeze(-1),
            q_scale=self.qs.view(torch.int32).squeeze(-1), backend="sm120", return_scores=scored)

    def mapping(self):
        if self.slots is not self.ids:
            c = self.c
            _map[(self.nr, self.width // 128)](
                self.ids, self.slots, self.n, ROWS, c.k, c.ratio, c.local, self.width, self.flat)

    def attention(self):
        c = self.c
        if self.flat:
            self.runner.run(self.query, self.pool, self.slots, self.output, c.scale,
                            topk_length=self.lengths, out_lse=self.lse)
        elif self.sink is not None:
            _sink_attention[(self.nr, c.heads // 16)](
                self.query, self.bases, self.slots, self.sink, self.output, ROWS,
                c.heads, c.scale, num_warps=4, num_stages=1)
        else:
            _bf16_attention[(self.nr, c.heads // 32)](
                self.query, self.bases, self.ids, self.lengths, self.output, c.scale, c.k,
                ROWS, c.heads, self.bn, num_warps=self.warps, num_stages=self.stages)

    def canonical_results(self):
        """Undo the physical page base for offline verification only."""
        if not self.flat or self.slots is self.ids:
            return self.results
        rows = []
        visible = torch.arange(self.n - ROWS + 1, self.n + 1,
                               dtype=torch.int32, device=self.ids.device)[:, None]
        for i, result in enumerate(self.results):
            ids, *_, output = result
            slots = self.slots[i * ROWS:(i + 1) * ROWS]
            base = i * self.n
            # Reject the preceding request's last token before it can alias
            # sentinel -1, and check the row's causal upper bound.
            if ((slots != -1) & ((slots < base) | (slots >= base + visible))).any():
                raise ValueError("DSA slot outside its request's visible prefix")
            local = torch.where(slots == -1, slots, slots - base)
            if self.has_map:
                rows.append([ids, local, output])
            else:
                torch.testing.assert_close(local, ids, rtol=0, atol=0)
                rows.append([ids, output])
        return rows

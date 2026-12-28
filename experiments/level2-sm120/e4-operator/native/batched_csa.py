"""Run a prepared CSA batch with private causal histories and one sparse MLA grid."""

import torch


class BatchedCSA:
    def __init__(self, ops):
        from flashinfer.mla import SparseMLASm120Wrapper
        from reference import allocated

        self.batch = len(ops)
        if not ops or len({op.record["seed"] for op in ops}) != self.batch:
            raise ValueError("Expected distinct CSA requests")
        cases = [op.case for op in ops]
        c = cases[0]
        if any(op.record["workload"] != "csa" or
               op.record["weights_sha256"] != ops[0].record["weights_sha256"] or
               (op.case.batch, op.case.length, op.case.rows, op.case.main_start) !=
               (1, c.length, c.rows, c.main_start) for op in ops):
            raise ValueError("Incompatible prepared CSA inputs")
        self.rows, self.first, self.nkeys = c.rows, c.first, c.nkeys
        self.nr = self.batch * self.rows
        self.sink = c.prep.sink

        # Materialize the resident input layout once. Each segment could be
        # written directly by preparation. No selected ID or output is imported.
        def join(values):
            return values[0] if self.batch == 1 else torch.cat(values)

        self.q_index = join([x.q_index for x in cases])
        self.qs = join([x.qs for x in cases])
        self.k = join([x.k for x in cases])
        self.ks = join([x.ks for x in cases])
        self.weights = join([op.weights for op in ops])
        self.query = join([op.query for op in ops])
        self.qb = c.qb.new_tensor([r * self.rows for r in range(self.batch + 1)])
        self.kb = c.kb.new_tensor([r * self.nkeys for r in range(self.batch + 1)])
        self.offset = join([x.offset for x in cases])

        # Local and compressed KV have independent page number spaces. Keep
        # the original permutation and the compact local table's absent pages.
        self.pages = [len(pool) for pool in c.pools]
        self.pools, self.tables = [], []
        for i, pages in enumerate(self.pages):
            self.pools.append(join([x.pools[i] for x in cases]))
            self.tables.append(join([torch.where(x.tables[i] < 0, x.tables[i],
                                                 x.tables[i] + r * pages)
                                     for r, x in enumerate(cases)]))

        self.ids, self.counts, self.local, self.extra, self.lens = allocated(self.nr)
        self.output = c.out.new_empty((self.nr, *c.out.shape[1:]))
        self.lse = ops[0].lse.new_empty((self.nr, *ops[0].lse.shape[1:]))
        self.runner = SparseMLASm120Wrapper(max_num_tokens=self.nr, max_num_heads=64,
                                           device=self.ids.device, backend="sparse")
        # Writable views for poisoning and post-replay verification.
        self.results = [list(parts) for parts in zip(
            *(x.split(self.rows) for x in (self.ids, self.local, self.extra, self.output, self.lse)),
            strict=True)]

    def index(self, scored=False):
        from flashinfer.dsa_indexer import dsa_indexer_det_topk

        return dsa_indexer_det_topk(
            self.q_index, self.k, self.weights, self.qb, self.kb, top_k=512, backend="sm120",
            ratio=4, q_causal_offsets=self.offset, max_seqlen_k=self.nkeys,
            k_scale=self.ks.view(torch.int32).squeeze(-1),
            q_scale=self.qs.view(torch.int32).squeeze(-1), indices=self.ids, return_scores=scored)

    def mapping(self):
        from batch import map_batch
        from reference import count_ids

        count_ids[(self.nr,)](self.ids, self.counts, 512)
        mp, ep = self.tables
        map_batch[(self.nr,)](self.ids, self.counts, mp, ep, self.local, self.extra, self.lens,
                              self.rows, self.first, mp.shape[1], ep.shape[1])

    def attention(self):
        self.runner.run(self.query, self.pools[0], self.local, self.output, 512**-.5,
                        topk_length=self.lens, attn_sink=self.sink, extra_kv_cache=self.pools[1],
                        extra_indices=self.extra, extra_topk_length=self.counts, out_lse=self.lse,
                        lse_scale=1.)

    @staticmethod
    def _unbase(values, request, span):
        # Validation only. Reject cross-request aliases before subtracting a
        # base, including a preceding request's final slot aliasing sentinel -1.
        base = request * span
        if ((values != -1) & ((values < base) | (values >= base + span))).any():
            raise ValueError("CSA address outside its request's KV pool")
        return torch.where(values == -1, values, values - base)

    @property
    def inputs(self):
        """Reconstruct _CSA.inputs for an untimed digest of each resident request."""
        result = []
        for r in range(self.batch):
            q = slice(r * self.rows, (r + 1) * self.rows)
            k = slice(r * self.nkeys, (r + 1) * self.nkeys)
            pools = [pool[r * n:(r + 1) * n] for pool, n in zip(self.pools, self.pages, strict=True)]
            tables = [self._unbase(table[r:r + 1], r, n)
                      for table, n in zip(self.tables, self.pages, strict=True)]
            result.append([self.q_index[q], self.qs[q], self.k[k], self.ks[k],
                           self.weights[q], self.query[q], *pools, self.sink, *tables])
        return result

    def canonical_results(self):
        """Undo physical slot bases outside timing. IDs, output and LSE stay views."""
        return [[ids, self._unbase(local, r, 64 * self.pages[0]),
                 self._unbase(extra, r, 64 * self.pages[1]), output, lse]
                for r, (ids, local, extra, output, lse) in enumerate(self.results)]

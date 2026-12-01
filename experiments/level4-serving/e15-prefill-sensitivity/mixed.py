"""Counterfactual component times for the pinned single-rank DSA deployment."""
from copy import copy
from types import SimpleNamespace


def record_dispatch_config(serving):
    pad = serving._pad_dp_round

    def pad_and_record(round_batches, configs):
        for instance, (batch, _) in round_batches.items():
            batch.e15_dispatch = configs[instance]["cudagraph"]
        return pad(round_batches, configs)

    serving._pad_dp_round = pad_and_record


def component_times(batch, side):
    from serving import __main__ as serving
    from serving.core import trace_generator as tg

    db = tg._perf_db_cache[("RTXPRO6000", batch.model, "fp8")]
    view = copy(batch)
    if side == "prefill":
        view.decode_k_list = []
        view.q_list = batch.prefill_q_list
    elif side == "decode":
        view.prefill_q_list = []
        view.prefill_k_list = []
        view.q_list = [1] * len(batch.decode_k_list)
    if side != "mixed":
        view.total_len = sum(view.q_list)
        serving._pad_dp_round({0: (view, 0)}, {0: {"cudagraph": batch.e15_dispatch}})
    ctx = SimpleNamespace(perf_db=db, num_speculative_tokens=0, enable_attn_offloading=False)
    geom = tg._build_batch_ctx(view, ctx)
    times = {"indexer_glue": tg._lookup_dense(db, "indexer_glue", 1, view.total_len)}
    for name in ("indexer", "attention"):
        times[name] = tg._lookup_attention_with_skew(
            db, 1, geom.prefill_chunk, tg._prefill_key_for(db, geom, name),
            geom.n_decode, geom.kv_decode_mean, geom.kv_decode_max,
            geom.kv_decode_min, name, geom.decode_q_len)
    return times

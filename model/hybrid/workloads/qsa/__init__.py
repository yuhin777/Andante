"""Qwen3.8-Flash-Next QSA: FP8 block indexer plus 4-token block-sparse attention.

The workload runs through the common engine. It builds two dependent
`OperatorStage`s and evaluates them with `execute_dag`; nothing here is a
closed-form timing formula. It follows the structure of the DSA workload.

Two stages, matching the vLLM SM100 prefill path at commit 3a0b7f1:

1. `indexer` - `_qsa_mqa_paged_prefill_kernel` scores every visible compressed
   key (one per `compress_ratio` raw tokens) with the index heads, as an FP8
   tensor-core matmul (`fp8_k32`) with FP32 accumulation on SM100. Then
   `qsa_select_paged_prefill` selects `token_topk // compress_ratio` blocks per
   query and writes `block_indices`.
2. `attention` - FlashInfer's `QTokenKvBlockSparsePagedTSWrapper` consumes
   `block_indices` and the block table, and attends over the raw BF16 K/V of
   the selected 4-token blocks plus the visible tail of the open group. The
   gather's transaction amplification comes from
   `cache_sim.analyze_access_pattern` applied to the paged-cache geometry, not
   from a hand-written factor.

Sources (all opened while writing this module):

- Model config, `text_config`
  (https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/raw/main/config.json):
  `num_attention_heads` 24, `num_key_value_heads` 2, `head_dim` 256,
  `indexer_n_heads` 4, `indexer_head_dim` 128, `indexer_kv_heads` 1,
  `indexer_compress_ratio` 4, `indexer_budget` 2048.
- Indexer module (`token_topk = config.indexer_budget`,
  `compress_ratio = config.indexer_compress_ratio`, FP8 e4m3 compressed key
  cache when `indexer_kv_dtype == "fp8"`):
  https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/models/qwen4_exp/nvidia/qsa_indexer.py
- Indexer ops (`_qsa_mqa_paged_prefill_kernel`, `BLOCK_N = 64`,
  `tl.dot(keys, query, out_dtype=tl.float32)`, the block-indices shape
  `(q.shape[0], token_topk // compress_ratio)`, gvr_2 "-1-fills" short rows,
  `expand_qsa_block_indices` expands `min(visible_blocks, BLOCK_TOPK)` blocks
  and the causal tail from `((query_position + 1) // COMPRESS_RATIO) *
  COMPRESS_RATIO`):
  https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
- SM100 attention call (`kv_cache.shape == (blocks, num_kv_heads, page_size,
  row)` with `head_dim = row // 2`, K and V packed side by side in the row;
  `wrapper.run(query, (k_cache, v_cache), block_table, block_indices, ...)`;
  "FlashInfer loads whole blocks"):
  https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/models/qwen4_exp/nvidia/ops/qsa_flashinfer.py

CTA mapping (model simplification, not part of the published kernels): the
queries are grouped into CTAs of `_QUERIES_PER_CTA`, so the CTA count stays
tractable and the pool model can express reuse among queries that share a CTA.
The attention stage further splits each query group by KV head, so one
attention CTA reads exactly one KV head and serves that head's query-head
group. KV heads occupy disjoint regions of the paged cache, so the split does
not hide any reuse.

Known omissions, each a modelling choice rather than a fitted correction:
the FP32 logits workspace round trip between scoring and Top-k, the read of
the FP8 compressed key cache by the indexer, and the indexer's page-table
loads are not charged, matching the DSA workload. The partial tail block is
counted at token granularity, although the source notes that FlashInfer loads
whole blocks; the issued tail bytes can therefore be up to
`(block_tokens - 1)` raw tokens per KV head higher on hardware.
"""

from ...cache_sim import AccessPattern, analyze_access_pattern
from ...core import Prediction
from ...hardware_model import BoardConfig
from ...sim import OperatorStage, execute_dag

# Qwen3.8-Flash-Next-FP8 config.json (`text_config`) keys, cited above.
_INDEX_HEADS = 4         # indexer_n_heads
_INDEX_HEAD_DIM = 128    # indexer_head_dim
_BLOCK_TOKENS = 4        # indexer_compress_ratio
# token_topk // compress_ratio = indexer_budget // indexer_compress_ratio
# = 2048 // 4, the `block_indices` width asserted in qsa_select_paged_prefill.
_TOP_K_BLOCKS = 512
_ATTN_HEADS = 24         # num_attention_heads
_KV_HEADS = 2            # num_key_value_heads
_HEAD_DIM = 256          # head_dim
# Main K/V are BF16 (doc/workloads.md; qsa_flashinfer.py accepts a BF16 cache
# and also a uint8 cache viewed as float8_e4m3fn, so 1 is a valid override).
_KV_ELEM_BYTES = 2
# Not confirmed from a published source: the dtype of `block_indices` is not
# stated in qsa_indexer.py. The -1 fill implies a signed type; int32 assumed.
_INDEX_BYTES = 4
# The logits kernel tiles the compressed-key columns by BLOCK_N = 64
# (`_prefill_logits` in ops/qsa_indexer.py), so the MMA covers whole tiles.
_LOGITS_TILE_COLUMNS = 64
# Not from a published source. These keep the simulated CTA count small, as in
# the DSA workload; they are the CTA-grouping simplification described above.
_THREADS_PER_CTA = 128
_QUERIES_PER_CTA = 64


def _pos_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _ceil_div(a, b):
    return (a + b - 1) // b


_OPTIONAL_INPUTS = {
    "index_heads", "index_head_dim", "block_tokens", "top_k_blocks",
    "attn_heads", "kv_heads", "head_dim", "kv_elem_bytes",
}


def evaluate(hardware, calibration, inputs):
    """Evaluate one QSA prefill case through the common DAG engine.

    Request schema:
        inputs = {
            "queries": <positive int>,        # queries scored and attended
            "history_tokens": <positive int>, # visible raw history per query
            # Optional, defaulting to the Qwen3.8-Flash-Next-FP8 configuration
            # (see the module docstring for the config.json keys):
            "index_heads": 4, "index_head_dim": 128, "block_tokens": 4,
            "top_k_blocks": 512, "attn_heads": 24, "kv_heads": 2,
            "head_dim": 256, "kv_elem_bytes": 2,
        }

    Every query sees the same `history_tokens` (model simplification; in a
    causal prefill the visible history differs per query position). The
    history splits into `history_tokens // block_tokens` full blocks, which the
    indexer scores, and a visible tail of `history_tokens % block_tokens` raw
    tokens, which attention always reads. `history_tokens` must cover at least
    one full block. With fewer full blocks than `top_k_blocks`, every visible
    block is selected: gvr_2 "-1-fills" the remaining columns and
    `expand_qsa_block_indices` expands `min(visible_blocks, BLOCK_TOPK)`
    blocks (ops/qsa_indexer.py, cited in the module docstring).

    Calibration schema: the standard `execute_dag` card plus
    `topk_cycles_per_elem`, which the `radix_topk` selection service requires.
    """
    if hardware.name != "rtx5090":
        raise ValueError(f"QSA workload currently supports RTX 5090 only, got {hardware.name!r}")
    required = {"queries", "history_tokens"}
    if not required <= set(inputs) <= required | _OPTIONAL_INPUTS:
        raise ValueError(f"Unexpected inputs keys: {set(inputs)}")
    queries = _pos_int(inputs["queries"], "queries")
    history = _pos_int(inputs["history_tokens"], "history_tokens")
    index_heads = _pos_int(inputs.get("index_heads", _INDEX_HEADS), "index_heads")
    index_dim = _pos_int(inputs.get("index_head_dim", _INDEX_HEAD_DIM), "index_head_dim")
    block_tokens = _pos_int(inputs.get("block_tokens", _BLOCK_TOKENS), "block_tokens")
    top_k_blocks = _pos_int(inputs.get("top_k_blocks", _TOP_K_BLOCKS), "top_k_blocks")
    attn_heads = _pos_int(inputs.get("attn_heads", _ATTN_HEADS), "attn_heads")
    kv_heads = _pos_int(inputs.get("kv_heads", _KV_HEADS), "kv_heads")
    head_dim = _pos_int(inputs.get("head_dim", _HEAD_DIM), "head_dim")
    kv_elem_bytes = _pos_int(inputs.get("kv_elem_bytes", _KV_ELEM_BYTES), "kv_elem_bytes")
    if attn_heads % kv_heads != 0:
        raise ValueError(f"attn_heads ({attn_heads}) must be a multiple of kv_heads ({kv_heads})")
    full_blocks, tail_tokens = divmod(history, block_tokens)
    if full_blocks == 0:
        raise ValueError(
            f"history_tokens ({history}) must cover at least one full block of {block_tokens} tokens"
        )
    selected_blocks = min(top_k_blocks, full_blocks)

    board = BoardConfig.from_hardware(hardware)
    for precision in ("fp8_k32", "bf16_k16"):
        if precision not in board.tensor_rates:
            raise ValueError(f"Precision {precision!r} is not supported by {hardware.name}")

    num_query_ctas = _ceil_div(queries, _QUERIES_PER_CTA)
    queries_per_cta = _ceil_div(queries, num_query_ctas)
    heads_per_kv = attn_heads // kv_heads

    # Indexer: one logit per (query, index head, compressed key), contracted
    # over `index_head_dim`, then a ReLU and a sum over heads
    # (`_qsa_mqa_paged_prefill_kernel`). Only full groups have a compressed
    # key; the logits width is the compressed length rounded up to the
    # BLOCK_N = 64 column tile, so the MMA covers the padded tile.
    logits_columns = _ceil_div(full_blocks, _LOGITS_TILE_COLUMNS) * _LOGITS_TILE_COLUMNS
    indexer_macs = queries_per_cta * index_heads * logits_columns * index_dim

    # Attention: one CTA per (query group, KV head). QK and PV each contract
    # `head_dim` over every attended raw token, once per query head of the
    # KV head's group.
    attended_tokens = selected_blocks * block_tokens + tail_tokens
    attention_qk_macs = queries_per_cta * heads_per_kv * attended_tokens * head_dim
    attention_pv_macs = attention_qk_macs

    # Paged KV layout from qsa_flashinfer.py: kv_cache is
    # [blocks, num_kv_heads, page_size, 2 * head_dim], K in the first half of
    # the row and V in the second. For one KV head, one raw token's K and V
    # are one contiguous row of 2 * head_dim elements, and consecutive tokens
    # of a page are consecutive rows. Assumption (not stated in the source):
    # the page size is a multiple of `block_tokens` and each page plane starts
    # on a block boundary, so a selected block is `block_tokens` contiguous
    # rows aligned to its own size. The visible tail is the first
    # `tail_tokens` rows of the open block.
    entry_bytes = 2 * head_dim * kv_elem_bytes
    block_bytes = entry_bytes * block_tokens
    gather = AccessPattern(
        entry_bytes=entry_bytes,
        tokens_per_block=block_tokens,
        alignment_bytes=block_bytes,
        sector_bytes=board.l2_sector_bytes,
        line_bytes=board.l2_line_bytes,
        num_selected_blocks=selected_blocks,
        tail_tokens=tail_tokens,
        total_pool_entries=full_blocks,
        sharing_queries=queries_per_cta,
        l2_capacity_bytes=board.l2_capacity_bytes,
    )
    geometry = analyze_access_pattern(gather)
    # Logical-to-physical page lookups: `wrapper.run` receives `block_table`
    # with `block_indices`, so every selected block (and the open tail block)
    # resolves its page through the table. This is the `page_map` transform.
    gather_blocks = selected_blocks + (1 if tail_tokens else 0)

    stages = [
        OperatorStage(
            name="indexer",
            launch_mode="kernel",
            threads_per_cta=_THREADS_PER_CTA,
            regs_per_thread=64,
            smem_bytes=32 * 1024,
            num_ctas=num_query_ctas,
            mma_flops=2 * indexer_macs,
            mma_precision="fp8_k32",
            # Not confirmed from a published source: the SM100 path uses
            # FlashInfer gvr_2 for k in (512, 1024, 2048), whose algorithm
            # ops/qsa_indexer.py does not state. `radix_topk` charges one
            # calibrated pass per candidate and assumes no merge stage.
            selection_rows=queries_per_cta,
            selection_candidates=full_blocks,
            selection_k=selected_blocks,
            selection_mode="radix_topk",
            # `block_indices` keeps `top_k_blocks` columns even when short
            # rows are -1-filled.
            write_bytes=queries_per_cta * top_k_blocks * _INDEX_BYTES,
            write_buffer="block_indices",
        ),
        OperatorStage(
            name="attention",
            after=("indexer",),
            launch_mode="kernel",
            threads_per_cta=_THREADS_PER_CTA,
            regs_per_thread=128,
            smem_bytes=64 * 1024,
            num_ctas=num_query_ctas * kv_heads,
            mma_flops=2 * (attention_qk_macs + attention_pv_macs),
            mma_precision="bf16_k16",
            sfu_ops=queries_per_cta * heads_per_kv * attended_tokens,
            index_rows=queries_per_cta,
            index_k=gather_blocks,
            index_mode="page_map",
            access_pattern=gather,
        ),
    ]

    summary = execute_dag(board, calibration, stages)
    complete = summary.complete_cycles

    prediction = Prediction(
        case=f"q{queries}_h{history}",
        design="qsa_dag",
        method="calibrated_dag_simulation",
        cycles={
            "complete": complete,
            "indexer": summary.stages["indexer"].cycles,
            "attention": summary.stages["attention"].cycles,
        },
    )
    attention = summary.stages["attention"]
    # Per-query gather numbers sum over the KV heads a query reads; each KV
    # head is one attention CTA with the geometry above.
    analysis = {
        "queries_per_cta": queries_per_cta,
        "num_query_ctas": num_query_ctas,
        "num_attention_ctas": num_query_ctas * kv_heads,
        "full_blocks": full_blocks,
        "selected_blocks": selected_blocks,
        "tail_tokens": tail_tokens,
        "logits_columns": logits_columns,
        "indexer_macs_per_cta": indexer_macs,
        "attention_macs_per_cta": attention_qk_macs + attention_pv_macs,
        "attention_qk_macs_per_cta": attention_qk_macs,
        "attention_pv_macs_per_cta": attention_pv_macs,
        "gather": {
            "raw_tokens_per_query": attended_tokens,
            "gather_blocks_per_query": gather_blocks,
            "kv_heads_read": kv_heads,
            "entry_bytes": entry_bytes,
            "block_bytes": block_bytes,
            "useful_bytes_per_query": geometry.useful_bytes_per_query * kv_heads,
            "issued_sectors_per_query": geometry.issued_sectors_per_query * kv_heads,
            "issued_sector_bytes_per_query":
                geometry.issued_sectors_per_query * board.l2_sector_bytes * kv_heads,
            "issued_lines_per_query": (geometry.issued_lines // queries_per_cta) * kv_heads,
            # From the geometry model, not recomputed from the byte counts.
            "sector_amplification": geometry.sector_amplification,
            "line_amplification": geometry.line_amplification,
            "issued_sector_bytes": attention.issued_sector_bytes,
            "useful_bytes": attention.useful_bytes,
        },
        "stages": {
            name: {
                "cycles": stage.cycles,
                "waves": stage.waves,
                "ctas": stage.ctas,
                "dram_read_bytes": stage.dram_read_bytes,
                "dram_write_bytes": stage.dram_write_bytes,
                "l2_hit_bytes": stage.l2_hit_bytes,
                "issued_sector_bytes": stage.issued_sector_bytes,
                "useful_bytes": stage.useful_bytes,
                "backpressure_stall_cycles": stage.backpressure_stall_cycles,
                "starvation_cycles": stage.starvation_cycles,
            }
            for name, stage in summary.stages.items()
        },
    }
    return [prediction], analysis

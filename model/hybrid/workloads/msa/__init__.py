"""MiniMax M3 MSA: FP4/FP8 block indexer, Top-k block selection, CSR inversion,
and BF16 sparse attention with a block-centric KV gather.

The workload runs through the common engine. It builds three dependent
`OperatorStage`s and evaluates them with `execute_dag`; nothing here is a
closed-form timing formula.

Three stages, matching the published MSA kernel split:

1. `indexer` — scores every visible 128-token history block with a lightweight
   MQA-style logits kernel, then selects the top-k blocks per query with the
   `two_stage_topk` service. Two indexer paths are supported:
   - `sm100_fp4` (default): the SM100 FP4 path with `nvfp4_k64` MMA. The
     index K cache is consumed as NVFP4 directly (72 bytes per token:
     64 E2M1 code bytes + 8 scale bytes for one 128-dim vector). Sources:
     MiniMax MSA fp4_indexer.py and README
     (https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/python/fmha_sm100/cute/src/sm100/fp4_indexer.py,
     .../cute/README.md).
   - `vllm_q8kv8`: vLLM's Q8KV8 prefill indexer with `fp8_k32` MMA. The NVFP4
     index cache (72 B/token) is first converted into an FP8 workspace
     (128 B/token, 128 tokens per page); the conversion read, write, and the
     FP8 re-read are charged as indexer read bytes. Source:
     https://github.com/vllm-project/vllm/blob/3a0b7f12c15e6f23ca96ba5010bfc79561d1d12d/vllm/models/minimax_m3/nvidia/indexer_nvfp4.py.
2. `csr` — inverts the per-query block indices (queries x k) into a CSR
   row-pointer and payload over blocks with the `invert_csr` index transform,
   enabling block-centric scheduling: one KV block load serves every query
   whose CSR row references it.
3. `attention` — BF16 sparse attention (QK and PV) over the selected blocks.
   The KV gather's transaction counts and cross-query reuse come from
   `cache_sim.analyze_access_pattern` applied to the entry geometry, not from
   a hand-written factor.

Geometry. MiniMax M3 is standard GQA, not MLA: `num_attention_heads` 64,
`num_key_value_heads` 4, `head_dim` 128 (Q, K, and V), from the published
config.json
(https://huggingface.co/MiniMaxAI/MiniMax-M3/raw/main/config.json). One query
spans all 64 attention heads, so a selected token's KV entry covers all 4 KV
heads: 4 * 128 * 2 = 1024 bytes in BF16, contiguous per token within a
128-token block (atten_fwd.py at the MSA commit above). QK and PV both
contract over head_dim = 128; the head count multiplies the FLOPs, not the
bytes gathered. The index side is MQA: 4 query-side index heads of dim 128
share one 128-dim index K vector per token (the 72-byte NVFP4 page width).

Block selection: `sparse_topk_blocks` 16 selected per query, plus
`sparse_init_block` 0 forced leading blocks and `sparse_local_block` 1 forced
trailing block (config.json keys above). Forced blocks are gathered and
attended on top of the Top-k, clamped to the visible history.

CTA mapping: the attention kernel launches one CTA per (GQA group, KV block,
query slice) work item (atten_fwd.py at the commit above). Grouping queries
into CTAs of `_QUERIES_PER_CTA` is a model simplification so the CTA count
stays tractable and the pool model can express reuse among queries that share
a CTA. It is not part of the published kernel, and neither is the per-query
split into partial-output CTAs that the real kernel uses for load balancing
large CSR rows and later reduces in a combine kernel; the model treats each
query as served by one attention CTA and omits the combine stage.
"""

from ...cache_sim import AccessPattern, analyze_access_pattern
from ...core import Prediction
from ...hardware_model import BoardConfig
from ...sim import OperatorStage, execute_dag

# MiniMax-M3 config.json keys, cited in the module docstring.
_ATTN_HEADS = 64              # num_attention_heads
_KV_HEADS = 4                 # num_key_value_heads
_HEAD_DIM = 128               # head_dim (Q, K, V)
_INDEX_HEADS = 4              # sparse_num_index_heads (query side, MQA over one shared K)
_INDEX_DIM = 128              # sparse_index_dim
_BLOCK_TOKENS = 128           # sparse_block_size
_TOPK_BLOCKS = 16             # sparse_topk_blocks
_INIT_BLOCKS = 0              # sparse_init_block; forced leading blocks
_LOCAL_BLOCKS = 1             # sparse_local_block; forced trailing blocks
# Not confirmed from a published source; model simplifications noted in the
# module docstring. Occupancy is insensitive to these values at the CTA counts
# used here.
_THREADS_PER_CTA = 128
_QUERIES_PER_CTA = 64
# Index K cache widths, per token. NVFP4 page: 64 E2M1 code bytes + 8 E4M3
# scale bytes for one 128-dim vector (vLLM indexer_nvfp4.py at the commit
# cited in the docstring, PAGE_SIZE 128). The Q8KV8 path's FP8 workspace is
# 128 bytes per token (128 x int8/float8).
_INDEX_K_NVFP4_BYTES_PER_TOKEN = 72
_VLLM_FP8_BYTES_PER_TOKEN = 128


def _pos_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonneg_int(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def evaluate(hardware, calibration, inputs):
    """Evaluate one MSA prefill case through the common DAG engine.

    Request schema:
        inputs = {
            "queries": <positive int>,        # queries scored and attended
            "history_tokens": <positive int>, # visible history per query
            # Optional, defaulting to the MiniMax-M3 configuration
            # (see the module docstring for the config.json keys):
            "block_tokens": 128, "top_k_blocks": 16, "init_blocks": 0,
            "local_blocks": 1, "attn_heads": 64, "kv_heads": 4,
            "head_dim": 128, "index_heads": 4, "index_dim": 128,
            "kv_entry_bytes": 1024,  # default: kv_heads * head_dim * 2
            "indexer_path": "sm100_fp4",  # or "vllm_q8kv8"
        }

    `history_tokens` must be at least `top_k_blocks * block_tokens`: every
    query selects that many full blocks.

    Calibration schema: the standard `execute_dag` card plus
    `topk_cycles_per_elem` (required by `two_stage_topk`) and
    `csr_cycles_per_elem` (required by `invert_csr`).
    """
    if hardware.name != "rtx5090":
        raise ValueError(f"MSA workload currently supports RTX 5090 only, got {hardware.name!r}")
    required = {"queries", "history_tokens"}
    optional = {"block_tokens", "top_k_blocks", "init_blocks", "local_blocks",
                "attn_heads", "kv_heads", "head_dim", "index_heads", "index_dim",
                "kv_entry_bytes", "indexer_path"}
    if not required <= set(inputs) <= required | optional:
        raise ValueError(f"Unexpected inputs keys: {set(inputs)}")
    queries = _pos_int(inputs["queries"], "queries")
    history = _pos_int(inputs["history_tokens"], "history_tokens")
    block_tokens = _pos_int(inputs.get("block_tokens", _BLOCK_TOKENS), "block_tokens")
    top_k = _pos_int(inputs.get("top_k_blocks", _TOPK_BLOCKS), "top_k_blocks")
    init_blocks = _nonneg_int(inputs.get("init_blocks", _INIT_BLOCKS), "init_blocks")
    local_blocks = _nonneg_int(inputs.get("local_blocks", _LOCAL_BLOCKS), "local_blocks")
    attn_heads = _pos_int(inputs.get("attn_heads", _ATTN_HEADS), "attn_heads")
    kv_heads = _pos_int(inputs.get("kv_heads", _KV_HEADS), "kv_heads")
    head_dim = _pos_int(inputs.get("head_dim", _HEAD_DIM), "head_dim")
    index_heads = _pos_int(inputs.get("index_heads", _INDEX_HEADS), "index_heads")
    index_dim = _pos_int(inputs.get("index_dim", _INDEX_DIM), "index_dim")
    # One selected token's BF16 KV entry: all kv_heads slices of head_dim.
    kv_bytes = _pos_int(
        inputs.get("kv_entry_bytes", kv_heads * head_dim * 2), "kv_entry_bytes"
    )
    indexer_path = inputs.get("indexer_path", "sm100_fp4")
    if indexer_path not in ("sm100_fp4", "vllm_q8kv8"):
        raise ValueError(f"indexer_path must be 'sm100_fp4' or 'vllm_q8kv8', got {indexer_path!r}")
    if attn_heads % kv_heads != 0:
        raise ValueError(f"attn_heads ({attn_heads}) must be divisible by kv_heads ({kv_heads})")
    num_blocks = (history + block_tokens - 1) // block_tokens
    if history < top_k * block_tokens:
        raise ValueError(
            f"history_tokens ({history}) must be at least top_k_blocks * block_tokens "
            f"({top_k} * {block_tokens} = {top_k * block_tokens})"
        )
    # Top-k plus the forced init and local blocks, clamped to the visible pool.
    selected_blocks = min(top_k + init_blocks + local_blocks, num_blocks)
    tokens_per_query = selected_blocks * block_tokens

    board = BoardConfig.from_hardware(hardware)
    # Required precisions: indexer (nvfp4_k64 or fp8_k32), attention (bf16_k16).
    indexer_prec = "nvfp4_k64" if indexer_path == "sm100_fp4" else "fp8_k32"
    for precision in (indexer_prec, "bf16_k16"):
        if precision not in board.tensor_rates:
            raise ValueError(f"Precision {precision!r} is not supported by {hardware.name}")

    num_ctas = (queries + _QUERIES_PER_CTA - 1) // _QUERIES_PER_CTA
    queries_per_cta = (queries + num_ctas - 1) // num_ctas

    # Indexer: one index-K dot product per (query, index head, token), so each
    # CTA streams the whole history's index K once and scores its queries
    # against it. The vLLM Q8KV8 path additionally pays the NVFP4 -> FP8
    # workspace conversion: read 72 B/token, write 128 B/token, re-read 128
    # B/token, all charged as indexer read bytes (model simplification: the
    # write is charged as a read-side transfer).
    indexer_macs = queries_per_cta * index_heads * history * index_dim
    per_token_index_bytes = _INDEX_K_NVFP4_BYTES_PER_TOKEN
    if indexer_path == "vllm_q8kv8":
        per_token_index_bytes += 2 * _VLLM_FP8_BYTES_PER_TOKEN
    indexer_read_bytes = history * per_token_index_bytes

    # Sparse attention: QK and PV contract over head_dim, once per attention
    # head, over the selected tokens of every query in the CTA. The KV side is
    # shared across the query's heads (GQA), so the head count multiplies the
    # FLOPs, not the bytes gathered.
    attention_qk_macs = queries_per_cta * attn_heads * tokens_per_query * head_dim
    attention_pv_macs = queries_per_cta * attn_heads * tokens_per_query * head_dim

    # Gather geometry: one block entry is `block_tokens` contiguous KV tokens
    # (kv_bytes each), blocks aligned to their own size. With the default
    # 1024-byte token entry both the block and the token are exact multiples
    # of the 32-byte sector and the 128-byte line, so the geometry gives a
    # line amplification of 1.0; an entry that is not a multiple of the line
    # gets the gather rate from the same geometry. Cross-query reuse comes
    # from the coupon-collector pool model over `total_pool_entries` blocks
    # shared by `sharing_queries` queries of one CTA, reflecting the
    # block-centric scheduling that the CSR inversion enables.
    gather = AccessPattern(
        entry_bytes=kv_bytes,
        tokens_per_block=block_tokens,
        alignment_bytes=kv_bytes * block_tokens,
        sector_bytes=board.l2_sector_bytes,
        line_bytes=board.l2_line_bytes,
        num_selected_blocks=selected_blocks,
        total_pool_entries=num_blocks,
        sharing_queries=queries_per_cta,
        l2_capacity_bytes=board.l2_capacity_bytes,
    )
    # The same pool model evaluated over every query, not just one CTA's
    # slice, gives the block-centric reuse factor: how many times each
    # distinct selected block is re-read across the whole kernel. The CSR
    # inversion exists so that a KV block is loaded once and then serves
    # every query whose row references it, so the attention stage reads its
    # cold KV working set through the engine's shared-buffer path with this
    # factor instead of re-reading it per CTA.
    pool_all = analyze_access_pattern(
        entry_bytes=kv_bytes,
        tokens_per_block=block_tokens,
        alignment_bytes=kv_bytes * block_tokens,
        sector_bytes=board.l2_sector_bytes,
        line_bytes=board.l2_line_bytes,
        num_selected_blocks=selected_blocks,
        total_pool_entries=num_blocks,
        sharing_queries=queries,
        l2_capacity_bytes=board.l2_capacity_bytes,
    )
    block_centric_reuse = pool_all.reuse_factor

    # Indexer read side: every CTA streams the identical full-history index K,
    # so the cold shared cache is read once from DRAM and then served from L2
    # (deterministic reuse of num_ctas, not a pool draw).
    stages = [
        OperatorStage(
            name="indexer",
            launch_mode="kernel",
            threads_per_cta=_THREADS_PER_CTA,
            regs_per_thread=64,
            smem_bytes=32 * 1024,
            num_ctas=num_ctas,
            mma_flops=2 * indexer_macs,
            mma_precision=indexer_prec,
            read_bytes=indexer_read_bytes,
            read_buffer="index_k_cache",
            reuse_factor=float(num_ctas),
            selection_rows=queries_per_cta,
            selection_candidates=num_blocks,
            selection_k=top_k,
            selection_mode="two_stage_topk",
            write_bytes=queries_per_cta * top_k * 4,
            write_buffer="topk_indices",
        ),
        OperatorStage(
            name="csr",
            after=("indexer",),
            launch_mode="kernel",
            threads_per_cta=_THREADS_PER_CTA,
            regs_per_thread=32,
            smem_bytes=16 * 1024,
            num_ctas=num_ctas,
            read_bytes=queries_per_cta * top_k * 4,
            read_buffer="topk_indices",
            index_rows=queries_per_cta,
            index_k=top_k,
            index_buckets=num_blocks,
            index_mode="invert_csr",
            write_bytes=queries_per_cta * top_k * 4 + (num_blocks + 1) * 4,
            write_buffer="csr",
        ),
        OperatorStage(
            name="attention",
            after=("csr",),
            launch_mode="kernel",
            threads_per_cta=_THREADS_PER_CTA,
            regs_per_thread=128,
            smem_bytes=64 * 1024,
            num_ctas=num_ctas,
            mma_flops=2 * (attention_qk_macs + attention_pv_macs),
            mma_precision="bf16_k16",
            sfu_ops=queries_per_cta * tokens_per_query,
            access_pattern=gather,
            read_buffer="kv_cache",
            reuse_factor=block_centric_reuse,
        ),
    ]

    summary = execute_dag(board, calibration, stages)
    complete = summary.complete_cycles
    gather_summary = analyze_access_pattern(gather)

    prediction = Prediction(
        case=f"q{queries}_h{history}",
        design="msa_dag",
        method="calibrated_dag_simulation",
        cycles={
            "complete": complete,
            "indexer": summary.stages["indexer"].cycles,
            "csr": summary.stages["csr"].cycles,
            "attention": summary.stages["attention"].cycles,
        },
    )
    analysis = {
        "queries_per_cta": queries_per_cta,
        "num_ctas": num_ctas,
        "num_blocks": num_blocks,
        "selected_blocks_per_query": selected_blocks,
        "tokens_per_query": tokens_per_query,
        "indexer_path": indexer_path,
        "indexer_macs_per_cta": indexer_macs,
        "attention_macs_per_cta": attention_qk_macs + attention_pv_macs,
        "attention_qk_macs_per_cta": attention_qk_macs,
        "attention_pv_macs_per_cta": attention_pv_macs,
        "per_query": {
            "raw_tokens": tokens_per_query,
            "useful_kv_bytes": gather_summary.useful_bytes_per_query,
            "issued_sector_bytes": gather_summary.issued_sectors_per_query
            * board.l2_sector_bytes,
            "line_amplification": gather_summary.line_amplification,
        },
        "gather": {
            "useful_bytes_per_query": gather_summary.useful_bytes_per_query,
            "issued_sector_bytes": summary.stages["attention"].issued_sector_bytes,
            "useful_bytes": summary.stages["attention"].useful_bytes,
            "reuse_factor": gather_summary.reuse_factor,
            "unique_blocks": gather_summary.unique_blocks,
            # From the geometry model, not recomputed from the byte counts.
            "line_amplification": gather_summary.line_amplification,
        },
        "stages": {
            name: {
                "cycles": stage.cycles,
                "waves": stage.waves,
                "dram_read_bytes": stage.dram_read_bytes,
                "l2_hit_bytes": stage.l2_hit_bytes,
            }
            for name, stage in summary.stages.items()
        },
    }
    return [prediction], analysis

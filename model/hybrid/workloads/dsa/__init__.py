"""DeepSeek-V3.2 DSA: per-query indexer scoring plus per-token sparse attention.

The workload runs through the common engine. It builds two dependent
`OperatorStage`s and evaluates them with `execute_dag`; nothing here is a
closed-form timing formula.

Two stages, matching the published kernel split:

1. `indexer` — the FP8 MQA logits kernel scores the visible history, then a
   per-query Top-k selects tokens. The scoring is an FP8 tensor-core matmul
   (`fp8_k32`), and the selection uses the `two_stage_topk` service.
2. `attention` — the BF16 sparse MLA prefill gathers the KV entry of every
   selected token and computes attention. The gather's transaction
   amplification comes from `cache_sim.analyze_access_pattern` applied to the
   entry geometry, not from a hand-written factor.

Default configuration (each value is overridable in the request), from the
DeepSeek-V3.2-Exp published `config.json`
(https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/raw/main/config.json,
identical in deepseek-ai/DeepSeek-V3.2): `index_n_heads` 64, `index_head_dim`
128, `index_topk` 2048, `num_attention_heads` 128, `kv_lora_rank` 512,
`qk_rope_head_dim` 64. The kernel sources are the SM100 FP8 MQA logits kernel
and the SM100 BF16 sparse prefill kernel cited below; the workload survey in
`doc/workloads.md` links the same two.

CTA mapping: the sparse prefill kernel launches one CTA per query
(`Grid: [s_q, 1, 1]`, head64 kernel header). Grouping queries into CTAs of
`_QUERIES_PER_CTA` is a model simplification so the CTA count stays tractable
and the pool model can express reuse among queries that share a CTA. It is not
part of the published kernel.
"""

from ...cache_sim import AccessPattern, analyze_access_pattern
from ...core import Prediction
from ...hardware_model import BoardConfig
from ...sim import OperatorStage, execute_dag

# DeepSeek-V3.2-Exp config.json keys, cited in the module docstring.
_INDEX_HEADS = 64        # index_n_heads
_INDEX_HEAD_DIM = 128    # index_head_dim
_TOPK = 2048             # index_topk
# BF16 sparse prefill KV entry: d_qk = kv_lora_rank + qk_rope_head_dim = 576
# elements, stored bfloat16, so 1152 bytes. FlashMLA's sparse prefill reads
# `kv` as `[s_kv, h_kv, d_qk]` in bfloat16 and requires `d_qk == 576` for V3.2
# (csrc/api/sparse_prefill.cpp at
# https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/api/sparse_prefill.cpp).
# This is not the FP8 KV cache: the same repository's decoding path stores a
# V3.2 token as 656 bytes (512 float8 NoPE + scales + 64 bfloat16 RoPE).
_KV_ENTRY_BYTES = 1152
_ATTN_HEADS = 128        # num_attention_heads
_KV_LORA_RANK = 512      # kv_lora_rank; QK nope width and PV width
_QK_ROPE_DIM = 64        # qk_rope_head_dim; added to the QK width only
# Not from the published config. The head64 kernel uses 384 threads per CTA
# (NUM_THREADS in csrc/kernels/sm100/prefill/sparse/fwd/head64/config.h at the
# commit above) and one CTA per query; these two values keep the simulated CTA
# count small. Occupancy is insensitive to them at the CTA counts used here.
_THREADS_PER_CTA = 128
_QUERIES_PER_CTA = 64


def _pos_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def evaluate(hardware, calibration, inputs):
    """Evaluate one DSA prefill case through the common DAG engine.

    Request schema:
        inputs = {
            "queries": <positive int>,        # queries scored and attended
            "history_tokens": <positive int>, # visible history per query
            # Optional, defaulting to the DeepSeek-V3.2-Exp configuration
            # (see the module docstring for the config.json keys):
            "index_heads": 64, "index_head_dim": 128, "top_k": 2048,
            "kv_entry_bytes": 1152, "attn_heads": 128,
            "kv_lora_rank": 512, "qk_rope_dim": 64,
        }

    `history_tokens` must be at least `top_k`: every query selects that many
    tokens out of the history.

    Calibration schema: the standard `execute_dag` card plus
    `topk_cycles_per_elem`, which the `two_stage_topk` selection service
    requires.
    """
    if hardware.name != "rtx5090":
        raise ValueError(f"DSA workload currently supports RTX 5090 only, got {hardware.name!r}")
    required = {"queries", "history_tokens"}
    optional = {"index_heads", "index_head_dim", "top_k", "kv_entry_bytes",
                "attn_heads", "kv_lora_rank", "qk_rope_dim"}
    if not required <= set(inputs) <= required | optional:
        raise ValueError(f"Unexpected inputs keys: {set(inputs)}")
    queries = _pos_int(inputs["queries"], "queries")
    history = _pos_int(inputs["history_tokens"], "history_tokens")
    index_heads = _pos_int(inputs.get("index_heads", _INDEX_HEADS), "index_heads")
    index_dim = _pos_int(inputs.get("index_head_dim", _INDEX_HEAD_DIM), "index_head_dim")
    top_k = _pos_int(inputs.get("top_k", _TOPK), "top_k")
    kv_bytes = _pos_int(inputs.get("kv_entry_bytes", _KV_ENTRY_BYTES), "kv_entry_bytes")
    attn_heads = _pos_int(inputs.get("attn_heads", _ATTN_HEADS), "attn_heads")
    kv_lora_rank = _pos_int(inputs.get("kv_lora_rank", _KV_LORA_RANK), "kv_lora_rank")
    qk_rope_dim = _pos_int(inputs.get("qk_rope_dim", _QK_ROPE_DIM), "qk_rope_dim")
    if history < top_k:
        raise ValueError(f"history_tokens ({history}) must be at least top_k ({top_k})")

    board = BoardConfig.from_hardware(hardware)
    for precision in ("fp8_k32", "bf16_k16"):
        if precision not in board.tensor_rates:
            raise ValueError(f"Precision {precision!r} is not supported by {hardware.name}")

    num_ctas = (queries + _QUERIES_PER_CTA - 1) // _QUERIES_PER_CTA
    queries_per_cta = (queries + num_ctas - 1) // num_ctas

    # The indexer computes one logit per (query, index head, history token):
    # the SM100 MQA logits kernel issues one MMA per head of `index_head_dim`
    # and reduces the heads with a ReLU and per-head weights
    # (sm100_mqa_logits.cuh at
    # https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh).
    # The kernel is persistent over the SMs and streams the whole history; the
    # per-CTA split below is the model simplification noted in the docstring.
    indexer_macs = queries_per_cta * index_heads * history * index_dim
    # The sparse prefill is two GEMMs per selected token. QK contracts over
    # d_qk = kv_lora_rank + qk_rope_dim and PV over d_v = kv_lora_rank, both
    # once per query head. The kernel's own reference is
    # `P = Q @ focused_kv.transpose(-1, -2)` then `out = S @ focused_kv`
    # (FlashMLA README, "Sparse MLA Prefill", at the commit cited above). The
    # KV side is a single shared latent, so the head count multiplies the FLOPs
    # once, not the bytes gathered.
    d_qk = kv_lora_rank + qk_rope_dim
    attention_qk_macs = queries_per_cta * attn_heads * top_k * d_qk
    attention_pv_macs = queries_per_cta * attn_heads * top_k * kv_lora_rank

    # One selected token is one KV entry of `kv_bytes`, contiguous and aligned
    # to its own size. A 1152-byte entry is an exact multiple of both the
    # 32-byte sector and the 128-byte line, so the geometry gives a line
    # amplification of exactly 1.0. The engine only times a stage at the gather
    # rate when `line_amplification > 1.0` (sim.py), so the default entry is
    # timed at the dense rate; a caller who passes an entry that is not a
    # multiple of the line gets the gather rate from the same geometry.
    gather = AccessPattern(
        entry_bytes=kv_bytes,
        tokens_per_block=1,
        alignment_bytes=kv_bytes,
        sector_bytes=board.l2_sector_bytes,
        line_bytes=board.l2_line_bytes,
        num_selected_blocks=top_k,
        total_pool_entries=history,
        sharing_queries=queries_per_cta,
        l2_capacity_bytes=board.l2_capacity_bytes,
    )

    stages = [
        OperatorStage(
            name="indexer",
            launch_mode="kernel",
            threads_per_cta=_THREADS_PER_CTA,
            regs_per_thread=64,
            smem_bytes=32 * 1024,
            num_ctas=num_ctas,
            mma_flops=2 * indexer_macs,
            mma_precision="fp8_k32",
            selection_rows=queries_per_cta,
            selection_candidates=history,
            selection_k=top_k,
            selection_mode="two_stage_topk",
            write_bytes=queries_per_cta * top_k * 4,
            write_buffer="topk_indices",
        ),
        OperatorStage(
            name="attention",
            after=("indexer",),
            launch_mode="kernel",
            threads_per_cta=_THREADS_PER_CTA,
            regs_per_thread=128,
            smem_bytes=64 * 1024,
            num_ctas=num_ctas,
            mma_flops=2 * (attention_qk_macs + attention_pv_macs),
            mma_precision="bf16_k16",
            sfu_ops=queries_per_cta * top_k,
            access_pattern=gather,
        ),
    ]

    summary = execute_dag(board, calibration, stages)
    complete = summary.complete_cycles

    prediction = Prediction(
        case=f"q{queries}_h{history}",
        design="dsa_dag",
        method="calibrated_dag_simulation",
        cycles={
            "complete": complete,
            "indexer": summary.stages["indexer"].cycles,
            "attention": summary.stages["attention"].cycles,
        },
    )
    analysis = {
        "queries_per_cta": queries_per_cta,
        "num_ctas": num_ctas,
        "indexer_macs_per_cta": indexer_macs,
        "attention_macs_per_cta": attention_qk_macs + attention_pv_macs,
        "attention_qk_macs_per_cta": attention_qk_macs,
        "attention_pv_macs_per_cta": attention_pv_macs,
        "gather": {
            "useful_bytes_per_query": gather.entry_bytes * top_k,
            "issued_sector_bytes": summary.stages["attention"].issued_sector_bytes,
            "useful_bytes": summary.stages["attention"].useful_bytes,
            # From the geometry model, not recomputed from the byte counts.
            "line_amplification": analyze_access_pattern(gather).line_amplification,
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

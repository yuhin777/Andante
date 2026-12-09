"""DeepSeek-V3.2 DSA: per-query indexer scoring plus per-token sparse attention.

The workload runs through the common engine. It builds two dependent
`OperatorStage`s and evaluates them with `execute_dag`; nothing here is a
closed-form timing formula.

Two stages, matching the published kernel split:

1. `indexer` — FP8 MQA logits over the visible history, then a per-query
   Top-k. The scoring is an FP8 tensor-core matmul (`fp8_k32`), and the
   selection uses the `two_stage_topk` service.
2. `attention` — the main attention gathers the KV entry of every selected
   token and computes BF16 attention. The gather's transaction amplification
   is derived from the access geometry by `cache_sim.analyze_access_pattern`:
   one token's KV entry is far smaller than an L2 sector, so a scattered
   gather issues whole sectors. No amplification coefficient is written by
   hand.

The history is split across CTAs (one contiguous slice of queries per CTA),
and each CTA gathers its own selected tokens. Cross-query reuse inside a CTA
comes from the pattern's pool model; reuse across CTAs is not modelled.
"""

from ...cache_sim import AccessPattern, analyze_access_pattern
from ...core import Prediction
from ...hardware_model import BoardConfig
from ...sim import OperatorStage, execute_dag

_INDEX_HEADS = 64
_INDEX_HEAD_DIM = 128
_TOPK = 2048
_KV_ENTRY_BYTES = 576  # one token: BF16 MLA latent KV entry (512 + 64)
_ATTN_HEADS = 128
_ATTN_HEAD_DIM = 512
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
        }

    `history_tokens` must be at least the Top-k (2048): every query selects
    2048 tokens out of the history.

    Calibration schema: the standard `execute_dag` card plus
    `topk_cycles_per_elem`, which the `two_stage_topk` selection service
    requires.
    """
    if hardware.name != "rtx5090":
        raise ValueError(f"DSA workload currently supports RTX 5090 only, got {hardware.name!r}")
    if set(inputs) != {"queries", "history_tokens"}:
        raise ValueError(f"Expected inputs with keys queries, history_tokens, got {set(inputs)}")
    queries = _pos_int(inputs["queries"], "queries")
    history = _pos_int(inputs["history_tokens"], "history_tokens")
    if history < _TOPK:
        raise ValueError(f"history_tokens ({history}) must be at least the Top-k ({_TOPK})")

    board = BoardConfig.from_hardware(hardware)
    for precision in ("fp8_k32", "bf16_k16"):
        if precision not in board.tensor_rates:
            raise ValueError(f"Precision {precision!r} is not supported by {hardware.name}")

    num_ctas = (queries + _QUERIES_PER_CTA - 1) // _QUERIES_PER_CTA
    queries_per_cta = (queries + num_ctas - 1) // num_ctas

    indexer_macs = queries_per_cta * _INDEX_HEADS * history * _INDEX_HEAD_DIM
    attention_macs = queries_per_cta * _ATTN_HEADS * _TOPK * _ATTN_HEAD_DIM

    # One selected token is one KV entry. The entry is smaller than an L2
    # sector and the selected tokens are scattered through the pool, so the
    # sector and line counts (and therefore the gather amplification) come
    # entirely from the geometry below.
    gather = AccessPattern(
        entry_bytes=_KV_ENTRY_BYTES,
        tokens_per_block=1,
        alignment_bytes=_KV_ENTRY_BYTES,
        sector_bytes=board.l2_sector_bytes,
        line_bytes=board.l2_line_bytes,
        num_selected_blocks=_TOPK,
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
            selection_k=_TOPK,
            selection_mode="two_stage_topk",
            write_bytes=queries_per_cta * _TOPK * 4,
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
            mma_flops=2 * attention_macs,
            mma_precision="bf16_k16",
            sfu_ops=queries_per_cta * _TOPK,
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
        "attention_macs_per_cta": attention_macs,
        "gather": {
            "useful_bytes_per_query": gather.entry_bytes * _TOPK,
            "issued_sector_bytes": summary.stages["attention"].issued_sector_bytes,
            "useful_bytes": summary.stages["attention"].useful_bytes,
            # From the geometry model, not recomputed from sector bytes: a
            # 576-byte entry is an exact multiple of the 32-byte sector, so
            # the amplification shows up at line granularity.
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

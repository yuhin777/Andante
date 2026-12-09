# Round 11: QSA Hardware Validation Infrastructure

## Objective

Create hardware validation infrastructure for QSA (Query Sparse Attention) following the DSA pattern from Round 10. Prepare frozen test cases, benchmark implementation, and prediction extraction for L3 validation once RTX 5090 access is restored.

## Implementation

### Benchmark Script

Created `benchmark_qsa.py` implementing the three-stage QSA pipeline from vLLM SM100:

1. **Block scoring** — `qsa_mqa_paged_prefill` computes FP8 logits using 4 index heads (128-d each), applies ReLU and sums over heads
2. **Top-k selection** — `qsa_select_paged_prefill` selects up to 512 blocks per query (2048 tokens / 4-token blocks)
3. **Sparse attention** — FlashInfer `QTokenKvBlockSparsePagedTSWrapper` gathers BF16 K/V from selected blocks

**Key design decisions:**
- Uses vLLM's actual QSA kernels rather than synthetic operations for validation accuracy
- Measures end-to-end latency (all three stages) with CUDA events
- 10 warmup + 100 measurement iterations following DSA protocol
- Reports median, mean, std, min, max for statistical confidence

### Frozen Test Cases

Three cases covering sparse selection behavior:

| Case | Queries | History | Full Blocks | Selected | Sparsity |
|------|---------|---------|-------------|----------|----------|
| short | 128 | 8,192 | 2,048 | 512 | 25% (all blocks) |
| medium | 64 | 32,768 | 8,192 | 512 | 6.25% |
| long | 32 | 131,072 | 32,768 | 512 | 1.56% |

**Fixed parameters** (Qwen3.8-Flash-Next-FP8):
- index_heads: 4, index_head_dim: 128
- block_tokens: 4 (compression ratio)
- attn_heads: 24, kv_heads: 2, head_dim: 256
- kv_elem_bytes: 2 (BF16)

### Prediction Extraction

Created `get_predictions.py` to obtain QSA model predictions:
- Loads RTX 5090 BoardConfig and calibration card
- Builds request with Qwen3.8-Flash-Next-FP8 defaults
- Calls `qsa_evaluate` from unified framework
- Reports predicted latency and stage breakdown
- Documents ±20% validation threshold

### Documentation

Created comprehensive README covering:
- Three-stage algorithm description
- Frozen test cases with rationale
- Measurement protocol (warmup, iterations, timing)
- Dependencies (vLLM SM100, FlashInfer, RTX 5090)
- Current status: awaiting RTX 5090 access

## Status

**Infrastructure complete.** Benchmark script, prediction extraction, and frozen protocol ready. Cannot execute due to RTX 5090 SSH connectivity issue (same blocker as Round 10 DSA).

**RTX 5090 connectivity test:**
```
ssh -o ConnectTimeout=5 liu@10.129.76.74
Connection closed by 10.129.76.74 port 22
```

## Next Steps

1. **When RTX 5090 access restored:**
   - Execute benchmark_qsa.py to collect measurements
   - Run get_predictions.py to obtain model predictions
   - Compare measured vs predicted (±20% threshold)
   - Document validation results
   - Update doc/workloads.md if QSA passes validation

2. **Parallel preparation:**
   - Consider creating MSA validation infrastructure (third L2 workload)
   - Or address CSA/Copy migration to standard calibration card

## Files Changed

**New files:**
- `Andante/experiments/level2-sm120/unified-framework/results/round-11/qsa-benchmark/README.md`
- `Andante/experiments/level2-sm120/unified-framework/results/round-11/qsa-benchmark/benchmark_qsa.py`
- `Andante/experiments/level2-sm120/unified-framework/results/round-11/qsa-benchmark/get_predictions.py`
- `workspace/model-unified-framework/ROUND-11.md` (this file)

## Validation

**Not yet executed** — awaiting RTX 5090 access.

**Expected validation flow:**
1. Hardware measurements collected with CUDA events
2. Model predictions extracted from unified framework
3. Comparison: `|measured - predicted| / predicted <= 0.20` for each case
4. PASS promotes QSA from L2 to L3
5. FAIL requires model calibration investigation

---

**Round 11 summary:** QSA validation infrastructure complete, following DSA pattern. Execution blocked on RTX 5090 access. Framework now has validation infrastructure for 2 of 3 L2 sparse attention workloads (DSA, QSA), with MSA remaining.

# DSA Real-Hardware Validation Protocol

**Status:** Frozen  
**Date:** 2026-12-09  
**Workload:** DeepSeek-V3.2 DSA (per-query indexer scoring plus per-token sparse attention)  
**Target Hardware:** RTX 5090  

This document freezes the validation protocol before any real-hardware measurement. The protocol defines problem suites, measurement methodology, acceptance criteria, and analysis procedure. No coefficient fitting to end-to-end error is permitted (user constraint: "禁止用端到端误差拟合系数").

## 1. Problem Suite

Validate across three context lengths representing different operational regimes:

| Case | Queries | History Tokens | Top-k | Description |
|------|---------|----------------|-------|-------------|
| **short** | 128 | 8,192 | 2,048 | Small prompt, indexer selects 25% of history |
| **medium** | 64 | 32,768 | 2,048 | Medium prompt, indexer selects ~6% of history |
| **long** | 32 | 131,072 | 2,048 | Long prompt, indexer selects ~1.5% of history |

All cases use DeepSeek-V3.2-Exp default configuration:
- `index_n_heads`: 64
- `index_head_dim`: 128
- `index_topk`: 2048
- `num_attention_heads`: 128
- `kv_lora_rank`: 512
- `qk_rope_head_dim`: 64
- KV entry: 1,152 bytes (576 BF16 elements)

Rationale: These three cases cover the range from high selection ratio (25%, compute-intensive) to low selection ratio (1.5%, memory-intensive). The indexer's FP8 scoring and Top-k overhead should scale with history length, while the attention stage's BF16 sparse prefill should scale with selected tokens (constant at 2,048 across all cases).

## 2. Benchmark Implementation

### 2.1 Kernel Selection

Use the published FlashMLA kernels as the reference implementation:

1. **Indexer stage:** SM100 FP8 MQA logits kernel from DeepGEMM
   - Source: `sm100_mqa_logits.cuh` at [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh)
   - Persistent kernel streams the full history
   - Per-head ReLU and weighted reduction

2. **Top-k selection:** Two-stage Top-k from FlashMLA
   - Exact algorithm implementation TBD based on FlashMLA source inspection

3. **Attention stage:** SM100 BF16 sparse prefill kernel (head64 variant)
   - Source: FlashMLA `csrc/kernels/sm100/prefill/sparse/fwd/head64/` at commit `ba89a3466e9470ad08ab39738d4e7bb66989e1e7`
   - 384 threads per CTA, one CTA per query in the reference
   - Reads BF16 KV entries (`[s_kv, h_kv, d_qk]` with `d_qk == 576`)
   - Two GEMMs per selected token: QK and PV contractions

### 2.2 Input Data

Generate synthetic input data with the following properties:

- **Query vectors:** Random BF16, normalized per head
- **Index Q/K:** Random FP8, normalized per head
- **KV cache:** Random BF16 entries, 1,152 bytes each, aligned to entry size
- **Cache layout:** Contiguous per-token storage, aligned to 128-byte lines

The model assumes cache entries are aligned to their own size (1,152 bytes), which is a multiple of both the 32-byte sector and 128-byte line. This gives a theoretical line amplification of 1.0 for the default configuration.

### 2.3 Measurement Harness

For each case in the problem suite:

1. Allocate and initialize input data on device
2. Execute 10 warmup runs (discard timing)
3. Execute 100 measurement runs using CUDA events
4. Record per-run latency in microseconds
5. Compute median latency across the 100 runs

Use the median to minimize outlier impact from system noise. The model predicts execution cycles, which convert to latency as:

```
latency_us = (predicted_cycles / gpu_mhz) * 1000
```

For RTX 5090, `gpu_mhz = 2600.0` (from hardware profile).

## 3. Model Prediction

For each case, obtain the model's prediction using the current calibration card:

```python
hardware = Hardware.load("rtx5090")
calibration = {
    "compute_tflops_per_sm": <value>,
    "dram_copy_gbs": <value>,
    "tensor_rates": {"fp8_k32": <value>, "bf16_k16": <value>},
    "l2_hit_latency_cycles": <value>,
    "dram_hit_latency_cycles": <value>,
    "gather_overhead_factor": <value>,
    "topk_cycles_per_elem": <value>,
}

inputs = {
    "queries": <case queries>,
    "history_tokens": <case history>,
    "top_k": 2048,
}

predictions, analysis = dsa.evaluate(hardware, calibration, inputs)
predicted_cycles = predictions[0].cycles["complete"]
predicted_latency_us = (predicted_cycles / 2600.0) * 1000
```

Record both the predicted latency and the stage breakdown (`indexer` and `attention` cycles).

## 4. Acceptance Criteria

The validation succeeds if the model's predicted latency is within **±20%** of the measured median latency for all three cases:

```
|predicted_latency_us - measured_median_us| / measured_median_us <= 0.20
```

Rationale: The ±20% threshold accounts for:
- Calibration parameter uncertainty
- CTA mapping simplification (grouping queries into CTAs of 64)
- Cache reuse modeling approximation (the pool model's sharing factor)
- System noise not captured by the median

If any case exceeds the threshold, the validation fails. The model must not be adjusted by fitting coefficients to the end-to-end error. Instead, the discrepancy should be diagnosed:

1. Check which stage (indexer or attention) dominates the error
2. Inspect the stage-level cycle breakdown from the model
3. Compare the theoretical vs. measured cache hit rate (if available via profiling)
4. Verify the Top-k implementation matches the assumed `topk_cycles_per_elem` calibration
5. Check occupancy and wave count assumptions against measured SM utilization

If the error is systematic (e.g., all cases over-predict by 25%), the calibration card may need re-measurement against a known reference kernel, or the occupancy model may need refinement. Document the diagnosis in the validation report.

## 5. Output and Documentation

For each case, record:

1. **Measured data:**
   - Median latency (μs)
   - Min and max latency across 100 runs
   - Standard deviation

2. **Model prediction:**
   - Predicted complete cycles
   - Predicted latency (μs)
   - Stage breakdown: indexer cycles, attention cycles
   - Per-stage waves, DRAM bytes, L2 hit bytes

3. **Comparison:**
   - Relative error: `(predicted - measured) / measured`
   - Pass/fail status (within ±20%)

4. **Analysis:**
   - CTA count, queries per CTA
   - Indexer MACs per CTA
   - Attention MACs per CTA (QK + PV)
   - Gather geometry: useful bytes, issued sector bytes, line amplification

Write the results to:
```
Andante/experiments/level2-sm120/unified-framework/results/round-10/dsa_validation.md
```

Include:
- Raw measurement data (all 100 runs for each case, in CSV format)
- Model predictions and stage breakdowns
- Pass/fail summary table
- Diagnosis of any failures
- Next steps (if validation fails, or L3 promotion if it succeeds)

## 6. Constraints and Requirements

**Hard constraints** (must be satisfied for validation to be considered valid):

1. No coefficient fitting to end-to-end error (user: "禁止用端到端误差拟合系数")
2. Protocol frozen before measurement (this document serves as the freeze)
3. Use published FlashMLA kernels (no synthetic microbenchmarks)
4. All three cases must pass the ±20% threshold
5. Run on RTX 5090 (per user memory: "run experiments directly on RTX 5090")

**Soft constraints** (should be satisfied when feasible):

1. Record profiler data (NVIDIA Nsight Compute) for at least one case to verify occupancy, SM utilization, and cache hit rate
2. If the reference kernel's CTA mapping differs from the model's (e.g., persistent over SMs vs. one CTA per query), document the difference and assess its impact
3. Measure Top-k timing separately if feasible, to validate `topk_cycles_per_elem` calibration

## 7. Next Steps After Validation

If validation **passes** (all three cases within ±20%):

1. Update `doc/workloads.md`: change DSA from "Current: L2" to "Current: L3"
2. Document the validation in `doc/workload_coverage.md` (add "Hardware-validated on RTX 5090" note)
3. Write the validation report in `round-10/dsa_validation.md`
4. Commit, push, update PR #42 with the validation results
5. Proceed to the next workload validation (CSA or QSA)

If validation **fails** (any case exceeds ±20%):

1. Diagnose the failure per Section 4
2. Identify the root cause (calibration, occupancy, cache model, Top-k timing)
3. Document the diagnosis in `round-10/dsa_validation.md`
4. If the root cause requires calibration re-measurement, define a calibration protocol (similar structure to this document)
5. If the root cause requires model refinement (e.g., occupancy or cache reuse logic), document the required change and implement it in a new round
6. Do NOT fit coefficients to mask the error
7. Re-run validation after the fix

---

**Protocol frozen:** 2026-12-09  
**Authorized by:** Autonomous R&D loop coordinator (Round 10)

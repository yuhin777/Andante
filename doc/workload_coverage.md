# Workload Capability Coverage Matrix

This document describes the workloads implemented in the unified framework and what framework capabilities each workload exercises. This matrix helps identify which workloads stress which parts of the simulation engine and reveals coverage gaps.

---

## Workload Summary

| Workload | Maturity | Common engine | Description |
|----------|----------|---------------|-------------|
| **CSA** (Cluster Sparse Attention) | L3 for its own model; below the revised L2 | No — own service model | Sparse attention, compressed KV plus a local window |
| **Copy** | Below the revised L2 | No — one `transfer()` call | Dense memory bandwidth |
| **GEMM** | L1 | Yes — `execute_dag` | Synthetic dense GEMM, onboarding test only |
| **DSA** (DeepSeek-V3.2) | L2 | Yes — `execute_dag` | Per-token sparse gather |
| **QSA** (Qwen3.8-Flash-Next) | L2 | Yes — `execute_dag` | 4-token block FP8 indexer, Top-k up to 512 blocks, BF16 sparse attention |
| **MSA** (MiniMax M3) | L2 | Yes — `execute_dag` | 128-token block NVFP4 indexer, Top-k 16, CSR inversion, BF16 sparse attention |
| **SALE** | L0 | — | INT4 QK threshold sparse attention; Ada-only reference, SM100 port pending |
| **CSA2** (DeepSeek-V4.1-Flash) | L0 | — | FP4 indexer with cross-layer index reuse; description only |

**Maturity levels:**

- **L0** — requirements and an algorithm description only.
- **L1** — a functional reference with correctness tests.
- **L2** — performance prediction using the shared base: the hardware profile
  and `BoardConfig`, the calibration card, the `core.py` request and prediction
  protocol, and the estimators in `services.py`. A workload meets it through
  `execute_dag` or through its own model, but its own model must actually use
  that base and must not carry its own hardware parameters or its own
  calibration format.
- **L3** — calibrated and validated against real hardware.
- **L4** — supports fair architecture comparison, ablation and paper claims.

A synthetic or simplified workload is not a complete real workload. GEMM uses
fixed problem sizes and a fixed tile, so it is an onboarding test (Target 5)
and stays at L1. L2 was redefined on 2026-12-09; the earlier wording required
prediction through `execute_dag` specifically.

---

## Capability Coverage Matrix

Each cell says whether the workload exercises the capability **through the
common engine** (`execute_dag`, `sim.py`, `services.py`, `cache_sim.py`,
`BoardConfig`). CSA and Copy predict through their own models, so they exercise
none of these; their own validation is described in their sections below.

| Capability | GEMM | DSA | QSA | MSA | CSA | Copy |
|------------|------|-----|-----|-----|-----|------|
| Tensor-core MMA (`mma_cycles`) | Yes (fp16, bf16, tf32 at its own published rate) | Yes (fp8 indexer, bf16 attention) | Yes (fp8 indexer, bf16 attention) | Yes (nvfp4 indexer, bf16 attention) | No | No |
| Low precisions fp8 / int8 / int4 | Evaluates; not hardware-validated | fp8 indexer | fp8 indexer | nvfp4 indexer | No | No |
| Selection service (`selection_cycles`) | No | Yes (`two_stage_topk`) | Yes (`radix_topk`) | Yes (`two_stage_topk`) | No | No |
| Index transform service (`index_transform_cycles`) | No | Yes (`page_map`) | Yes (`page_map`) | Yes (`invert_csr`) | No | No |
| Multi-stage DAG with dependencies | No (one stage) | Yes (indexer → attention) | Yes (indexer → attention) | Yes (indexer → csr → attention) | No | No |
| K-loop panel pipeline (`TilePipeline`) | Yes, but the panels are equal slices of the whole tile, not one K step's operands | No (one panel) | No (one panel) | No (one panel) | No | No |
| Sparse gather geometry (`AccessPattern`) | No | Yes (1152-byte BF16 KV entry) | Yes (512-byte BF16 entry per 4-token block) | Yes (1024-byte BF16 entry per 128-token block) | No | No |
| L2 gather-rate scaling | No | Wired; idle at the default geometry (1152-byte entry, line amplification 1.0) | Wired; idle at the default geometry (512-byte entry, line amplification 1.0) | Wired; idle at the default geometry (1024-byte entry, line amplification 1.0) | No | No |
| L2 working-set retention (`read_buffer`) | No | No | No | Yes (index-K shared buffer, `reuse_factor` = num_ctas) | No | No |
| DRAM and L2 shared links | DRAM read and per-CTA DRAM writes, issued at CTA completion | Yes | Yes | Yes | No | No |
| Occupancy and waves (`BoardConfig.occupancy`) | Yes | Yes | Yes | Yes | No | No |
| Custom Andante pools (`andante_k64`, selector) | No | No | No | No | No | No |
| Hardware validation against the frozen protocol | Measured on one RTX 5090; every in-scope point misses the frozen 10% threshold | No | No | No | No | No |

The common engine uses the byte-retention model in `L2WorkingSetState`: a
traffic cursor and per-buffer records, with no tag array, no MSHRs and no
hash function. `cache_sim.py` also contains `AddressSetCache`, an exact
set-associative LRU with tags and per-sector valid masks, but no workload
or engine path calls it. Neither model has MSHRs; the cycle-level cache in
`model/hybrid/hardware/cache.hpp` does. The custom Andante pools are
exercised only by the synthetic golden DAG cases in `test_golden.py` and by
`test_sim.py`, not by any workload.

---

## Workload-Specific Details

### CSA (Cluster Sparse Attention)

**Primary Capabilities Exercised:**
- Sparse memory access patterns with attention masks
- Multi-stage DAG with data dependencies
- Custom resource pools (K64 tensor partitions, streaming selectors)
- SM120-specific extensions
- L1 cache stress with irregular access
- Cache sector invalidation

**Unique Coverage:**
- Only workload exercising sparse memory semantics
- Only workload with multi-stage DAGs
- Only workload using custom accelerator extensions

**Maturity:** L3 for its own model, and below the revised L2. The predictions
the golden files pin come from `baseline.py` and `architecture.py`, and those
files are unchanged. That model does not use the shared base: it checks the
whole board against literals in `validate_config` rather than reading the
hardware profile, and its calibration card (`card`, `frozen`, and on the joint
path `sustained_gbs`, `consumer_ms`, `selection`) is not the card
`validate_calibration_card` accepts. It also times bytes with `service.py`,
whose `transfer()` takes the caller's bandwidth and adds no latency, rather
than with `services.py`.
`engine.py` also runs the serial calibrated schedule through `execute_dag`, one
stage per grid with `compute_cycles_override`, and a test checks it against the
baseline. That path covers the serial schedule only. The replay-backed arms
overlap two kernels that are co-resident on one SM, with the overlap gated part
way through and the waves separated by barriers. `execute_dag` runs independent
stages concurrently and shares the per-SM pools between them, but it cannot
gate that overlap part way through or place a barrier between the two, so the
arms stay in `architecture.py`. Decided 2026-12-09: those arms are not moved
onto the engine. Adding a co-resident-stage construct would change the engine
contract and change what those arms are pinned against, so the missing
construct is a recorded engine gap, not a pending migration. No engine file was
changed.

**Files:**
- Evaluator: `model/hybrid/workloads/csa/__init__.py`
- Tests: `test_architecture.py`, `test_baseline.py`, `test_dispatch.py`, `test_software.py`
- Baselines: `model/hybrid/baselines/csa_predictions_v1.json`

---

### Copy

**Primary Capabilities Exercised:**
- Dense memory bandwidth stress
- Minimal compute (no tensor cores)
- Simple single-stage DAG
- Perfect memory coalescing

**Unique Coverage:**
- Only compute-free workload (pure memory bandwidth baseline)
- Simplest DAG structure (useful for isolating memory hierarchy behavior)

**Maturity:** below the revised L2. Copy does not use the common engine; it
makes one `transfer()` call. It reads the clock and the L2 geometry from the
hardware profile, but its calibration card is its own (`logical_gbs`,
`calibration_bytes`) and `validate_calibration_card` would reject it, so the
bandwidth it predicts with is not the shared card's.

**Files:**
- Evaluator: `model/hybrid/workloads/copy/__init__.py`
- Baselines: `model/hybrid/baselines/copy_predictions_v1.json`

---

### GEMM (Dense Matrix Multiplication)

**Primary Capabilities Exercised:**
- Dense compute with tensor cores
- Multiple precisions (TF32, FP16, FP32, BF16)
- K-dimension tiling with data reuse
- Dense memory access with perfect coalescing
- Large-scale parallelism (hundreds of CTAs)
- Hardware validation framework

**Unique Coverage:**
- Only workload with complete hardware validation framework
- Only workload brought up after framework design (onboarding test)
- Demonstrates zero-engine-change workload addition

**Key Finding from Round 2:**
"ZERO engine modifications required" for GEMM bring-up validates the framework's workload-agnostic design claim.

**Maturity:** L1. The problem sizes and fixed tile make this a synthetic onboarding test, not a
complete workload. The tile is issued as one panel per K step with a double buffer, but each
panel carries an equal slice of the whole tile's FLOPs and bytes, so a panel is not one K step's
operands and the buffer does not overlap a K step's fetch with the previous step's compute.

**Files:**
- Evaluator: `model/hybrid/workloads/gemm/__init__.py`
- Tests: `test_gemm.py`, `test_validate_predictions.py`
- Validation: `benchmark_gemm.py`, `validate_predictions.py`, `validation_utils.py`

---

### DSA (DeepSeek-V3.2 sparse attention)

**What it models:** per-query FP8 indexer scoring over the visible history,
a per-query Top-k selection, and a BF16 attention stage that gathers one KV
entry per selected token.

**Default configuration** (each value is overridable in the request), from the
DeepSeek-V3.2-Exp published `config.json`
(`index_n_heads` 64, `index_head_dim` 128, `index_topk` 2048,
`num_attention_heads` 128, `kv_lora_rank` 512, `qk_rope_head_dim` 64;
https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/raw/main/config.json):
64 index heads, index head dim 128, Top-k 2048, 128 attention heads, and a
1152-byte KV entry. The entry is the BF16 sparse-prefill token, 576 elements
of bfloat16 (512-d `kv_lora` plus 64-d RoPE); the FP8 KV cache used by the
decoding path is a different layout at 656 bytes per token and is not what
this workload models. The kernel sources are the SM100 FP8 MQA logits kernel
and the SM100 BF16 sparse prefill kernel linked from [the workload survey](workloads.md).

**Common mechanisms reused:** `OperatorStage` and `execute_dag` for the
two-stage DAG, `mma_cycles` (`fp8_k32`) for the indexer, `selection_cycles`
(`two_stage_topk`) for the Top-k, `AccessPattern` for the per-token gather,
and the L2 gather-rate scaling, which the entry geometry drives. Adding DSA
changed no engine file; the engine changes in the same revision belong to the
GEMM write overlap, not to DSA.

**Gather amplification:** a selected token is one 1152-byte KV entry, contiguous
and aligned to its own size. That is an exact multiple of both the 32-byte
sector and the 128-byte line, so `analyze_access_pattern` reports a line
amplification of exactly 1.0 and the stage is timed at the dense L2 rate. The
engine's gather-rate scaling is wired and gated on `line_amplification > 1.0`,
so an entry that is not a multiple of the line (the request overrides
`kv_entry_bytes`) is timed at `l2_gather_gbs` instead. The evaluator hardcodes
no amplification factor; both outcomes come from the geometry.

**Maturity:** L2. It predicts performance through the common model on a
synthetic calibration card. It is not hardware-validated, so it is not L3.

**Files:**
- Evaluator: `model/hybrid/workloads/dsa/__init__.py`
- Tests: `model/hybrid/workloads/dsa/test_dsa.py`

---

## Coverage Gaps and Future Work

### High Priority Gaps
1. **Hardware Validation for CSA and Copy:**
   - Current: Only numerical baselines
   - Needed: Real hardware measurements and validation
   - Benefit: Establish trustworthiness across all workload types

2. **Multi-Workload Concurrency:**
   - Current: Each workload runs in isolation
   - Needed: Multiple workloads competing for shared resources
   - Benefit: Test resource contention modeling under realistic scenarios

3. **Different Tensor Operations:**
   - Current: Only matrix multiplication (MMA)
   - Needed: Convolutions, reductions, elementwise operations
   - Benefit: Broader architectural coverage

### Medium Priority Gaps
4. **Dynamic Workload Characteristics:**
   - Current: Static problem sizes per evaluation
   - Needed: Dynamic branching, early termination
   - Benefit: Model control flow and conditional execution

5. **Sparsity Beyond Attention:**
   - Current: CSA provides one sparse memory pattern
   - Needed: Different sparsity patterns (structured sparsity, block sparsity)
   - Benefit: Broader sparse workload coverage

6. **Lower Precisions:**
   - Current: INT8/FP8/INT4 supported with regression tests, hardware validation pending
   - Needed: Workloads using lower precisions with accuracy testing
   - Benefit: Enable low-precision inference modeling

### Low Priority Gaps
7. **Host-Device Interaction:**
   - Current: Device-only modeling
   - Needed: PCIe transfer, kernel launch queuing
   - Benefit: End-to-end latency modeling

8. **Multi-GPU Scenarios:**
   - Current: Single GPU
   - Needed: Multi-GPU with peer-to-peer communication
   - Benefit: Enable distributed architecture studies

---

## Common-engine reuse

Only workloads that call `execute_dag` count as using the common engine.
Earlier revisions of this document said all three workloads shared DAG
execution; that was wrong.

| Mechanism | GEMM | DSA | QSA | MSA | CSA | Copy |
|-----------|------|-----|-----|-----|-----|------|
| `execute_dag` scheduler | Yes | Yes | Yes | Yes | No | No |
| Discrete-event simulation (`sim.py`) | Yes | Yes | Yes | Yes | No | No |
| Cache and gather model (`cache_sim.py`) | No | Yes | Yes | Yes | No | No |
| Service estimators (`services.py`) | Yes | Yes | Yes | Yes | No | No |
| `BoardConfig` (`hardware_model.py`) | Yes | Yes | Yes | Yes | No | No |
| Standard calibration card | Yes | Yes | Yes | Yes | No | No |

CSA predicts through `workloads/csa/baseline.py` and `architecture.py`, which
use the linear and wave models in `service.py`. Copy predicts through a single
`transfer()` call in `workloads/copy/__init__.py`. Both are validated against
their own models, not the common engine, so neither counts toward common-engine
reuse.

DSA reuses the common engine without modification: `OperatorStage` and
`execute_dag` for the two-stage DAG, `mma_cycles` at `fp8_k32` for the indexer
scoring, `selection_cycles` in `two_stage_topk` mode for the per-query Top-k,
`AccessPattern` for the per-token KV gather, and the L2 gather-rate scaling,
which that geometry drives.

GEMM did require one engine change. Its output write used to be submitted as
one transfer after every CTA had finished. Each CTA now submits its own write
when it finishes. The destination is still chosen once from the stage total,
the per-CTA sizes still sum to that total, and the working set is still
registered when the stage ends. GEMM sets no `write_buffer`, so its writes go
to the DRAM link, and a transfer joins that link only after
`dram_latency_cycles`. The write is therefore overlapped with later waves
only to the extent that those waves are still running after that delay, and
the last wave's write overlaps nothing.

---

## Target Completion Status

This capability matrix supports the following framework targets:

- **Target 2 (paper workloads at the revised L2):** Partial. The paper workload
  list is confirmed: QSA, MSA, SALE, DSA, CSA, CSA2. Of these, only DSA, QSA and
  MSA currently meet the revised L2 (prediction through the shared base). GEMM is
  a synthetic onboarding test at L1 and is not a paper workload.

- **Target 4 (shared base reused):** Partial. GEMM and DSA use the hardware
  profile, the calibration card, the request protocol and `services.py`. Copy
  and CSA each carry their own calibration format, and CSA additionally checks
  the board against literals, so neither uses the shared base.

- **Target 5 (onboarding test):** Complete
  - GEMM was added as the onboarding test; one later engine change submits its epilogue writes per CTA

- **Target 6 (capability coverage matrix):** Complete
  - This document, corrected for which workloads actually use the engine

---

## Conclusion

Two workloads, GEMM and DSA, predict through the common engine, and they
exercise different memory behaviour: GEMM is dense and regular, DSA gathers
individual KV entries. GEMM is a synthetic workload and stays at L1. One
engine change was later made for it: each CTA submits its own epilogue write
when it finishes, instead of the whole output being submitted once after the
last CTA.

CSA and Copy do not use the common engine. Their results say nothing about it.

What is still missing is a real compute workload at L2 or above, hardware
validation of any common-engine workload, and a second review cycle with no new
P0 or P1 issues. `doc/engine_boundary.md` lists what `execute_dag` deliberately
does not model and which specialized model covers each item.

---

**Last Updated:** 2026-12-09
**Branch:** `model/unified-framework`  
**Commit:** see git log

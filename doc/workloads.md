# Workload Capability Coverage Matrix

This document describes the workloads implemented in the unified framework and what framework capabilities each workload exercises. This matrix helps identify which workloads stress which parts of the simulation engine and reveals coverage gaps.

---

## Workload Summary

| Workload | Maturity | Common engine | Description |
|----------|----------|---------------|-------------|
| **CSA** (Cluster Sparse Attention) | L3 for its own model | No — own service model | Sparse attention, compressed KV plus a local window |
| **Copy** | L2 for its own model | No — one `transfer()` call | Dense memory bandwidth |
| **GEMM** | L1 | Yes — `execute_dag` | Synthetic dense GEMM, onboarding test only |
| **DSA** (DeepSeek-V3.2) | L2 | Yes — `execute_dag` | Per-token sparse gather |

**Maturity levels:**

- **L0** — requirements and an algorithm description only.
- **L1** — a functional reference with correctness tests.
- **L2** — performance prediction through the common model.
- **L3** — calibrated and validated against real hardware.
- **L4** — supports fair architecture comparison, ablation and paper claims.

A synthetic or simplified workload is not a complete real workload. GEMM uses
fixed problem sizes, a fixed tile and no K-loop pipeline, so it is an
onboarding test (Target 5) and stays at L1.

---

## Capability Coverage Matrix

### Compute Resources

| Capability | CSA | Copy | GEMM | Notes |
|------------|-----|------|------|-------|
| **Tensor Core Operations** | ✅ | ❌ | ✅ | MMA FLOPs and precision-specific throughput |
| **MMA Precision Support** | | | | |
| - TF32 / BF16 | ✅ | ❌ | ✅ | High-throughput mixed precision |
| - FP16 | ✅ | ❌ | ✅ | High-throughput native precision |
| - FP32 | ❌ | ❌ | ✅ | Lower-throughput fallback |
| - INT8 / FP8 / INT4 | ❌ | ❌ | ✅ | GEMM evaluator handles fp8/int8/int4 end to end; hardware validation pending |
| **Multi-Precision in One Workload** | ✅ | ❌ | ✅ | Different problem sizes with different precisions |
| **Tensor Core Efficiency** | ✅ | ❌ | ✅ | `mma_efficiency` calibration parameter |
| **CTA Count / Parallelism** | ✅ | ✅ | ✅ | All workloads spawn multiple CTAs |
| **Occupancy Modeling** | ✅ | ✅ | ✅ | Register and shared memory constraints |

**Key Findings:**
- GEMM and CSA both exercise tensor core compute with multiple precisions
- Copy provides compute-free memory bandwidth baseline
- INT8/FP8/INT4 support exists in the GEMM evaluator with regression tests; hardware validation pending

---

### Memory Hierarchy

| Capability | CSA | Copy | GEMM | Notes |
|------------|-----|------|------|-------|
| **DRAM Bandwidth** | ✅ | ✅ | ✅ | All workloads stress DRAM |
| **L2 Cache Modeling** | ✅ | ✅ | ✅ | Tag array, data array, MSHRs |
| **L2 Hit/Miss Latency** | ✅ | ✅ | ✅ | Separate calibration for hit and miss |
| **L1 Cache Modeling** | ✅ | ⚠️ | ⚠️ | CSA exercises L1, Copy/GEMM minimal L1 impact |
| **Cache Sector Invalidation** | ✅ | ❌ | ❌ | CSA uses irregular access patterns that stress invalidation |
| **Cache Hash Function Selection** | ✅ | ✅ | ✅ | RTX 5090 vs generic hash modes |
| **Memory Coalescing** | ⚠️ | ✅ | ✅ | Copy/GEMM have perfect coalescing, CSA has irregular access |
| **Sparse Memory Patterns** | ✅ | ❌ | ❌ | CSA exercises attention masks and sparse indexing |
| **Dense Memory Patterns** | ❌ | ✅ | ✅ | Copy/GEMM exercise regular tiled access |
| **K-Dimension Reuse** | ✅ | ❌ | ✅ | Both CSA and GEMM reuse data across tiles |

**Key Findings:**
- CSA is the only workload exercising sparse and irregular memory patterns
- GEMM and Copy exercise dense, regular memory access with high coalescing
- L1 cache modeling is most stressed by CSA; GEMM/Copy are L2-dominated

---

### Scheduling and Concurrency

| Capability | CSA | Copy | GEMM | Notes |
|------------|-----|------|------|-------|
| **DAG Execution** | ✅ | ✅ | ✅ | All use `execute_dag` scheduler |
| **Kernel Launch Overhead** | ✅ | ✅ | ✅ | `kernel_launch_cycles` calibration |
| **Multi-Stage DAGs** | ✅ | ⚠️ | ❌ | CSA has multiple dependent stages, GEMM single-stage |
| **Stage Dependencies** | ✅ | ⚠️ | ❌ | CSA models data dependencies between stages |
| **Resource Contention** | ✅ | ✅ | ✅ | All workloads share SM resources, bandwidth |
| **Bounded Queue Modeling** | ✅ | ✅ | ✅ | Discrete-event simulation with capacity constraints |
| **Shared Bandwidth Links** | ✅ | ✅ | ✅ | DRAM and L2 bandwidth shared across CTAs |
| **Custom Resource Pools** | ✅ | ❌ | ❌ | CSA uses `dedicated_k64` and `streaming_selector` |

**Key Findings:**
- CSA is the only workload with multi-stage DAGs and explicit dependencies
- GEMM provides single-stage baseline for comparison
- Custom resource pools are exercised only by CSA (Andante-specific extensions)

---

### Hardware Configuration

| Capability | CSA | Copy | GEMM | Notes |
|------------|-----|------|------|-------|
| **Hardware Profiles** | ✅ | ✅ | ✅ | All use `BoardConfig.from_hardware()` |
| **RTX 5090 Profile** | ✅ | ✅ | ✅ | Primary target hardware |
| **SM120 Extensions** | ✅ | ❌ | ❌ | CSA exercises SM120-specific features |
| **Precision-Specific Tensor Rates** | ✅ | ❌ | ✅ | `board.tensor_rates` lookup |
| **Calibration Cards** | ✅ | ✅ | ✅ | All use standard calibration schema |
| **Custom Accelerator Extensions** | ✅ | ❌ | ❌ | CSA uses `AndanteExtensionConfig` |
| **Cache Hash Mode Selection** | ✅ | ✅ | ✅ | Explicit parameter in cache configuration |

**Key Findings:**
- All workloads support multiple hardware profiles via `BoardConfig`
- SM120 extensions and custom accelerator features only exercised by CSA
- GEMM validates that framework works without custom extensions

---

### Calibration and Validation

| Capability | CSA | Copy | GEMM | Notes |
|------------|-----|------|------|-------|
| **MMA Efficiency Mapping** | ✅ | ❌ | ✅ | `mma_efficiency` per-precision calibration |
| **Memory Bandwidth Calibration** | ✅ | ✅ | ✅ | DRAM and L2 bandwidth parameters |
| **Kernel Launch Calibration** | ✅ | ✅ | ✅ | Measured launch overhead |
| **Cache Latency Calibration** | ✅ | ✅ | ✅ | L1 and L2 hit/miss cycles |
| **Numerical Regression Baselines** | ✅ | ✅ | ⚠️ | CSA/Copy have committed baselines, GEMM validation in progress |
| **Hardware Validation Framework** | ⚠️ | ⚠️ | ✅ | GEMM has benchmark and validation scripts |
| **Point-Wise Error Measurement** | ❌ | ❌ | ✅ | GEMM validation script calculates per-problem error |

**Key Findings:**
- GEMM has the most complete validation infrastructure (benchmark + validation scripts)
- CSA and Copy have numerical baselines but no hardware validation yet
- Standard calibration schema successfully reused across all workloads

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

**Maturity:** L3 for its own model. CSA does not use the common engine; its
predictions come from `baseline.py` and `architecture.py`.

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

**Maturity:** L2 for its own model. Copy does not use the common engine; it
makes one `transfer()` call.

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

**Maturity:** L1. The problem sizes, tile and lack of a K-loop pipeline make
this a synthetic onboarding test, not a complete workload.

**Files:**
- Evaluator: `model/hybrid/workloads/gemm/__init__.py`
- Tests: `test_gemm.py`, `test_validate_predictions.py`
- Validation: `benchmark_gemm.py`, `validate_predictions.py`, `validation_utils.py`

---

### DSA (DeepSeek-V3.2 sparse attention)

**What it models:** per-query FP8 indexer scoring over the visible history,
a per-query Top-2048 selection, and a BF16 attention stage that gathers one KV
entry per selected token.

**Common mechanisms reused:** `OperatorStage` and `execute_dag` for the
two-stage DAG, `mma_cycles` (`fp8_k32`) for the indexer, `selection_cycles`
(`two_stage_topk`) for the Top-k, `AccessPattern` for the per-token gather,
and the L2 gather-rate scaling for the transaction amplification. No engine
file was modified to add it.

**Gather amplification:** a selected token is one 576-byte KV entry. That is an
exact multiple of the 32-byte sector, so the sector count matches the useful
bytes, but it is not a multiple of the 128-byte line. `analyze_access_pattern`
reports a line amplification of 1.111 from that geometry, and the engine times
the L2 traffic at `l2_gather_gbs` because of it. The evaluator hardcodes no
amplification factor.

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

| Mechanism | GEMM | DSA | CSA | Copy |
|-----------|------|-----|-----|------|
| `execute_dag` scheduler | Yes | Yes | No | No |
| Discrete-event simulation (`sim.py`) | Yes | Yes | No | No |
| Cache and gather model (`cache_sim.py`) | No | Yes | No | No |
| Service estimators (`services.py`) | Yes | Yes | No | No |
| `BoardConfig` (`hardware_model.py`) | Yes | Yes | No | No |
| Standard calibration card | Yes | Yes | No | No |

CSA predicts through `workloads/csa/baseline.py` and `architecture.py`, which
use the linear and wave models in `service.py`. Copy predicts through a single
`transfer()` call in `workloads/copy/__init__.py`. Both are validated against
their own models, not the common engine, so neither counts toward common-engine
reuse.

DSA reuses the common engine without modification: `OperatorStage` and
`execute_dag` for the two-stage DAG, `mma_cycles` at `fp8_k32` for the indexer
scoring, `selection_cycles` in `two_stage_topk` mode for the per-query Top-k,
`AccessPattern` for the per-token KV gather, and the L2 gather-rate scaling for
the resulting transaction amplification.

---

## Target Completion Status

This capability matrix supports the following framework targets:

- **Target 2 (one compute and one sparse real workload at L2):** Partial
  - DSA, per-token sparse gather, predicts through the common engine (L2)
  - No compute workload is at L2 yet. GEMM is a synthetic onboarding test at L1

- **Target 4 (common mechanisms reused):** Partial
  - GEMM and DSA both run on `execute_dag`; CSA and Copy do not

- **Target 5 (onboarding test):** Complete
  - GEMM was added without changing the engine

- **Target 6 (capability coverage matrix):** Complete
  - This document, corrected for which workloads actually use the engine

---

## Conclusion

Two workloads, GEMM and DSA, predict through the common engine, and they
exercise different memory behaviour: GEMM is dense and regular, DSA gathers
individual KV entries. GEMM was added without modifying the engine, which
supports the onboarding claim, but it is a synthetic workload and stays at L1.

CSA and Copy do not use the common engine. Their results say nothing about it.

What is still missing is a real compute workload at L2 or above, hardware
validation of any common-engine workload, and a second review cycle with no new
P0 or P1 issues.

---

**Last Updated:** 2026-12-09  
**Branch:** `model/unified-framework`  
**Commit:** see git log

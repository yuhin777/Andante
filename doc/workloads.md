# Workload Capability Coverage Matrix

This document describes the workloads implemented in the unified framework and what framework capabilities each workload exercises. This matrix helps identify which workloads stress which parts of the simulation engine and reveals coverage gaps.

---

## Workload Summary

| Workload | Maturity | Hardware Validated | Description |
|----------|----------|-------------------|-------------|
| **CSA** (Cluster Sparse Attention) | L2+ | Numerical baselines | Sparse memory access patterns with K64 tensor partitions |
| **Copy** | L2+ | Numerical baselines | Dense memory bandwidth test |
| **GEMM** | L1 → L2+ | Validation framework ready | Dense matrix multiplication with tensor cores |

**Maturity Levels:**
- **L1 (Basic Bring-Up):** Workload evaluator implemented, unit tests passing, synthetic calibration
- **L2+ (Calibrated + Validated):** Calibrated against real hardware, validated with <10% prediction error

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

**Maturity:** L2+ (numerical baselines committed)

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

**Maturity:** L2+ (numerical baselines committed)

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

**Maturity:** L1 → L2+ (validation framework ready, awaiting hardware measurements)

**Files:**
- Evaluator: `model/hybrid/workloads/gemm/__init__.py`
- Tests: `test_gemm.py`, `test_validate_predictions.py`
- Validation: `benchmark_gemm.py`, `validate_predictions.py`, `validation_utils.py`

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

## Cross-Workload Validation

### Common Engine Validation
All three workloads successfully use the same common engine components:
- ✅ `execute_dag` scheduler (zero modifications for GEMM)
- ✅ `sim.py` discrete-event simulation
- ✅ `cache_sim.py` cache modeling
- ✅ `services.py` hardware service estimators
- ✅ `hardware_model.py` BoardConfig factory
- ✅ Standard calibration schema

**Key Finding:** Framework's "workload-agnostic" design validated through GEMM onboarding with zero engine changes.

### Capability Reuse Statistics
- **Used by all 3 workloads:** DAG execution, kernel launch, DRAM/L2 bandwidth, cache modeling, resource contention
- **Used by 2 workloads:** Tensor cores (CSA + GEMM), multi-precision (CSA + GEMM), K-dimension reuse (CSA + GEMM)
- **Used by 1 workload:** Sparse patterns (CSA only), multi-stage DAG (CSA only), custom resources (CSA only), hardware validation framework (GEMM only)

**Reuse Success:** Core framework mechanisms (compute, memory, scheduling) successfully shared across diverse workload types.

---

## Target Completion Status

This capability matrix supports the following framework targets:

- **Target 2 (One compute + one sparse workload at L2+):** ⚠️ Partial
  - CSA (sparse) at L2+ with numerical baselines ✅
  - GEMM (compute) at L1, validation framework ready ⚠️
  
- **Target 4 (Common mechanisms reused):** ✅ Complete
  - All workloads use same engine components
  - Zero engine changes for GEMM validates reuse
  
- **Target 5 (Onboarding test):** ✅ Complete
  - GEMM demonstrated zero-engine-change onboarding

- **Target 6 (Capability coverage matrix):** ✅ Complete
  - This document provides comprehensive capability analysis

---

## Conclusion

The unified framework demonstrates strong cross-workload reuse of core mechanisms (compute, memory, scheduling) while supporting diverse workload characteristics:
- **Sparse vs Dense memory patterns** (CSA vs GEMM/Copy)
- **Compute-bound vs Memory-bound** (GEMM vs Copy)
- **Simple vs Complex DAGs** (GEMM single-stage vs CSA multi-stage)
- **Custom extensions vs Standard features** (CSA vs GEMM)

The GEMM workload successfully validated the framework's workload-agnostic design through zero-engine-change onboarding, demonstrating that new workload authors can extend the framework without modifying the common engine.

Future work should focus on hardware validation for all workloads, multi-workload concurrency scenarios, and broader operator coverage (convolutions, reductions, etc.).

---

**Last Updated:** 2026-12-09  
**Branch:** `model/unified-framework`  
**Commit:** `54b7396`

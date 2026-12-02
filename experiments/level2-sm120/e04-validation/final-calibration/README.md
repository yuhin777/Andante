# Partition mapping and shared halfword latency on RTX 5080

The fixed-work stride experiment supports IPoly indexing across the eight memory channels and four slices per channel. Changing the FP16 leading dimension from 1,024 to 1,088 elements reduced measured cycles by 2.05%. IPoly predicted a 1.90% reduction and consecutive mapping predicted a 79.28% reduction. Absolute cycle error with IPoly was still about −29%. [Workload, counters and reproducible patch](../partition-stride/)

## Transfer to a third paper GEMM

A separate M2048 × N128 × K2048 training GEMM from the FlashGPU-Sim artifact used its original PTX, cubin, FP16 inputs and 64-CTA grid. Only the host harness was rebuilt against CUDA 13.2. The RTX 5080 measured 68,480.86 average SM cycles and 24.000 µs in one full Nsight Compute application-replay profile, with cache and clock control disabled. Direct indexing predicted 150,201 cycles (+119.33%); IPoly predicted 54,141 (−20.94%). Both simulated outputs passed the archived check on all 262,144 elements. The two runs changed only partition indexing in the previous 5080 runtime. [Official artifact](https://zenodo.org/records/21537301)

## Halfword return depth

The native attention cubin uses LDS.U16 for its ordinary PTX scalar bitwise 16-bit loads. The isolated latency probe uses the existing seven-row dependent chain with its single scalar load changed from b32 to u16. Warp lanes still address distinct banks four bytes apart. The load returns a shared address that fits in 16 bits. The final position is checked on every lane. CUDA 13.2 generated a dependent chain of LDS.U16 instructions. [Original chase harness](../query-calibration/latency/chase.cu) · [Sample intervals](halfword-chase.csv)

| In-kernel interval (cycles) | 64 loads | 192 loads | 320 loads | Cycles per additional load |
|---|---:|---:|---:|---:|
| Hardware, median after warmup | 1,912 | 5,496 | 9,080 | 28 |
| Inherited common depth 29 | 2,288 | 6,896 | 11,504 | 36 |
| Diagnostic common depth 23 | 1,910 | 5,750 | 9,590 | 30 |
| Halfword-only depth 21 | 1,784 | 5,368 | 8,952 | 28 |

The measured slope selected the 21-cycle depth before the attention replay. The 128-cycle intercept difference persists. The optional setting applies only to ordinary local scalar b16/u16 loads and inherits the common depth at zero. It does not change byte service, bank-conflict handling or instruction order. It remains disabled in the production preset because both query replays slowed down.

To regenerate the probe, replace the scalar instruction string `ld.volatile.shared.b32` in the linked harness with `ld.volatile.shared.u16`. Build with the original CUDA 13.2 flags. Run the scalar mode (first argument 1) at 2, 6 and 10 groups with 33 native samples or one simulated sample. For simulation use one SM and the original clocks; compare inherited timing with `-gpgpu_smem_unsigned_halfword_latency 21`. The CSV labels sim29 and sim23 refer to the original common depth and the common-depth diagnostic. Candidate0 and candidate21 use the rebuilt runtime, IPoly indexing and the explicit halfword override.

## Sparse attention and throughput

| Query-zero time (µs) | Native median | Before calibration | IPoly, retained | IPoly plus halfword depth 21 |
|---|---:|---:|---:|---:|
| Seed 713 | 62.026 | 82.529 | 82.579 | 83.072 |
| Seed 714 | 61.953 | 82.641 | 82.642 | 83.039 |

Both query-zero replays used two CTAs. Model time uses the kernel interval at 2,857 MHz. Native medians cover 21 kernel activities each following an L2 sweep. Both native outputs matched the captured BF16 reference bitwise. Each simulation checked 32,768 BF16 words, with six bitwise differences on seed 713 and 27 on seed 714, all within tolerance. Both direct-mapping cases had zero L2 reservation failures. IPoly affected outstanding cache requests but had little impact on elapsed time. The measured halfword correction applies to 56 executed source sites. A shorter measured load chain alone does not predict latency hiding in the complete kernel. [Replay records](attention.csv) · [Seed 714 native samples](native-714-activities.csv) · [Seed 713 native protocol](../query-calibration/attention/)

Four loop counts each for scalar, vector and matrix x4 loads reproduced the prior kernel cycles and thread instruction counts exactly. Each run validated 3,072 output lanes. The two short lengths use production scheduling and the two long lengths retain the established original-order throughput protocol. [IPoly regression](regression-ipoly.csv) · [Halfword override regression](regression-halfword.csv)

## Preflight for a separate RTX 5090 measurement

On the ProArt CPU the unmodified paper runtime stopped in the E4 CUDA launch wrapper with an empty launch stack, before executing any CTA. The current integrated runtime with its separate 170-SM RTX 5090 preset successfully validated seed 713, with 242,530 kernel cycles (248,032 whole-simulator cycles). Using the same runtime and preset, the two original GEMM controls passed at 53,018 and 35,009 whole-simulator cycles against the archived RTX 5090 hardware values of 58,266.18 and 39,627.56. These are distinct from the paper-runtime control values of 54,290 and 39,806. This preflight establishes that the integrated model can replay the input. Measuring the same E4 kernel on a physical RTX 5090 is still required to determine its prediction error.

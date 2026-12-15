# Andante

Andante investigates whether computing sparse-attention scores and exact Top-k in SRAM can accelerate cached prefill. [Andante-SM120](doc/andante-sm120/README.md) places an asynchronous indexer on every SM. [Andante-OpenBPU4](doc/andante-openbpu4/README.md) adapts that design to each core of the [Blackwell-style OpenBPU4 baseline](doc/openbpu4/proposal.md). The [checked-in OpenBPU4 extension](doc/andante-openbpu4/README.md#what-runs-today) implements an earlier CSA design.

The Allegro-Lite baseline pairs a Vortex SIMT core with one physical Tensor Core. MXFP4 index scoring and BF16 attention share that array. Its single slice issue port selects BF16 or MXFP4 arithmetic for all 32 output lanes on each edge. Both formats use the same operand buffers, TMEM and writeback queue. Each lane instantiates separate arithmetic for the two formats. Vortex warps reduce scores, select blocks and address the selected KV. Two live asynchronous MMA records allow software to pipeline commands, and independent warps can stage operands or run scalar work while an MMA executes. The existing Allegro RTL provides the reference asynchronous subsystem described below.

Allegro implements a single-CTA asynchronous subsystem for NVIDIA Blackwell SM100a in SystemVerilog. Four Tensor Cores share tensor memory (TMEM), shared memory (SMEM), the Tensor Memory Accelerator (TMA), and memory barriers. The surrounding system provides warp scheduling, register-file access, global memory, and visibility services.

| Repository content | Description |
| --- | --- |
| [Experiment framework and directories](experiments/README.md#repository-layout) | E1–E15 entry points for GPU profiling, SM120 simulation, Blackwell-style RTL, and serving evaluation. |
| [Shared sparse-attention workloads](doc/workloads.md) | Cached-prefill shapes, numerical profiles, selection rules and attention outputs for Andante architectures. |
| [Andante-SM120 architecture](doc/andante-sm120/README.md) | [Query-resident SRAM-CIM scoring](doc/andante-sm120/datapath.md), [in-memory Top-k](doc/andante-sm120/sram-cim.md) and [request completion](doc/andante-sm120/programming-model.md) on every SM for five DSA and CSA workloads. [Array and selector RTL, replay and speedup model](experiments/level2-sm120/e07-design-space/README.md#digital-sram-cim). |
| [Vortex Blackwell-style Tensor Core proposal](doc/vortex_blackwell/proposal.md) and [supported instructions](doc/vortex_blackwell/supported_instructions.md) | Shared dot array, two-command queue, operand storage and Vortex instruction encodings. |
| [OpenBPU4 Blackwell-style baseline RTL and build](integration/openbpu4/baseline/README.md), [proposal](doc/openbpu4/proposal.md), [supported instructions](doc/openbpu4/supported_instructions.md), and [module specifications](doc/openbpu4/rtl_specs/top/openbpu4_cluster_top.md#module-index) | Four-core simulation and two-core Alveo U250 baseline clusters, eight-lane RV64 warps, M8 BF16/FP16/MXFP4 MMA, [proposed native schedule for five profiles](doc/openbpu4/sparse-attention.md) and [historical 32-lane prototype](integration/openbpu4/README.md). |
| [OpenBPU4 V2 specification](doc/openbpu4/v2/README.md) | Proposed native E4M3 K32, direct operand layouts, TMEM vector operations and a shared two-warp attention kernel for both builds. |
| [Andante-OpenBPU4 architecture](doc/andante-openbpu4/README.md) and [verification](doc/andante-openbpu4/verification.md) | The proposed [common ASIC and FPGA design](doc/andante-openbpu4/experiments.md) issues one D128 dot per compute clock per indexer, shares keys across two queries and selects exact Top-k in SRAM. The [current build](integration/openbpu4/baseline/README.md#andante-option) and [RTL](rtl/openbpu4/andante/) implement revision 1 CSA. |
| [Allegro supported PTX](doc/allegro/proposals/supported_ptx.md) | Instructions, operands, completion semantics, and the three target kernels. |
| [Allegro microarchitecture](doc/allegro/proposals/microarch_brief.md) | How commands move through the subsystem, which resources limit throughput, and how the four Tensor Cores share data. |
| [Architecture model](model/README.md) | RTX 5090 baseline and [Andante-SM120 prefill throughput](experiments/level2-sm120/e07-design-space/README.md#selected-512-ki-comparison). |
| [FlashGPU-Sim](tools/flashgpu-sim/) | Independent RTX 5090 instruction validation and calibration. |
| [Allegro subsystem RTL](rtl/allegro/top/blackwell_async_subsystem_top.sv) and [module specifications](doc/allegro/rtl_specs/top/blackwell_async_subsystem_top.md#module-index) | The hardware implementation and its contracts for handshakes, ordering, capacity, and timing. |
| [Allegro cross-MMA design record](doc/allegro/proposals/mma_inter_instruction_pipeline.md) | Instruction sequences, descriptor addresses, and cycle-by-cycle schedules for two FA4 kernels. |
| [Verification](test/README.md) | Module testbenches and workload replays that check arithmetic results, memory visibility, and handshake timing. |

## Repository layout

Each experiment directory (E1–E15) contains a README describing its inputs and expected results.

```text
Andante/
├── README.md
├── model/                                # Andante-SM120 SRAM-CIM throughput model
│   └── README.md                         # Model entry point and verification commands
├── rtl/                                  # Level 3 synthesizable RTL
│   ├── allegro/                          # Allegro multi-TC baseline
│   │   ├── files.f                       # Allegro RTL source list
│   │   ├── common/                       # Shared types, FIFOs, banked SRAM, pipeline registers
│   │   ├── dot/                          # Floating-point and integer dot-product datapaths
│   │   ├── tensor_core/                  # MMA engines, operand loading, completion tracking
│   │   ├── tma/                          # DMA descriptors, requests, transfers, completion
│   │   ├── tmem/                         # Tensor memory allocation, access, and arbitration
│   │   ├── smem/                         # Shared memory fabric and types
│   │   ├── mbarrier/                     # Barrier state, phases, and waits
│   │   └── top/
│   │       ├── blackwell_async_subsystem_top.sv
│   │       ├── blackwell_smem_subsystem.sv
│   │       └── blackwell_tmem_subsystem.sv
│   ├── openbpu4/                         # OpenBPU4 RTL and legacy warp adapter
│   │   ├── baseline/                     # Eight-lane cores, shared interfaces and cluster integration
│   │   └── andante/                      # Optional per-core Indexer and its five child modules
│   └── vortex_blackwell/                 # Single-TC Vortex Blackwell subsystem
├── experiments/                          # Experiment drivers, configurations, and analysis
│   ├── README.md                         # Evaluation plan and experiment index
│   ├── evaluation-framework.svg          # Four-level overview
│   ├── run-record.md                     # Reusable run record
│   ├── level1-rtx5080/                   # Hardware measurements
│   │   ├── e01-full-batch/               # Full-batch software baseline
│   │   ├── e02-contention/               # Resource contention
│   │   └── e03-microarchitecture/        # Latency, throughput, and bandwidth
│   ├── level2-sm120/                     # Experiments using the shared model
│   │   ├── e04-validation/               # Instruction coverage and timing validation
│   │   ├── e05-operator/                 # Complete-operator and sparse-path timing
│   │   ├── e06-ablations/                # Scoring, selection, and overlap
│   │   ├── e07-design-space/             # Architecture parameter sweeps
│   │   └── e08-sensitivity/              # Sensitivity to timing assumptions
│   ├── level3-rtl/                       # Experiments using the RTL and test suites
│   │   ├── e09-integration/              # Vortex/Allegro and OpenBPU4 integration
│   │   ├── e10-verification/             # Functional correctness
│   │   ├── e11-subsystem-timing/         # Index visibility, slot reuse, and backpressure
│   │   ├── e12-kernel-performance/       # Complete-operator and sparse-path RTL timing
│   │   ├── e13-ppa/                      # ASIC power, performance, and area
│   │   └── e14-fpga/                     # U250 prototype
│   └── level4-serving/
│       └── e15-prefill-sensitivity/      # Prefill sparse attention share and TTFT/TPOT sensitivity
├── doc/
│   ├── workloads.md                      # Shared sparse-attention workload specifications
│   ├── andante-openbpu4/                # SRAM-CIM target and revision 1 CSA implementation contracts
│   ├── andante-sm120/                    # SM120 indexer hardware and software specifications
│   ├── allegro/                          # Allegro baseline proposals, diagrams, and RTL specifications
│   ├── openbpu4/                         # Baseline cluster architecture, U250 target, eight-lane warp ISA, and RTL module specifications (rtl_specs/)
│   └── vortex_blackwell/                 # Vortex Tensor Core proposal and instruction interface
├── test/                                 # Testbenches, kernel replay, and synthesis checks
├── .gitattributes
└── .gitignore
```

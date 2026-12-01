# Andante

Andante investigates whether a dedicated indexer and streaming TopK engine can accelerate sparse attention on a synthesizable GPU. The planned comparison uses Allegro-Lite as the Blackwell-style baseline. The existing Allegro RTL provides the asynchronous subsystem described below.

Allegro implements a single-CTA asynchronous subsystem for NVIDIA Blackwell SM100a in SystemVerilog. Four Tensor Cores share tensor memory (TMEM), shared memory (SMEM), the Tensor Memory Accelerator (TMA), and memory barriers. The surrounding system provides warp scheduling, register-file access, global memory, and visibility services.

| Repository content | Description |
| --- | --- |
| [Experiment framework and directories](experiments/README.md#repository-layout) | E1–E15 entry points for RTX 5080 profiling, SM120 simulation, Blackwell-style RTL, and serving evaluation. |
| [Supported PTX](doc/proposals/supported_ptx.md) | Instructions, operands, completion semantics, and the three target kernels. |
| [Microarchitecture](doc/proposals/microarch_brief.md) | How commands move through the subsystem, which resources limit throughput, and how the four Tensor Cores share data. |
| [Architecture model](model/README.md) | Shared FlashGPU-Sim integration, calibrated SM120 configuration, and modeled Andante units for Level 2. |
| [Subsystem RTL](rtl/top/blackwell_async_subsystem_top.sv) and [module specifications](doc/rtl_specs/top/blackwell_async_subsystem_top.md#module-index) | The hardware implementation and its contracts for handshakes, ordering, capacity, and timing. |
| [Cross-MMA design record](doc/proposals/mma_inter_instruction_pipeline.md) | Instruction sequences, descriptor addresses, and cycle-by-cycle schedules for two FA4 kernels. |
| [Verification](test/README.md) | Module testbenches and workload replays that check arithmetic results, memory visibility, and handshake timing. |

## Repository layout

Each experiment directory (E1–E15) contains a README describing its inputs and expected results.

```text
Andante/
├── README.md
├── model/                                # Level 2 architecture model scaffold
│   └── README.md                         # Scope of the FlashGPU-Sim integration and SM120 model
├── rtl/                                  # Level 3 synthesizable Allegro baseline
│   ├── files.f                           # RTL source list
│   ├── common/                           # Shared types, FIFOs, banked SRAM, pipeline registers
│   ├── dot/                              # Floating-point and integer dot-product datapaths
│   ├── tensor_core/                      # MMA engines, operand loading, completion tracking
│   ├── tma/                              # DMA descriptors, requests, transfers, completion
│   ├── tmem/                             # Tensor memory allocation, access, and arbitration
│   ├── smem/                             # Shared memory fabric and types
│   ├── mbarrier/                         # Barrier state, phases, and waits
│   └── top/
│       ├── blackwell_async_subsystem_top.sv
│       ├── blackwell_smem_subsystem.sv
│       └── blackwell_tmem_subsystem.sv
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
│   │   ├── e09-integration/              # Vortex, Allegro, and Andante integration
│   │   ├── e10-verification/             # Functional correctness
│   │   ├── e11-subsystem-timing/         # Index visibility, slot reuse, and backpressure
│   │   ├── e12-kernel-performance/       # Complete-operator and sparse-path RTL timing
│   │   ├── e13-ppa/                      # ASIC power, performance, and area
│   │   └── e14-fpga/                     # U250 prototype
│   ├── level4-serving/
│   │   └── e15-prefill-sensitivity/      # Prefill sparse attention share and TTFT/TPOT sensitivity
│   └── virgo-repro/
│       └── README.md                     # Virgo reproduction guide
├── doc/                                  # Workloads, proposals, and RTL specifications
├── test/                                 # Testbenches, kernel replay, and synthesis checks
├── .gitattributes
└── .gitignore
```

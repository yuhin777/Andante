# Andante

Andante investigates whether a dedicated indexer and streaming TopK engine can accelerate sparse attention on a synthesizable GPU. The planned comparison uses Allegro-Lite as the Blackwell-style baseline. The existing Allegro RTL provides the asynchronous subsystem described below.

Allegro implements a single-CTA asynchronous subsystem for NVIDIA Blackwell SM100a in SystemVerilog. Four Tensor Cores share tensor memory (TMEM), shared memory (SMEM), the Tensor Memory Accelerator (TMA), and memory barriers. The surrounding system provides warp scheduling, register-file access, global memory, and visibility services.

| Repository content | Description |
| --- | --- |
| [Experiment roadmap](experiments/README.md) | Workloads, comparison criteria, and the first Virgo reproduction milestone. |
| [Virgo integration](integration/virgo/README.md) and [Allegro-Lite kernel](experiments/allegro-lite/kernel/README.md) | BF16 tile computation on the cluster Tensor Core, including DMA input and FP32 result readback. |
| [Supported PTX](doc/proposals/supported_ptx.md) | Instructions, operands, completion semantics, and the three target kernels. |
| [Microarchitecture](doc/proposals/microarch_brief.md) | How commands move through the subsystem, which resources limit throughput, and how the four Tensor Cores share data. |
| [Subsystem RTL](rtl/top/blackwell_async_subsystem_top.sv) and [module specifications](doc/rtl_specs/top/blackwell_async_subsystem_top.md#module-index) | The hardware implementation and its contracts for handshakes, ordering, capacity, and timing. |
| [Cross-MMA design record](doc/proposals/mma_inter_instruction_pipeline.md) | Instruction sequences, descriptor addresses, and cycle-by-cycle schedules for two FA4 kernels. |
| [Verification](test/README.md) | Module testbenches and workload replays that check arithmetic results, memory visibility, and handshake timing. |

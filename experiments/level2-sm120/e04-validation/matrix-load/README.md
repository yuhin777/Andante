# Matrix-load throughput on RTX 5080

The physical RTX 5080 sustained **127.29 B/SM-cycle** on the matrix-load probe. The unmodified simulator delivered **102.43**, the frozen E4 configuration **39.39**, and an isolated test of dispatch without the extra unlimited-byte grant **127.99**. [Native measurements](native/results/summary.json) · [Simulated slopes](simulation.csv)

E4 measured 2.905 ms for simulated dual-cache attention and 1.562 ms for the native kernel. This experiment isolates a frequent instruction in the measured path, `ldmatrix.sync.aligned.m8n8.x4.shared.b16`. It measures returned matrix data per SM core cycle. The attention workload runs the production kernel with its actual KV accesses and synchronization. [E4 full-grid results](../results/held-out-sparse.md)

## Paired measurements

All runs use the same SM120a executable built with CUDA 13.2. Each warp executes eight independent matrix loads per loop iteration and accumulates every result. Each instruction returns four 32-bit words per lane, or 512 bytes per full warp. Each CTA uses 256 threads and 4 KiB shared memory. Hardware runs 1,008 CTAs across 84 SMs. Each simulation runs the proportional grid of 12 CTAs on one SM. The GPU occupancy API and both simulator builds report a maximum of five resident CTAs per SM for this kernel. The output checksum covers every thread. The executable SHA-256 is `7104ef5cf480fa97d30d22a781daf068a9a11c8cf02e963bb55a5df41f0cca8e`. [Benchmark source](attention_bandwidth.cu)

Both simulator builds start at FlashGPU-Sim `b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd`. One uses upstream source and the other applies the frozen E4 patch. Both use the 5080 configuration on one modeled SM with PTX reordering disabled. The sweep changes the shared-memory byte budget independently on each build. A budget of zero permits all requested bytes in the next grant. The stock 5090 preset uses that default. The E4 preset uses 63 B/SM-cycle. [Frozen integration](../../../../model/README.md) · [Simulation driver](run-sim.sh)

For each pair of loop lengths, divide the increase in total payload by the increase in elapsed core cycles and the number of SMs. This removes fixed launch and setup costs. The short and long pairs use 4→16 and 128→256 iterations, respectively. For hardware the primary denominator uses Nsight kernel activity durations and sampled SM clocks. Ten warmed launches at each loop length give 127.29 B/SM-cycle for the long pair. An independent 40 CUDA event intervals per length give 126.96. Simulator cycles come directly from the timing engine.

## Where the throughput changes

| Implementation | Shared byte budget (B/SM-cycle) | Measured cycles per warp matrix load | Measured payload (B/SM-cycle) |
| --- | ---: | ---: | ---: |
| Physical RTX 5080 | Hardware | 4.02 | 127.29 |
| Pinned upstream | Unlimited | 5.00 | 102.43 |
| Pinned upstream | 128 | 5.00 | 102.43 |
| Pinned upstream | 63 | 7.00 | 73.14 |
| Frozen E4 patch | Unlimited | 5.00 | 102.43 |
| Frozen E4 patch | 128 | 8.00 | 64.00 |
| Frozen E4 patch | 63 | 13.00 | 39.39 |
| Upstream diagnostic, unlimited grant bypassed after dispatch | Unlimited | 4.00 | 127.99 |

The table uses 128→256 loops. Cycles per warp matrix load measure the steady throughput of this instruction stream, including loop overhead. They do not measure a dependent instruction's latency. All 28 simulated launches checked the 3,072 output lanes and executed the expected eight matrix-load sites on each loop iteration. [Checked simulator measurements](simulation.csv) · [Raw simulator evidence](simulation.tar.gz) · [Build and reproduction commands](simulation.md)

A full warp returns 512 bytes. The upstream implementation first consumes four dispatch cycles for x4, then asks the shared-memory service for bytes. With an unlimited budget the grant still arrives on the next cycle, producing the observed five-cycle spacing. A diagnostic build bypassed just that unlimited grant for a local x4 matrix load after dispatch. Its interval fell from 5.00 to 4.00 cycles per load with identical outputs. [Diagnostic patch](diagnostic-handshake.patch)

With a finite 63-byte allowance the upstream byte accounting charges 128 B for this warp instruction, requiring three grant cycles. The E4 patch counts its full 512 B, requiring nine. The measured steady intervals match four dispatch cycles followed by three or nine grant cycles. At 128 B/SM-cycle, the E4 patch charges four dispatch cycles and four grant cycles. Counting the payload correctly is necessary when clients compete; charging those bytes *after* the complete dispatch delay makes this isolated instruction stream much slower than hardware. The experiment isolates that serialization for this access pattern. It does not determine how simultaneous TMA writes and matrix loads share the real SM's banks.

The 5090 and 5080 share the SM120 instruction family. The measurements above compare simulator implementations on fixed per-SM work using the 5080 configuration. The [attention-only native runner](../native/README.md) reuses the E4 kernel object and captured page lists for a board-level comparison. On the RTX 5080 this isolated kernel took 1.550 ms for each seed and all BF16 outputs matched bitwise. Native RTX 5090 timing remains open. The isolated microbenchmark measures one instruction stream and does not give a corrected full-attention time or a fraction of the E4 timing error attributable to matrix loads.

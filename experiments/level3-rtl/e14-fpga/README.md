# E14. FPGA prototype

Keep Xilinx U250 build configurations, board-run instructions, and readback analysis here. Record the scaled compute resources, shared memory, and external bandwidth for each design.

Report output checks, board cycles, post-route frequency, runtime, and resource use. Identify the configuration corresponding to each bitstream.

## OpenBPU4 bring-up

Use the [two-core U250 configuration](../../../doc/openbpu4/proposal.md#1-two-core-and-four-core-clusters) for the first functional prototype. This section specifies the wrapper and acceptance criteria. The current [build](../../../integration/openbpu4/build.sh) elaborates a simulation system. There is no U250 build target or board result yet.

### Kernel wrapper and memory

1. Check the installed base and shell partitions against the [XDMA 4_1 platform](https://docs.amd.com/r/en-US/ug1120-alveo-platforms/U250-Gen3x16-XDMA-4_1-Platform). Record the platform ID, XRT and tool versions, requested kernel clock and the clock actually programmed. Keep RTL development checks, including synthesis, on the RTX 5080 host.
2. Wrap two `NutCore` instances and the [tensor sources](../../../rtl/openbpu4/files.f) as one RTL kernel with eight physical SIMT lanes per core and two local K16 dot units per core. Verify four K16 units across the cluster. Test the proposed FP16 M2N16K16 path separately from the existing BF16 and MXFP4 replay once its encoding is defined. Check that both cores can issue concurrently to their own units. Confirm the elaborated lane counts independently of the 32-thread warp mask. Retain the [pinned host and patch](../../../integration/openbpu4/README.md). The [simulation generator](../../../integration/openbpu4/OpenBPU4Main.scala) selects `SimTop` with tracing. A synthesis entry must preserve the resolved host wiring with `OpenBPU4=true`, disable `OpenBPU4Trace`, omit test monitors and leave `OPENBPU4_TC_TEST_STALLS` undefined.
3. Pass two 64-byte-aligned device buffer addresses, the expected CTA count per core and a timeout through AXI4-Lite control. Stage both buffers in `DDR[0]`. Hold both cores in reset while loading identical instruction RAMs. Allocate 512 KiB for data and initialize each 256 KiB half independently. For core ID `i`, use `data_base = data_buffer + i * 0x40000`. Release reset synchronously at the boot vector, with the adapter's active-low reset driven by the inverse of the core reset. Reject a restart until the prior run has drained.

| Core byte range, exclusive end | Board mapping | M3 contents |
| --- | --- | --- |
| `[0x80000000,0x80008000)` | 32 KiB instruction RAM preloaded from the code buffer | Reset vector at the base, completion loop at `0x80004000`. |
| `[0x10000000,0x10040000)` | 256 KiB data buffer in DDR, addressed as `data_base + (addr - 0x10000000)` | 54 × 3,072 B of input panels in the first 162 KiB, weights at `0x1002a100`, results at `0x1002a200`, constants at `0x1003c000`. |

Decode the [image generator's](../../../integration/openbpu4/msa/make_image.py) hex words as little-endian 32-bit code and 64-bit data. Keep the device buffer bases and translated AXI addresses at 64 bits. Check the entire access against the core range before translation. Fault on an unsupported command, unexpected MMIO, out-of-range access, AXI error or timeout. Expose the first error and failing address to the host.

Preserve the [SimpleBus behavior](../../../test/openbpu4/kernel_tb.sv) at the core pins. Arbitrate round-robin between requesting cores. Keep one cluster data transaction outstanding and hold its owner through the final response. Route each response and error to the issuing core and report its ID on a fault. Fetch an aligned 64-byte line over AXI4. For a burst starting at doubleword `i = addr[5:3]`, return doublewords `(i+j) mod 8` for `j = 0..7`, with read-last on the eighth transfer. Use the same wrap for instruction refills. A single read returns only the addressed doubleword. Hold responses stable when stalled. For a store, shift the eight byte enables and the 64-bit data into the addressed doubleword of the 512-bit line. Acknowledge the store only after the AXI write response. Keep the DMA input panels immutable because the DMA port bypasses L1D.

### Acceptance and measurement

Adapt the [barrier program](../../../test/openbpu4/kernel.py) for board readback. It starts a four-warp CTA followed by a fresh one-warp CTA. The [simulation checker](../../../test/openbpu4/check_kernel.py) observes register commits. For the board, export per-warp results for thread IDs, private FP registers and D, and latch whether the producer advanced while a consumer was parked. Check thread IDs at every eight-thread boundary and verify a shuffle between logical lanes 0 and 31. Check that the fresh CTA sees phase 0 and unwritten TMEM.

Next run the [two-case M3 image](../../../integration/openbpu4/msa/README.md), which starts two sequential one-warp CTAs. Run each image on both cores. Count two actual CTA releases per core and four per image. Check both cores independently, including a run with distinct input panels and matching local phase IDs. Generate expected records separately for each input. Before reporting success to the host, require all four releases, idle tensor and copy paths, all expected result bytes written and all cache and bridge stores visible in DDR. An instruction fetch from the completion loop alone cannot establish any of these conditions.

Synchronize the data buffer back to the host and inspect each core’s two 96-byte records at `0x1002a200 + 96 * case_id`. Use the [independent fixture](../../../integration/openbpu4/msa/fixture.cpp) and the [checker layout](../../../integration/openbpu4/msa/check.py). For each record, verify ten stage IDs 0–9 at byte 0, three FP32 scores at 40, two selected IDs at 52, zero error flags at 60 and all sixteen BF16 outputs at 64. Check exact values and single-write byte coverage. Detect missing and duplicate writes with byte strobes in the wrapper. The field named `cycles` holds stage IDs.

Capture each CTA's counters before release clears them. Use synthesizable counters for the following checks.

| Check | Per M3 case |
| --- | --- |
| Panel delivery | 32 transfers, 1,536 read bursts, 12,288 accepted 64-bit beats and 768 scratchpad line writes. |
| Tensor work | 12 MXFP4 and 20 BF16 commands, 2,048 writeback fragments and 16,384 acknowledged D words. |
| Synchronization and overlap | 64 phase waits and wakes, zero polling instructions. Count accepted local dot groups by format during copies and on accepted DMA beats. Verify overlap in each lower-half score MMA with the upper-panel copy in an isolated run. Under contention, report overlap and arbitration stalls per core. |
| Elapsed cycles | Subtract the first accepted MMA edge from the last accepted final-output LSU store edge, following the [monitor](../../../integration/openbpu4/msa/result_monitor.sv). Measure reset release through final DDR drain separately. |

Report runtime using the actual user clock. Record host transfers separately. Save source and image hashes, the build command, bitstream identity, per-SLR utilization, timing constraints, routed setup and hold slack, clock, counters and readback checks with the [run record](../../run-record.md) under the main checkout's local `experiments/level3-rtl/e14-fpga/results/<run-id>/` directory.

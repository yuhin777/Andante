# Real-warp sparse attention

This replay runs the two [Vortex sparse-attention cases](../../vortex/msa/README.md) on the integrated OpenBPU SM. Each case launches one 32-lane warp. The four-warp phase regression runs separately in the full-core suite. Both hosts use the same panel generator, independent high-precision reference, BF16 rounding and scalar softmax polynomial.

The 54 panels occupy global physical addresses starting at `0x10000000`. The machine program scores three 128-token blocks using twelve block-scaled MXFP4 MMAs, selects a historical block, and keeps the last block as a sink. Only then does it fetch the selected blocks' K/V panels. It computes the BF16 query-key products, normalizes the logits, repacks the rounded weights for the BF16 probability-value products and combines the two selected blocks. No weights, selected indices or expected outputs are present in the instruction or data image.

The issuer binds the completion of each copy or MMA to a CTA transaction slot. A masked ordinary LSU store writes scalar metadata from lane zero. Sixteen lanes write the final BF16 vector. The host uses its LSU for the XOR peer exchange in the warp reductions. Vortex uses its native shuffle instruction.

## Run on the RTX 5080

Build the integrated core using the [OpenBPU4 instructions](../README.md), then run the following command from the repository root. Set `CROSS_COMPILE` to the RV64 bare-metal toolchain prefix if needed.

```sh
integration/openbpu4/msa/run.sh build/openbpu4/integrated/kernel/obj/Vkernel_tb build/openbpu4-msa
```

The checker requires exact block scores, both indices, every final BF16 bit, one write per result byte at both the LSU and global interface, and matching CTA allocation/release. It checks every copied line against the original panel bytes, all 32 MMA descriptors, all D acknowledgements, the x16 windows and completion credits. The shared fixture computes expected values on the CPU separately from the wavefront program.

## Timing boundaries

Both replays measure rising-edge differences in simulated core cycles. End-to-end timing starts at the first accepted tensor command and ends at the last accepted final-output LSU store. Per-stage totals sum transaction intervals, which can overlap across categories.

| Interval | Start | End |
| --- | --- | --- |
| Panel | Accepted copy descriptor | Copy completion credit |
| MMA | Accepted tensor command | MMA completion credit |
| Synchronization | First phase-wait request | Successful poll retirement on OpenBPU or wake on Vortex |
| Readback | Accepted x16 load | Transfer of beat 15 |

The OpenBPU software polls the phase bit. Each wait interval includes retries and the instructions between them. Vortex can suspend the waiting warp. The per-stage and end-to-end intervals are printed by the two trace checkers.

## Remaining host differences

| Vortex Blackwell interface | OpenBPU4 interface exercised here |
| --- | --- |
| A 1D DXA descriptor specifies the transfer geometry | COPY accepts a physical source and a fixed 3,072-byte packed panel |
| A phase wait can park the issuing warp | The warp reads TEST until the phase changes |
| Native warp shuffle exchanges peer values | The XOR reduction uses an LSU store and load per lane and stride |
| LD16/ST16 move a window through FP registers | A warp-private window uses SET and GET for lane-local values |
| MMA can select TMEM as the A source | The OpenBPU instruction takes scratchpad A and B. The sparse kernel uses this source for all products |

The shared backend implements the same BF16 and block-scaled MXFP4 array and returns the same FP32 tile layout for these workloads. The functional coverage applies to this reduced attention geometry. No synthesis, clock-frequency or area measurements are included.

## RTX 5080 replay results

The case inputs, packed panels and precision oracle are shared. On the host before the scalar corrections (#19), the same two-case binary reached its pass PC, but wrote −infinity for every block score, chose (0,2) twice and wrote BF16 0x7fc0 for all 32 outputs. On #20 the actual LSU and external stores matched the following scores, indices and 16 BF16 words per case. The Vortex replay returned the same bits.

| Case | FP32 scores | IDs | BF16 output in lane order |
| --- | --- | --- | --- |
| 0 | 17, 48, −10.75 | 1, 2 | `412b 4130 4131 4132 4133 4132 412a 4132 4134 4132 4132 4132 4129 412b 4130 4131` |
| 1 | 48, 17, −10.75 | 0, 2 | `4114 4114 4116 4116 4117 4117 410e 4116 4119 4117 4116 4116 410e 4114 4114 4116` |

| Cycles | Vortex 0 | OpenBPU4 0 | Vortex 1 | OpenBPU4 1 |
| --- | ---: | ---: | ---: | ---: |
| First command to final output store | 73,852 | 192,857 | 72,418 | 190,356 |
| Panel transfer intervals | 12,530 | 13,824 | 12,448 | 13,824 |
| MMA intervals | 2,502 | 2,502 | 2,502 | 2,502 |
| Synchronization intervals | 8,231 | 3,300 | 8,149 | 3,300 |
| x16 readback intervals | 2,813 | 1,680 | 2,809 | 1,680 |

Each OpenBPU case performed 32 copies and 32 MMAs. All 1,536 burst addresses, 12,288 external 64-bit response beats, 768 local writes and 16,384 D acknowledgements were checked. In each case 384 dot issues occurred during a copy, including 342 on a physical response beat and 24 on a scratchpad write. Vortex had 374/384 dot issues during a copy and 53/54 coincident local writes. On both hosts, every upper score panel overlapped its lower-panel multiplication in this replay.

The OpenBPU bus model delivered each fixed panel in 432 cycles. Its x16 loads took 40 cycles each, including seven cycles to the first beat. On Vortex case 0, the 42 loads also spent 294 cycles waiting for their first beat. The remaining first-to-last beat transfers used 2,519 cycles on Vortex and 1,386 on OpenBPU. Software wait times depend on when the warp reaches its wait instruction relative to the completion credit.

The following disjoint software regions cover the whole command-to-store interval. Internal boundaries are LSU handshakes for the selected, keys-ready, weights-ready and partial-ready stage markers. QK, softmax and PV each include both selected blocks.

| Software region | Vortex 0 | OpenBPU4 0 | Vortex 1 | OpenBPU4 1 |
| --- | ---: | ---: | ---: | ---: |
| Block scores and selection | 15,873 | 41,671 | 15,467 | 39,914 |
| Selected QK | 8,799 | 20,424 | 8,456 | 20,412 |
| Softmax and weights | 12,187 | 54,994 | 11,780 | 54,330 |
| PV and block partials | 33,826 | 65,336 | 33,652 | 65,268 |
| Final combine through output store | 3,167 | 10,432 | 3,063 | 10,432 |

The largest measured difference is in the softmax and weights region. Per CTA the OpenBPU LSU accepted 1,120 stores for the XOR exchanges; it also accepted 10,528/10,496 lane-stack stores across the two programs' respective CTA lifetimes. Final output stores spanned 180 cycles on OpenBPU and shared a single edge on Vortex. These counts describe the actual code, compiler and memory service used here. Isolating the cost of each individual instruction requires a separate controlled comparison.

The machine image SHA-256 is `449d1fcac495138a1cc33a7587d3b0c69aaeaa5b15b7ea7f72fc76937aac01fc`. The panels SHA-256 is `378104a187d1cb97cce9cfe39346a276204edc147ce6d059ebc71ab622637c7a`. The OpenBPU generated NutCore SHA-256 is `63b9bd88d84050d57778004affd313ab4e811d01db86f080b773f22e72b9eaf7`.

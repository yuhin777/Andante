# Real-warp sparse attention

This replay runs the two [Vortex sparse-attention cases](../../vortex/msa/README.md) on the integrated OpenBPU4 SM (`NutCore` with `OpenBPU4=true`). Each case launches one 32-lane warp; the four-warp phase regression runs separately in the [full-core test suite](../../../test/openbpu4/README.md). Both hosts share the same panel generator, independent double-precision reference, BF16 rounding, and scalar softmax polynomial.

The 54 packed panels occupy global physical addresses starting at `0x10000000`. Compiled with `-O2` ([run.sh](run.sh)), [kernel.cpp](kernel.cpp) programs 1D DXA descriptor slot 0 (`ob4_dxa_program_1d` for 3,072-byte panels), initializes E8M0 scales at column `496` via `ob4_tmem_st(496, &scales)`, scores three 128-token blocks with twelve MXFP4 MMAs overlapping upper score panel transfers (`ob4_dxa_issue_1d` with inline barrier binding and hardware `ob4_phase_wait`), reduces block scores via 1-cycle `ob4_shfl_bfly` (`SHFL.BFLY`), writes selected IDs, fetches the selected K/V panels via 1D DXA, computes BF16 QK (`ob4_mma_bf16`), normalizes logits and repacks BF16 weights (`ob4_tmem_ld_word` + `ob4_store_line`), runs BF16 PV (`ob4_mma_bf16` / `ob4_mma_accum_bf16`), and combines partials into 16 BF16 outputs written by lanes `0..15` using masked `sh` stores (coalesced into 64-bit `SimpleBus` stores). No weights, selected indices, or expected outputs reside in the instruction or data image.

## Run on the RTL verification host

Run on ICT server 32 by default (fall back to the RTX 5080 server only if ICT server 32 cannot be reached, unless another server is explicitly specified). Build the integrated core using the [OpenBPU4 instructions](../README.md), then run from the repository root (`CROSS_COMPILE` defaults to `riscv64-unknown-elf-`):

```sh
integration/openbpu4/msa/run.sh build/openbpu4/integrated/kernel/obj/Vkernel_tb build/openbpu4-msa
```

[check.py](check.py) requires exact FP32 scores, selected block IDs, all 32 final BF16 bits, single-write byte strobes at both the LSU and DRAM interfaces, non-overlapping CTA lifetimes, zero `OP_TEST` polls, exact panel copy payloads across all 32 transfers (`1,536` 64B bursts, `12,288` 64-bit beats, `768` scratchpad line writes per CTA), all 32 `OB4_MSA_CMD` descriptors (`flags = [1, 3]*6 + ([0, 0, 0] + [2]*7)*2`), `2,048` dot issues, `16,384` D acknowledgements, `42` `OP_LD16` + `1` `OP_ST16` window transfers per CTA, `64` `OB4_WAIT`/`OB4_WAKE` pairs per CTA, overlap between dot issues and active copies/bus beats, and `0` XOR-exchange LSU stores.

## Timing boundaries

Both replays measure rising-edge differences in simulated core cycles (`Vkernel_tb` on OpenBPU4, `rtlsim` on Vortex). End-to-end timing runs from the first accepted tensor command (`OB4_MSA_CMD`) to the last accepted final-output LSU store byte (`OB4_LSU_STORE`). Per-stage totals sum individual transaction intervals, which can overlap across categories.

| Interval | Start | End |
| --- | --- | --- |
| Panel | Accepted copy/DXA start (`OB4_CPSTART`) | Final scratchpad line write (`OB4_CPDONE`) |
| MMA | Accepted backend record (`OB4_ACCEPT`) | MMA completion barrier credit (`OB4_DONE`) |
| Synchronization | Accepted legal `OP_PHASE_WAIT` (`OB4_WAIT`) | Hardware phase-flip wake edge (`OB4_WAKE` on OpenBPU4; `VBW_WAKE` on Vortex) |
| Readback | Accepted `OP_LD16` (`OB4_WIN`, `store=0`) | Transfer of beat 15 (`OB4_RDATA` beat 15) |

OpenBPU4 uses hardware `OP_PHASE_WAIT` (zero `OP_TEST` polls), parking the waiting warp in `Frontend_SIMD`/`SIMD_ISU`/`WarpScheduler` right after issuing each copy or MMA until `OB4_WAKE`. Consequently, OpenBPU4's `Synchronization` total captures almost the entire unoverlapped wait across all 32 copies and 32 MMAs per CTA (`15,492` / `15,496` cycles).

## OpenBPU4 vs. Vortex host comparison

| Feature | Vortex Blackwell reference | OpenBPU4 current implementation |
| --- | --- | --- |
| 1D DXA | `vx_dxa_issue_1d_wg` (descriptor slot, 1D coordinate, inline barrier bind) | `OP_DXA_DESC` (`ob4_dxa_program_1d`) + `OP_DXA_ISSUE_1D` (`ob4_dxa_issue_1d`, 8 slots, 1..512 128B lines, inline barrier bind); MSA uses 3,072B panels |
| Phase synchronization | Hardware warp park (`barrier.wait`) | Hardware `OP_PHASE_WAIT` (`ob4_phase_wait`, zero `OP_TEST` polls) |
| Warp shuffle | Native `vx_shfl_bfly` | 1-cycle `ALU_SIMT` `SHFL.BFLY` (`ob4_shfl_bfly`, zero XOR-exchange LSU stores) |
| TMEM x16 window | `vx_blackwell_tmem_ld`/`st` directly through `f0..f15` | Direct `f0..f15` `OP_LD16`/`OP_ST16` (`ob4_tmem_st`, `ob4_tmem_ld_word` folding one index with 3 GPRs) |
| TMEM operand A (`A_TMEM`) | `VX_BLACKWELL_A_TMEM` (`flags[4]`) supported in hardware; MSA kernel uses SMEM A (`flags` `{0..3}`) | `OB4_MMA_A_TMEM` (`rs2[29]`, `cmd_flags[4]`) supported for BF16 & MXFP4 (verified in `tmem-a`); this MSA kernel likewise uses SMEM A (`flags` `{0..3}`) to match Vortex 1-to-1 |
| LSU coalescing & build | `VX_mem_unit` intra-warp coalescing; Vortex RV32F LLVM | `SIMD_EXU.scala` 64-bit `SimpleBus` intra-dword coalescing; RV64 `-O2` build |
| SMEM & memory port | Unified 64 KiB banked LMEM shared by LSU, DXA, and TC (`lmem_dma_arb`) | Private 64 KiB scratchpad inside `openbpu4_tc` (softmax weights staged via `ob4_store_line`); `tensorDma` shares `io.dmem.mem` with L1D cache via `SimpleBusCrossbarNto1` |

The shared backend implements the same BF16 and block-scaled MXFP4 array and returns the same FP32 tile layout for these workloads. Functional coverage applies to this reduced attention geometry. All OpenBPU4 numbers below are RTX 5080 Verilator RTL simulation cycles (`Vkernel_tb`); **ASIC synthesis, clock frequency, and area have not been measured**.

## RTX 5080 replay results

Both cases matched the independent golden reference and Vortex outputs bit-for-bit across all scores, selected IDs, and 32 BF16 outputs:

| Case | FP32 scores | IDs | BF16 output in lane order |
| --- | --- | --- | --- |
| 0 | `17.0, 48.0, -10.75` | `1, 2` | `412b 4130 4131 4132 4133 4132 412a 4132 4134 4132 4132 4132 4129 412b 4130 4131` |
| 1 | `48.0, 17.0, -10.75` | `0, 2` | `4114 4114 4116 4116 4117 4117 410e 4116 4119 4117 4116 4116 410e 4114 4114 4116` |

### Cycle breakdown vs. Vortex Blackwell

| Cycles / counter | Vortex 0 | OpenBPU4 0 | Vortex 1 | OpenBPU4 1 |
| --- | ---: | ---: | ---: | ---: |
| First command to final output store (`cmd-to-store`) | 73,852 | 67,558 | 72,418 | 65,665 |
| Panel transfer intervals (`panel`) | 12,530 | 13,824 | 12,448 | 13,824 |
| MMA intervals (`mma`) | 2,502 | 2,502 | 2,502 | 2,502 |
| Synchronization intervals (`sync`) | 8,231 | 15,492 | 8,149 | 15,496 |
| x16 readback intervals (`read`) | 2,813 | 1,680 | 2,809 | 1,680 |
| Dot issues while copy live (`dot-while-copy-live`) | 374 | 384 | 384 | 384 |
| Dot issues coincident with copy write (`dot-with-copy-write`) | 53 | 24 | 54 | 24 |
| Dot issues coincident with bus beat (`dot-with-bus-beat`) | — | 342 | — | 342 |
| CTA span (`CTA_BEGIN..CTA_END`) | — | 270..87,268 | — | 87,280..165,696 |

Disjoint software regions partition the `cmd-to-store` span at the LSU handshakes for the `selected`, `keys*_ready`, `weights*_ready`, and `partial*_ready` stage markers (QK, softmax, and PV each sum both selected blocks):

| Software region | Vortex 0 | OpenBPU4 0 | Vortex 1 | OpenBPU4 1 |
| --- | ---: | ---: | ---: | ---: |
| Block scores and selection (`score`) | 15,873 | 22,647 | 15,467 | 21,071 |
| Selected QK (`qk`) | 8,799 | 8,832 | 8,456 | 8,816 |
| Softmax and weights (`softmax`) | 12,187 | 17,435 | 11,780 | 17,232 |
| PV and block partials (`pv`) | 33,826 | 13,483 | 33,652 | 13,401 |
| Final combine through output store (`combine`) | 3,167 | 5,161 | 3,063 | 5,145 |

Per CTA, OpenBPU4 recorded `0` XOR-exchange LSU stores (eliminated by `SHFL.BFLY`), `3,520` (Case 0) and `3,488` (Case 1) lane-stack LSU stores, and a `36`-cycle first-to-last final output store span (coalesced via 64-bit `SimpleBus` stores across lanes `0..15`; Vortex shared a single edge). Note that these observations describe the compiled `-O2` kernel, hardware configuration, and testbench memory model (`Vkernel_tb`); isolating individual architectural contributions requires controlled single-feature comparisons.

### Reproducibility digests and trace counts

| Artifact / trace log | Verified digest or event count |
| --- | --- |
| `NutCore.v` (integrated) SHA-256 | `7fa05c2d76817307dae614a0cfbf70f620581a7a05340e0adadc9d37745a5089` |
| `kernel.hex` SHA-256 | `8287374d13cdda556ba3e066e25becee8321b72edb68be7e17a34c67d57fc584` |
| `panels.bin` SHA-256 | `378104a187d1cb97cce9cfe39346a276204edc147ce6d059ebc71ab622637c7a` |
| `host.log` (`17,643` total lines) | `OB4_CTA_BEGIN=2`, `OB4_CTA_END=2`, `OB4_REQ=920`, `OB4_WB=16719` |
| `backend.log` (`100,407` total lines) | `OB4_KERNEL_PASS=1`, `OB4_LSU_STORE=7176`, `OB4_WAIT=128`, `OB4_WAKE=128`, `OB4_WIN=86`, `OB4_RDATA=1344`, `OB4_MSA_CMD=64`, `OB4_DOTISSUE=4096`, `OB4_ACK=32768`, `OB4_CPSTART=64`, `OB4_CPDONE=64` |

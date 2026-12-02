# Vortex v3.0 Integration for the Single-TC M32N64 Blackwell-Style Tensor Core

This integration kit patches Vortex v3.0 (pinned at commit `7fe19369587c087f902c3e2bc2add612aa910a95`) so each RV32F core replaces the upstream `VX_tcu_unit` with `VX_blackwell_unit` wrapping the single-TC M32N64 `vbw_subsystem_top`. See [proposal.md](../../doc/vortex_blackwell/proposal.md) and [supported_instructions.md](../../doc/vortex_blackwell/supported_instructions.md) for the microarchitecture and kernel ISA contract.

## Architecture Summary

- **Core geometry**: RV32F, 1 core, 4 warps, 32 threads (`SIMD_WIDTH = 32`), 1 issue slot, 64 KiB banked local memory (32 banks × 4 B = 128 B/cycle DMA port).
- **SMEM priority**: `lmem_dma_arb` (`ARBITER = "P"`) assigns `LMEM_DMA_TCU_IDX = 0` and `LMEM_DMA_DXA_IDX = 1`, giving TC operand refills strict priority over DXA writes and LSU accesses.
- **TMEM partition**: 32 rows × 512 columns of 32-bit cells (64 KiB) owned by one active CTA per core. All hardware warps address the same 32 rows (`row = lane`).
- **Instruction encodings**: CUSTOM-0 (`0x0b`), funct7 `0x35`, funct3 `{3: MMA, 5: TMEM LD, 6: TMEM ST}`; upstream TCU (`7'h02`) is disabled when `VX_CFG_VORTEX_BLACKWELL_ENABLE` is set. CSR `0xCCF` (`vx_blackwell_columns()`) returns `512`.
- **CTA lifecycle**: `VX_cta_dispatch` admits one active CTA at a time and holds the next CTA until all warps commit (`VX_scheduler`) and all in-flight MMAs, explicit windows, and pending CTA transaction-barrier releases drain (`blackwell_backend_busy`).

## Building and Running on the RTX 5080 Host

Run all RTL builds and simulations on the RTX 5080 machine (never locally on macOS). Override `VORTEX_SOURCE`, `VORTEX_BUILD`, and `VORTEX_TOOLS` if using custom absolute paths.

```bash
export VORTEX_TOOLS="$HOME/tools"
integration/vortex/prepare.sh
(cd build/vortex-rv32 && ./ci/toolchain_install.sh --riscv32 --llvm --libcrt32 --libc32 --verilator)
integration/vortex/run-smoke.sh
```

To enable per-CTA hardware counter summaries (`VBW_CTA ...`) during RTL simulation, set:

```bash
export VORTEX_BLACKWELL_CONFIGS="-DVX_BLACKWELL_METRICS"
integration/vortex/run-smoke.sh
```

## Smoke Test Coverage (`smoke/`)

`vortex_blackwell_smoke` executes four consecutive 64-thread (2-warp) CTAs and verifies all 10,240 FP32 output cells bit-for-bit on the host against an independent C++ BF16 K16 / MXFP4 K64 reference verifier, alongside launch and window status markers:

- **CTA 0**: Capacity query (`512` columns), multi-warp register-window tests confirming warp 0 and warp 1 access the same 32 rows (`row = lane`), unaligned bases, `UINT32_MAX` data preservation, rejected OOB and non-uniform-base window behavior, followed by the `compute_tile` BF16 SMEM overwrite + DXA + CTA barrier + x16 window readback flow.
- **CTA 1**: Concurrent DXA transfer overlapping an executing MMA, two back-to-back queued BF16 SMEM MMAs accumulating on the same `d = 448` (`Δ = 0`), a malformed launch queued between two legal launches (exercising 2-record backpressure and in-order barrier delivery), and a fire-and-forget retirement MMA draining across CTA exit.
- **CTA 2**: MXFP4 SMEM overwrite with unequal K32 E8M0 scales at `scale_a = 496` (1 column) and unaligned `scale_b = 497` (2 columns), plus rejected launches for D overlapping `scale_a`, D overlapping `scale_b`, and illegal N code (`flags[3:2] = 1`).
- **CTA 3**: BF16 TMEM A (`a = 504`, `d = 440`) and MXFP4 TMEM A (`a = 504`, `d = 4`, unequal K32 scales), plus rejected launches for misaligned TMEM A, out-of-bounds TMEM A, D overlapping TMEM A (`a = 504`, `d = 448`), and misaligned D.

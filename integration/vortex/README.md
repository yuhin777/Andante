# Vortex v3.0 Integration for the Single-TC M32N64 Blackwell-Style Tensor Core

This integration kit patches Vortex v3.0 (pinned at commit `7fe19369587c087f902c3e2bc2add612aa910a95`) so each RV32F core replaces the upstream `VX_tcu_unit` with `VX_blackwell_unit` wrapping the single-TC M32N64 `vbw_subsystem_top`. See [proposal.md](../../doc/vortex_blackwell/proposal.md) and [supported_instructions.md](../../doc/vortex_blackwell/supported_instructions.md) for the microarchitecture and kernel ISA contract.

## Architecture Summary

- **Core geometry**: RV32F, 1 core, 4 warps, 32 threads (`SIMD_WIDTH = 32`), 1 issue slot, 64 KiB banked local memory (32 banks × 4 B = 128 B/cycle DMA port).
- **Configuration dependency**: Enabling `-DVX_CFG_VORTEX_BLACKWELL_ENABLE` requires both `-DVX_CFG_EXT_TCU_ENABLE` and `-DVX_CFG_TCU_WGMMA_ENABLE`; `VX_define.vh` enforces this at compile time.
- **SMEM priority**: `lmem_dma_arb` (`ARBITER = "P"`) assigns `LMEM_DMA_TCU_IDX = 0` and `LMEM_DMA_DXA_IDX = 1`, giving TC operand refills strict priority over DXA writes and LSU accesses. `VX_mem_unit.sv` checks this priority with simulation `RUNTIME_ASSERT`s and counts live TC-over-DXA contention wins (`tcu_dxa_wins`) under `-DVX_BLACKWELL_METRICS`.
- **Non-blocking third MMA stall**: `VX_scoreboard.sv` holds a TMEM window burst's lock-acquiring beat 0 until the TC queue is empty and `VX_blackwell_unit` is idle (`blackwell_unit_idle`), preventing a stalled 3rd MMA from letting another warp's TMEM window hold `fu_locked` across unrelated warps. While any ready window beat 0 is waiting on TC idle/empty, single-beat TC ops yield so continuous MMA streaming cannot starve a window.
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

To enable per-CTA hardware counter summaries (`VBW_CTA ...`, including `tcu_dxa_wins`) during RTL simulation, set:

```bash
export VORTEX_BLACKWELL_CONFIGS="-DVX_BLACKWELL_METRICS"
integration/vortex/run-smoke.sh
```

## Smoke Test Coverage (`smoke/`)

`vortex_blackwell_smoke` executes four consecutive 96-thread (3-warp) CTAs and verifies all 16,384 FP32 output cells (8 tiles) bit-for-bit on the host against an independent bit-exact C++ BF16 K16 / MXFP4 K64 reference verifier, alongside launch status markers, window error masks, barrier ordering timestamps, live 2-record cross-command RAW launch-overlap spans (`< 64` cycles), and 3-warp progress timestamps:

- **CTA 0**: Capacity query (`512` columns), multi-warp register-window tests confirming warp 0 and warp 1 access the same 32 rows (`row = lane`), unaligned bases, `UINT32_MAX` data preservation, rejected OOB and non-uniform-base window behavior, followed by the `compute_tile` BF16 SMEM overwrite + DXA + CTA barrier + x16 window readback flow (Tile 0).
- **CTA 1**: Multi-panel DXA transfer overlapping two back-to-back MMAs (driving live TC-over-DXA contention on `lmem_dma_arb`, checked via `RUNTIME_ASSERT`), back-to-back BF16 SMEM Δ=0 accumulate (`d = 448`, Tile 1) and Δ=+4 accumulate (`d_old = 0, d_young = 4` with preloaded non-zero `C_ext` in `[64, 68)`, Tile 2), `L1 -> M -> L2` with three separate CTA barriers verifying in-order completion cycles (`cyc(L1) <= cyc(M) < cyc(L2)`), a 3-warp regression test confirming Warp 2 completes independent straight-line ALU work after Warp 1 queues a TMEM window and strictly before Warp 0's stalled 3rd MMA finishes, and a fire-and-forget retirement MMA draining through the backend before CTA exit (`tcu_dxa_wins` and `VBW_CTA` counters reported under `-DVX_BLACKWELL_METRICS`).
- **CTA 2**: MXFP4 SMEM overwrite with unequal K32 E8M0 scales at `scale_a = 496` (1 column) and unaligned `scale_b = 497` (2 columns, Tile 3), rejected launches for D overlapping `scale_a`, D overlapping `scale_b`, illegal N code (`flags[3:2] = 1`), reserved flag bit 5, nonzero `rs2` lane 3, and a lane-0-inactive launch invoked by lane 1 (verifying `UINT32_MAX` replication to active non-zero lanes and barrier settlement), plus a back-to-back cross-command BF16 -> MXFP4 `scale_a`-in-older-D full-drain RAW sequence (Tile 4).
- **CTA 3**: BF16 TMEM A (`a = 504`, `d = 440`, Tile 5), a back-to-back cross-command BF16 SMEM -> BF16 TMEM A RAW sequence (`d_old = 64`, `a_young = 72`, `d_young = 128`, Tile 6), MXFP4 TMEM A (`a = 504`, `d = 4`, unequal K32 scales, Tile 7), plus rejected launches for misaligned TMEM A, out-of-bounds TMEM A, D overlapping TMEM A (`a = 504`, `d = 448`), and misaligned D.

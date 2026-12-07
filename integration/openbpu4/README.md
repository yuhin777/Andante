# OpenBPU4 Blackwell-style tensor path

See the [microarchitecture and U250 configuration](../../doc/openbpu4/proposal.md) for resource sizing and timing, the [instruction reference](../../doc/openbpu4/supported_instructions.md) for kernel programming, and [E14](../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up) for the proposed board wrapper and readback checks. The build below targets single-core RTL simulation on the RTX 5080 host. The proposed four-core simulator and two-core U250 cluster target four and eight local K16 dot units per core respectively. Each core has eight physical SIMT lanes in both proposals. Both preserve 32 logical threads per warp. The implementation and cycle counts below describe the current full-width core.

The integration replaces OpenBPU3-SM's legacy `MAT4X4` unit with an asynchronous Blackwell-style tensor unit, native warp shuffle, hardware phase parking, and intra-warp 64-bit LSU coalescing on the 32-lane core. The shared backend (`vbw_subsystem_top`) serves BF16 and block-scaled MXFP4 MMA commands, TMEM, and completion tracking through [openbpu4_tc](../../rtl/openbpu4/openbpu4_tc.sv), [openbpu4_panel_copy](../../rtl/openbpu4/openbpu4_panel_copy.sv), [openbpu4_phases](../../rtl/openbpu4/openbpu4_phases.sv), and [openbpu3.patch](openbpu3.patch). The enabled configuration admits one CTA with up to four full 32-lane warps, owning a private 64 KiB operand scratchpad (`512 × 128 B` lines) and a 512-column TMEM partition (`32 × 64` FP32 output tiles).

When `OpenBPU4=true` is enabled (the sole `integrated` target of [build.sh](build.sh); the `baseline` build target has been removed), [openbpu3.patch](openbpu3.patch) removes OpenBPU3's `MAT4X4` instruction (`opcode 0x2b`, `InstrT`): `Decode.scala` switches `RVTInstr.table` to `RVTInstr.openBpu4Table`, `FInstructions.FExtraDecodeTable` omits `RVTInstr.TExtraTable`, `IDU.scala` excludes `InstrT` from `src3fromhead`, and `SIMD_EXU.scala` omits `tensorTop(256)` (`TensorCore`). The elaborated `NutCore.v` contains zero `tensorTop`/`TensorCore` instances, and executing `MAT4X4` raises an illegal-instruction trap (`mcause = 2`).

## Warp instructions

Custom-2 (`opcode 0x5b`) R-type instructions decode as `InstrR` across all 32 lanes, consuming the low 32 bits of each RV64 integer register (or `f0..f15` directly for x16 TMEM windows) and zero-extending each 32-bit integer result into `rd`. Operations with `funct7 = 0` and `funct7 = 1` route to [openbpu4_tc](../../rtl/openbpu4/openbpu4_tc.sv) (`req_op = {instr[25], funct3}`), require all 32 lanes active (`&req_mask`) and uniform control operands, and return `0xffffffff` in every active lane on rejection. Operations with `funct7 = 2` execute in one cycle inside `ALU_SIMT`. [C inline assembly wrappers](include/openbpu4.h)

### `funct7 = 0`: Scratchpad, MMA, 1D DXA, and direct `f0..f15` TMEM windows

| funct3 | Operation | rs1 | rs2 | rd in each lane |
| --- | --- | --- | --- | --- |
| 0 | `OP_STORE` — Store scratchpad line | Uniform 128-byte-aligned byte address `0..65408` | Lane's 32-bit word | Status (`0` or `0xffffffff`) |
| 1 | `OP_MMA` — Launch tensor MMA | Packed A / D descriptor | Packed B / mode descriptor | Admission status |
| 2 | `OP_WAIT` — Wait for MMA completion | `x0` | `x0` | Status |
| 3 | `OP_READ` — Read scalar TMEM column | Uniform written column `0..511` | `x0` | FP32 bits for this lane's row |
| 4 | `OP_DXA_DESC` — Program 1D DXA slot | Uniform 64-byte-aligned `global_base` | Packed `{total_bursts, tile_lines, elem_log2, slot}` | Status |
| 5 | `OP_DXA_ISSUE_1D` — Launch 1D DXA transfer | Packed `{has_bar, bar_slot, desc_slot, scratch_offset}` | Uniform 1D element coordinate `elem_coord` | Status |
| 6 | `OP_LD16` — Load x16 TMEM window into `f0..f15` | Uniform first column `0..496` | `x0` | Status (also writes `f0..f15`) |
| 7 | `OP_ST16` — Store `f0..f15` into x16 TMEM window | Uniform first column `0..496` | `x0` | Status after bank ACKs |

### `funct7 = 1`: Legacy panel copy and CTA transaction phases

| funct3 | Operation | rs1 | rs2 | rd in each lane |
| --- | --- | --- | --- | --- |
| 0 | `OP_COPY` — Copy fixed 3,072-byte panel | Uniform 64B-aligned global address (`<= 0xffff_f400`) | Uniform 128B-aligned scratch offset (`<= 0x0000_f400`) | Status |
| 1 | `OP_WAIT_COPY` — Wait for active copy/DXA | `x0` | `x0` | Status |
| 2 | `OP_EXPECT` — Register phase event count | Uniform phase slot `0..7` | Uniform transaction count (`pending + count <= 32`) | Status |
| 3 | `OP_ARRIVE` — Warp barrier arrival | Uniform phase slot `0..7` | Uniform participant count `1..4` | Pre-arrival phase bit (`0`/`1`) |
| 4 | `OP_BIND` — Bind next launch to phase slot | Uniform phase slot `0..7` | `x0` (ignored) | Status |
| 5 | `OP_TEST` — Poll phase change | Uniform phase slot `0..7` | Uniform expected old phase (`0`/`1`) | `1` if flipped, `0` otherwise |
| 6 | `OP_PHASE_WAIT` — Park warp until phase flip | Uniform phase slot `0..7` | Uniform expected old phase (`0`/`1`) | `1` on acceptance, even when parked (`0xffffffff` if illegal) |

(`funct7 = 1, funct3 = 7` is unmapped in `RVTInstr.openBpu4Table`.)

### `funct7 = 2`: One-cycle `ALU_SIMT` warp shuffle

| funct3 | Operation | rs1 | rs2 (per-lane control) | rd in each lane |
| --- | --- | --- | --- | --- |
| 0 | `SHFL.UP` | Lane 32-bit value | `{mask[16:12], cval[10:6], bval[4:0]}` | Selected lane's low 32 bits (zero-extended) |
| 1 | `SHFL.DOWN` | Lane 32-bit value | `{mask[16:12], cval[10:6], bval[4:0]}` | Selected lane's low 32 bits (zero-extended) |
| 2 | `SHFL.BFLY` | Lane 32-bit value | `{mask[16:12], cval[10:6], bval[4:0]}` | Selected lane's low 32 bits (zero-extended) |
| 3 | `SHFL.IDX` | Lane 32-bit value | `{mask[16:12], cval[10:6], bval[4:0]}` | Selected lane's low 32 bits (zero-extended) |

In `ALU_SIMT` (`ALU.scala`), each lane `i` (`0..31`) computes `minLane = i & mask` and `maxLane = minLane | (cval & ~mask)`. Target lane selection is: `i - bval` when `>= minLane` (`SHFL.UP`), `i + bval` when `<= maxLane` (`SHFL.DOWN`), `i ^ bval` when `<= maxLane` (`SHFL.BFLY`), and `minLane | (bval & ~mask)` when `<= maxLane` (`SHFL.IDX`), falling back to `i` when out of bounds. The instruction obeys `SIMTMASK` CSR (`0x00a`, with `simt_mask == 0` treated as all-ones `simt_mask_real`): if `simt_mask_real(shflLane)` is clear, lane `i` keeps its own `src1(i)(31, 0)`, and WBU writes only active lanes. C wrappers `ob4_shfl_ctrl`, `ob4_shfl_up`, `ob4_shfl_down`, `ob4_shfl_bfly`, and `ob4_shfl_idx` pack `bval`, `cval`, and `mask` at bit offsets `0`, `6`, and `12`.

## MMA descriptors, SMEM/TMEM A, and completion queue

`OP_STORE` writes lane `i` at `address + 4*i`. In scratchpad memory, BF16 A occupies 1,024 bytes (`A[row,k]` at `a + 32*row + 2*k`) and B occupies 2,048 bytes (`B[k,col]` at `b + 32*col + 2*k`), both 128-byte aligned inside the 64 KiB scratchpad. For `OP_MMA`:

- `rs1[24:16]` selects the 4-column-aligned D base column (`0..448`), writing 64 columns `[d, d+64)`.
- `rs2[31]` selects accumulation (`D = A × B + old D` in FP32); all 64 columns `[d, d+64)` must have prior writers in the active CTA.
- `rs2[30]` selects block-scaled MXFP4 `M32N64K64` (`1`) instead of BF16 `M32N64K16` (`0`).
- `rs2[29]` (`OB4_MMA_A_TMEM`, wired to `cmd_flags[4]`) selects TMEM as the A operand source (`1`) instead of scratchpad A (`0`) for both BF16 (`ob4_mma_bf16_tmem_a_at`, `ob4_mma_bf16_accum_tmem_a_at`) and MXFP4 (`ob4_issue_mxfp4_tmem_a`, `ob4_mma_mxfp4_tmem_a_at`, `ob4_mma_accum_mxfp4_tmem_a_at`). When `rs2[29] == 1`, `rs1[15:0]` specifies a 4-column-aligned TMEM base column `0..504` (`a + 8 <= 512`) whose eight columns `[a, a+8)` must already be written and disjoint from `[d, d+64)`. When `rs2[29] == 0`, `rs1[15:0]` is a 128-byte-aligned scratchpad A byte offset.
- In BF16 mode (`rs2[30] == 0`), `rs1[31:25]` and `rs2[28:16]` must be zero; in MXFP4 mode (`rs2[30] == 1`), `scale_a_column = {rs2[26:25], rs1[31:25]}` (`0..511`) and `scale_b_column = rs2[24:16]` (`0..510`) must be written in TMEM outside `[d, d+64)`, and `rs2[28:27]` must be zero.

The backend holds two MMA records in acceptance order. A younger old-C or TMEM A read waits for the overlapping slice's write acknowledgements. Overlapping MXFP4 scales wait for all older write acknowledgements. A full queue can accept the next MMA on the cycle after the oldest completion transfers. A legal MMA or a malformed MMA with a valid binding can queue behind the first command. An unbound malformed MMA waits for backend drain. Descriptor programming, phase operations and a legal `OP_WAIT_COPY` can proceed during an MMA. Scratchpad stores, new copies, `OP_WAIT`, `OP_READ` and x16 windows wait for `backend_busy` to clear.

The scheduler counts warp completions against the accepted START count. An intermediate `END` can retire while a peer is parked. The final `END` waits for `tensorBusy` (`backend_busy || copy_busy || state != IDLE || |warp_waiting`) to clear. CTA release (`cta_clear`) invalidates `written_columns_q`, phase slots and DXA descriptors.

### Block-scaled MXFP4

With `rs2[30] = 1`, pack eight E2M1 nibbles per 32-bit word with increasing K from the least significant nibble (32 consecutive bytes per A row and per B column, in either scratchpad A or TMEM A `[a, a+8)`). Load E8M0 scale words into TMEM via `OP_ST16`: A row `r` reads `scale_a_column` at row `r`, and B column `c` reads `scale_b_column + c/32` at row `c % 32`, with bits `7:0` scaling K = `0..31` and bits `15:8` scaling K = `32..63`.

## Direct FP register-file (`f0..f15`) TMEM x16 windows

The earlier `slots[64]` staging buffer and `SET`/`GET` opcodes have been removed. `OP_LD16` and `OP_ST16` transfer 16 consecutive TMEM columns `[base, base+16)` (`base <= 496`, unaligned bases legal) directly with the issuing warp's FP register file (`f0..f15`, `row = lane`) through dedicated ports on `FRegFile_WARP_latency` (`RF.scala` and `SIMD_WBU.scala`):

- **Window load (`OP_LD16`)**: `SIMD_WBU.scala` writes `f0..f15` directly (`rf_float_warps.write(0, wid, freg_wr_mask, {0, beat}, {~0[31:0], word})`), NaN-boxing each 32-bit word and setting `csr.io.fpu.dirty_fs` on legal retirement. Unwritten TMEM columns (`!written_columns_q[base + beat]`) are masked to `0xffffffff` in `freg_wr_data`. On an illegal `OP_LD16`, `openbpu4_tc` enters `REJECT_LOAD_WINDOW` and drives `freg_wr_mask = err_mask_q = req_mask` for 16 beats so `0xffffffff` overwrites `f0..f15` only on active lanes while inactive lanes preserve their prior register contents.
- **Window store (`OP_ST16`)**: `openbpu4_tc` steps through `STORE_PREP -> STORE_WINDOW -> STORE_ACK -> RESPONSE`. `STORE_PREP` initiates a 1-cycle synchronous read of `f0` via `rf_float_warps.windowRead` on `rf_banks_2(1)` (`RF.scala`), `STORE_WINDOW` streams `f0..f15` across `store_beat_ready`, and `STORE_ACK` waits for all 16-bank write ACKs (`win_st_done_valid`) before marking `written_columns_q[base +: 16]` and returning status `0`.
- **Serialization & C wrappers**: `Frontend_SIMD` and `SIMD_ISU` serialize `isTmemWindow` (`isSerialCustom`) instructions so no other FP commit on that warp collides with `freg_wr_valid`. In [openbpu4.h](include/openbpu4.h), `ob4_tmem_ld` and `ob4_tmem_st` move `ob4_window_t`, while `ob4_tmem_ld_word` executes `OP_LD16` and folds out a dynamic index (`index & 15`) across `f0..f15` using only 3 GPRs to avoid spilling all 16 window words under `-O2` (alongside branchless `ob4_window_lane_word` / `ob4_select_word`).

## Programmable 1D DXA and scratchpad overlap

For [copy and compute overlap](../../doc/openbpu4/proposal.md#copy-and-compute-overlap), issue the copy first. A new copy waits for `backend_busy` to clear even when the destination is disjoint. A subsequent legal MMA can run during that copy if its scratchpad operands are disjoint from the destination.

[openbpu4_panel_copy](../../rtl/openbpu4/openbpu4_panel_copy.sv) copies `1..512` 128-byte lines (`2 * tile_lines` sequential 64-byte `SimpleBusCmd.readBurst` transactions, `size = 3`) from physical global memory (arbitrated onto `io.dmem.mem` with `L1D_Cache_simplebus` in `NutCore.scala`) into the private scratchpad:

- `OP_DXA_DESC` programs slot `rs2[2:0]` (`0..7`) with 64-byte-aligned `global_base` (`rs1`), `elem_log2 = rs2[4:3]` (`0..3` for 1/2/4/8B elements), `tile_lines = rs2[14:5]` (`1..512`), and `total_bursts = rs2[31:15]` (`>= 2 * tile_lines`, `global_base + total_bursts * 64 <= 2^32`).
- `OP_DXA_ISSUE_1D` reads descriptor slot `rs1[18:16]`, computes the 35-bit byte offset `elem_coord << elem_log2` (requiring 64-byte alignment and `(byte_off >> 6) + 2 * tile_lines <= total_bursts`), targets 128-byte-aligned `scratch_offset = rs1[15:0]` (`scratch_offset + tile_lines * 128 <= 65536`), and supports inline barrier binding when `rs1[22] == 1` (`bar_slot = rs1[21:19]`, requiring no active explicit `OP_BIND` on that warp and `unbound_q[bar_slot] != 0`). If rejected while bound, it settles its event without touching DMA or corrupting `unbound_q` or existing explicit bindings.
- Legacy `OP_COPY` (`funct7 = 1, funct3 = 0`) issues a fixed 24-line (3,072-byte) transfer on the same copy engine.
- While a copy is active, the next copy and conflicting legal MMAs wait through `copy_done`. For `A_TMEM` only the B panel can conflict. With the backend idle, `OP_STORE` may write a line outside `[copy_begin, copy_end)` on any edge when `copy_write` leaves the scratchpad write port free.

## Multi-warp CTA phases and hardware `OP_PHASE_WAIT`

`START` (`Priviledged.START_WARP`) accepts a uniform warp count `1..4` in `rs1` (`x0` retains 1 warp; `> 4` advances without CTA allocation), assigning CTA thread IDs `0 .. 32 * warp_count - 1` via `THREAD_BASEID` CSR (`0x00e` returning `0, 32, 64, 96`). The CTA shares TMEM, the 64 KiB scratchpad, 8 DXA descriptor slots, and 8 phase slots while each warp owns its own `f0..f15` registers.

[openbpu4_phases](../../rtl/openbpu4/openbpu4_phases.sv) tracks `EXPECT` (up to 32 outstanding events per slot), `ARRIVE` (`1..4` participants, once per warp per phase, returning the pre-arrival phase bit), explicit `BIND` (or inline DXA binding), `TEST`, and hardware `OP_PHASE_WAIT`:

- `OP_PHASE_WAIT` checks `phase_d[slot] == old_phase` (incorporating same-edge `mma_credit` and `copy_credit`). If the phase has not flipped, `openbpu4_phases` sets `wait_pending_q[wid]`, drives `warp_waiting[wid]` (`OpenBPU4WarpWaiting`), and retires status `1` while parking that warp across `Frontend_SIMD` (`Frontend.scala`), `SIMD_ISU` (`SIMD_ISU.scala`), and `WarpScheduler.scala` (`warp_canbe_fetch`). Unparked warps in the CTA continue normally.
- Once the configured participants have arrived, a further arrival returns `0xffffffff` even if DMA or MMA credits are still outstanding. The rejected arrival leaves both the participant count and the registered event intact.
- On the rising edge where `ARRIVE`, `mma_credit`, or `copy_credit` flips `phase_d[wait_slot_q[w]]`, `openbpu4_phases` clears `wait_pending_d[w]` and pulses `warp_woke[w]`, waking the parked warp without `OP_TEST` polling. If the phase has already flipped on `OP_PHASE_WAIT` issue, it returns `1` immediately without parking.

## Intra-warp 64-bit `SimpleBus` LSU coalescing

In `SIMD_EXU.scala` (when `OpenBPU4=true`), `new_SIMD_EXU` coalesces naturally aligned, non-atomic lane accesses when data address translation is disabled and every pending active lane names aligned ordinary memory after bare physical address truncation. Translated accesses retain their original lane address and width. A pending device or misaligned lane also preserves lane order, so a later store cannot pass a lane that ends the instruction. Eligible lanes must target the same 8-byte doubleword (`laneAddr(l)(VAddrBits-1, 3) == headAddr(VAddrBits-1, 3)`):

- **Stores (`isStore`)**: merges non-overlapping lane byte masks (`accMask`) and shifted payloads (`accData`) across active coalesced lanes and emits one 64-bit `SimpleBus` write (`size = 3`, `addr = baseDwordAddr`, `wmask = accMask`, `wdata = accData`) whenever multiple lanes coalesce.
- **Loads (`!isStore`)**: issues one 64-bit `ld` (`LSUOpType.ld`) at `baseDwordAddr` and extracts/sign-or-zero-extends each coalesced lane's subword or word (`lb`/`lh`/`lw`/`ld`/`lbu`/`lhu`/`lwu`) in parallel.

## Run on the RTX 5080

Use a case-sensitive Linux filesystem, Git, JDK 17, Mill 0.9.3, Verilator 5, Icarus Verilog (`iverilog`/`vvp`), Python 3, and a C++ / bare-metal RV64 toolchain. The build pins [OpenBPU3-SM](https://gitee.com/OpenBPU/OpenBPU3-SM/tree/ac278aba83030a5e9eae072d4fb351a00e04ce37) and its difftest submodule under `build/openbpu4/integrated/`. Set `OPENBPU3_URL` to use a local Git mirror or `MILL` for a specific Mill executable. Use a fresh `OPENBPU4_BUILD` directory when changing the host patch revision. From the repository root, run:

```bash
integration/openbpu4/build.sh integrated
test/openbpu4/run.sh integrated build/openbpu4/integrated/generated/NutCore.v build/openbpu4/integrated/kernel
iverilog -g2012 -s tb_close_path_stall -o /tmp/ob4-close.vvp \
  test/openbpu4/tb_close_path_stall.sv build/openbpu4/integrated/generated/NutCore.v
vvp /tmp/ob4-close.vvp
test/openbpu4_adapter/run.sh
```

The full-core regression runs 13 assembly scenarios (`integrated`, `attention-arithmetic`, `fma-zero`, `cross-k`, `queue`, `d-base`, `window`, `mx`, `dma`, `dxa`, `tmem-a`, `shuffle`, and `barrier`), including `MAT4X4` illegal-instruction trap verification and 64-bit LSU coalescing. Additional full-core programs exercise independent warp exit during a phase wait, final CTA drain, translated memory, mixed RAM/device lanes, scalar infinity signs, and invalid arguments to the public DXA, BF16 and MXFP4 wrappers. The standalone adapter suite (`test/openbpu4_adapter/run.sh`) runs `--lint-only --assert -Wall` and `tb_openbpu4_tc` under `-DOPENBPU4_TC_TEST_STALLS`. All reported checks are RTX 5080 RTL simulation and lint checks; ASIC synthesis, frequency, and area have not been measured.

See the [execution coverage table](parity.md) for the Vortex Blackwell parity summary, the [full-core regression guide](../../test/openbpu4/README.md) for scenario details, and the [two-case sparse-attention replay](msa/README.md) for end-to-end M3 verification against Vortex.

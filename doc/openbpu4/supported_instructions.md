# OpenBPU4 Blackwell-style instruction support

## 1. Warp interface

Each core in the proposed [OpenBPU4 cluster](proposal.md) uses the current single-core instruction interface. Warp IDs, phases, copy descriptors, scratchpad offsets and TMEM columns are core-local. A wait observes only the issuing core’s work. Each core accepts a single CTA of one to four warps of 32 logical threads. Lane indices below always span 0–31. Both proposed profiles execute a warp in [four groups of eight](proposal.md#eight-physical-lanes-per-core). Use the [C wrappers](../../integration/openbpu4/include/openbpu4.h) with the RV64IMAFD_Zicsr, LP64D kernel build. All warps in the CTA address the same scratchpad and TMEM. Each warp has its own registers and may bind one future launch to a phase.

The [patched decoder](../../integration/openbpu4/openbpu3.patch) uses CUSTOM-2 R-type instructions (`opcode = 0x5b`). Supply the low 32 bits of integer `rs1` and `rs2` in each lane. Integer results are zero-extended into RV64 `rd`. For `funct7` 0 and 1, execute with **all 32 lanes active** and uniform control arguments. Each lane supplies its own store data. Status-only operations return zero on success. The adapter returns `UINT32_MAX` to each active lane on rejection, including rejected phase operations. A launch status covers admission only. The old `MAT4X4` encoding traps as an illegal instruction.

| funct7 | funct3 | Operation | rs1 | rs2 | Result per active lane |
| ---: | ---: | --- | --- | --- | --- |
| 0 | 0 | `STORE` | Scratchpad byte offset | Lane word | Status |
| 0 | 1 | `MMA` | A and D descriptor | B and mode descriptor | Launch status |
| 0 | 2 | `WAIT` | x0 | x0 | Status after tensor backend drain |
| 0 | 3 | `READ` | TMEM column | x0 | Raw cell bits or `UINT32_MAX` |
| 0 | 4 | `DXA_DESC` | Physical byte address | Copy geometry and slot | Status |
| 0 | 5 | `DXA_ISSUE_1D` | Destination, descriptor and optional phase | Element coordinate | Launch status |
| 0 | 6 | `LD16` | TMEM base column | x0 | Status and 16 words in f0–f15 |
| 0 | 7 | `ST16` | TMEM base column | x0 | Status after all writes from f0–f15 are acknowledged |
| 1 | 0 | `COPY` | Physical byte address | Scratchpad byte offset | Fixed-panel launch status |
| 1 | 1 | `WAIT_COPY` | x0 | x0 | Status after copy engine drain |
| 1 | 2 | `EXPECT` | Phase slot | Event count | Status |
| 1 | 3 | `ARRIVE` | Phase slot | Participating warps | Phase bit before arrival |
| 1 | 4 | `BIND` | Phase slot | x0 | Status |
| 1 | 5 | `TEST` | Phase slot | Old phase bit | 1 if already changed, otherwise 0 |
| 1 | 6 | `PHASE_WAIT` | Phase slot | Old phase bit | 1 on acceptance, with hardware parking if needed |
| 2 | 0 | `SHFL.UP` | Lane word | Lane control | Source at `i - b` if at least `lo` |
| 2 | 1 | `SHFL.DOWN` | Lane word | Lane control | Source at `i + b` if at most `hi` |
| 2 | 2 | `SHFL.BFLY` | Lane word | Lane control | Source at `i XOR b` if at most `hi` |
| 2 | 3 | `SHFL.IDX` | Lane word | Lane control | Source at `lo OR (b AND ~mask)` if at most `hi` |

The decoder leaves `funct7 = 1, funct3 = 7` unmapped. This interface covers contiguous 1D copies and x16 windows. It excludes multidimensional TMA, explicit TMEM allocation, x32 windows and a separate MMA commit instruction.

The current full-width SIMT ALU executes a shuffle in one cycle. The proposed eight-lane path reads the original values across all four groups before distributing results. For lane `i`, use `b = rs2[4:0]`, `c = rs2[10:6]`, `mask = rs2[16:12]`, `lo = i & mask` and `hi = lo | (c & ~mask)` with five-bit fields. An out-of-range or inactive source selects the issuing lane's own word. CSR `SIMTMASK` (`0x00a`) selects participating lanes, with zero treated as all active for shuffle. Inactive destinations retain their values.

CTA control uses opcode `0x7b`, funct3 0. `START_WARP` has bits 31–20 equal to `0x00c`. A uniform `rs1` value of 0 or 1 starts one warp, and 2–4 start that many. Larger counts and nested starts advance without allocating another CTA. CSR `THREAD_BASEID` (`0x00e`) gives 0, 32, 64 or 96. Add the lane index to get the CTA thread ID. Each warp executes `END_WARP` (bits 31–20 equal to `0x00e`, `rs1 = x0`). The last warp waits for [CTA drain](proposal.md#2-data-flow-and-ownership).

## 2. MMA descriptors and operand layout

One `MMA` produces a 32 × 64 FP32 tile. The [physical arrays](proposal.md#square-tensor-core-arrays) cover it with eight 16 × 16 tiles in simulation or thirty-two 8 × 8 tiles on U250. Software submits one command in either case. All lanes present the same two packed words. Vortex's lane-0 issue sequence, WGATHER and capacity CSR are specific to the [Vortex interface](../vortex_blackwell/supported_instructions.md). OpenBPU4 uses a fixed 512-column partition and obtains an optional completion tag from `BIND`.

| Field | Meaning |
| --- | --- |
| `rs1[15:0]` | A byte offset in scratchpad or A base column in TMEM |
| `rs1[24:16]` | D base column `d` in TMEM |
| `rs2[15:0]` | B byte offset in scratchpad |
| `rs2[29]` | 0 selects scratchpad A, 1 selects TMEM A (`OB4_MMA_A_TMEM`) |
| `rs2[30]` | 0 selects BF16 K16, 1 selects block-scaled MXFP4 K64 |
| `rs2[31]` | 0 overwrites with FP32 +0 as C, 1 accumulates with the old D cells as C |
| `{rs2[26:25], rs1[31:25]}` and `rs2[24:16]` | MXFP4 A and B scale base columns, respectively. Both fields must be zero for BF16. |
| `rs2[28:27]` | Reserved, set to zero |

Check argument widths before packing. For example, encoding a B byte offset of 65,536 directly would set bit 16 in a different field. The [adapter](../../rtl/openbpu4/openbpu4_tc.sv) checks prior writers and the [backend](../../rtl/vortex_blackwell/vbw_pkg.sv) checks the full decoded extents.

| Operand | Address and layout |
| --- | --- |
| Scratchpad A | 128-byte-aligned `a` from 0 through 64,512. Row `r` starts at `a + 32*r`. The 32 rows occupy 1,024 bytes. |
| Scratchpad B | 128-byte-aligned `b` from 0 through 63,488. Column `c` starts at `b + 32*c`. The 64 columns occupy 2,048 bytes. |
| TMEM A | Four-column-aligned `a` from 0 through 504. Row `r` uses eight packed words in `[a,a+8)`. |
| D and old C | Four-column-aligned `d` from 0 through 448. Output `(r,c)` occupies TMEM row `r`, column `d+c`. |
| MXFP4 A scales | Any column `sa` from 0 through 511. Row `r` reads cell `(r,sa)`. |
| MXFP4 B scales | Any base `sb` from 0 through 510. Column `c` reads cell `(c mod 32, sb + floor(c/32))`. |

Pack increasing K from the low bits of each 32-bit word, two BF16 values or eight E2M1 nibbles per word. Each MXFP4 scale cell holds E8M0 bytes for K 0–31 in bits 7–0 and K 32–63 in bits 15–8. A typical score tile at `d=0` uses `ST16(496)` to publish A scales at 496 and B scales at 497 and 498.

Within a command, D must be disjoint from TMEM A and both scale ranges. Every column used as TMEM A, scales or old C must have a prior writer in this CTA. A legal MMA marks all 64 D columns at admission, so a second MMA can accumulate into exactly that destination without an intervening wait. An acknowledged `ST16` marks its sixteen columns. The [dependency tracker](proposal.md#from-the-last-issue-to-reuse) still delays actual reads until the relevant older writes are acknowledged. Scratchpad initialization is the kernel's responsibility.

Two records can be live. Once full, the queue first accepts another command on the edge after the oldest completion transfers. A malformed MMA with an explicit binding takes a record, accesses no operands and delivers its credit in order. An unbound malformed MMA waits for backend drain and returns an error without allocating a record. Neither marks D.

## 3. Scratchpad and panel copies

`STORE` writes one 128-byte line at an aligned offset from 0 through 65,408. Lane `i` writes its word at `offset + 4*i`. A regular LSU store writes through the data cache. Use `STORE` to stage a warp's computed weights for a subsequent MMA.

`COPY` transfers 3,072 bytes. Its global base must be 64-byte aligned and at most `0xfffff400`. Its destination must be 128-byte aligned and at most `0xf400`. Programmable DXA uses the same single [copy engine](../../rtl/openbpu4/openbpu4_panel_copy.sv).

| Instruction | Packed fields | Valid transfer |
| --- | --- | --- |
| `DXA_DESC` | `rs1` is the 64-byte-aligned global base. In `rs2`, bits 2–0 select slot 0–7, 4–3 encode log2 of the element size in bytes, 14–5 give the number of 128-byte lines `L`, and 31–15 give the total number of 64-byte bursts `T`. | Use 1, 2, 4 or 8 bytes per element, `1 <= L <= 512`, `2*L <= T <= 131071` and `base + 64*T <= 2^32`. Rejection leaves the old descriptor intact. |
| `DXA_ISSUE_1D` | In `rs1`, bits 15–0 give the destination byte offset, 18–16 the descriptor slot, 21–19 the phase slot and 22 the inline bind enable. Bits 31–23 must be zero. `rs2` is an unsigned element coordinate. | Use a programmed slot. Compute `off = coordinate << elem_log2` in 35 bits. Require `off mod 64 = 0`, `off/64 + 2*L <= T`, `dst mod 128 = 0` and `dst + 128*L <= 65536`. Copy from `base + off`. |

The proposed board wrapper must also check the [mapped addresses](../../experiments/level3-rtl/e14-fpga/README.md#kernel-wrapper-and-memory). For a 3,072-byte panel of four-byte elements, program 768 elements per tile, then issue panel `p` at coordinate `768*p`. The coordinate counts elements even though the scratchpad destination counts bytes.

Use `WAIT_COPY` for a copy and `WAIT` for tensor backend drain. Neither waits for the other engine. To overlap a transfer with compute, [start the disjoint copy first](proposal.md#copy-and-compute-overlap). A new copy waits for any live MMA, even when its destination is disjoint. An active copy delays a legal MMA only when their scratchpad ranges overlap. TMEM A removes the scratchpad A range from this check.

## 4. CTA phases

The [phase unit](../../rtl/openbpu4/openbpu4_phases.sv) maintains eight independent slots numbered 0–7. They begin at phase 0. Choose an unused slot or wait until every peer has left its previous phase. A single bit cannot distinguish two intervening flips.

1. Register one event for each asynchronous launch to be tracked. `EXPECT` adds to the pending and unbound counts. Zero is legal. The sum of existing pending events and the new count must be at most 32, using the count before any same-edge completions.
2. Each participating warp calls `ARRIVE` once with the same participant count from 1 through 4 and saves the returned bit. Register all required events before the last arrival can close the phase. Duplicate, inconsistent and excess arrivals return `UINT32_MAX` and leave arrival state intact.
3. `BIND` reserves one unbound event for this warp's next MMA, fixed copy or DXA launch without inline binding. Only one reservation may be held per warp. DXA can instead take an unbound event directly at issue when bit 22 is set and the warp has no explicit reservation.
4. A phase flips after all participants have arrived and the pending count reaches zero. `PHASE_WAIT` accepts the saved bit and returns 1. If the phase is unchanged after same-edge credits, hardware parks the warp until the flip. A warp arriving at the wait after the flip proceeds immediately. `TEST` polls the pre-edge bit without parking. Both require an old bit of 0 or 1.

A rejected copy with a valid binding consumes and settles that event on the request edge without starting DMA. An illegal inline binding consumes no event and preserves any explicit reservation. The C helper `ob4_dxa_issue_1d` returns `UINT32_MAX` locally for a phase slot above 7, so no credit is generated. Check errors before waiting on an event that might still need a launch. Unbound work needs no phase registration.

## 5. TMEM register windows

For any base 0–496, word `j` of lane `i` maps to TMEM row `i`, column `base+j`, and the issuing warp's register `f[j]` for `j = 0..15`. There is no base alignment requirement. The [window engine](../../rtl/vortex_blackwell/vbw_tmem_window.sv) preserves the 32 payload bits. The SM's `SIMD_WBU` NaN-boxes each word on writeback to the FP register file. Window operations serialize within the warp and wait for backend drain.

- `LD16` returns status zero on a valid window and substitutes `0xffffffff` for each unwritten column. A rejected load returns `UINT32_MAX` and fills f0–f15 with all-one words only in active lanes.
- `ST16` reads f0–f15 through the synchronous register-file port. It returns success after the final bank acknowledgement. A rejected store changes no cells.
- `READ` fetches the aligned 16-column window containing a single written column 0–511, selects the addressed beat and drains the entire window. An unwritten or illegal column returns `UINT32_MAX`. That pattern can also be valid data.

## 6. BF16 tile example

Start with a fresh one-warp CTA. The input panel contains 1,024 bytes of A followed by 2,048 bytes of B at a uniform, 64-byte-aligned physical address. Every lane executes the same control flow and passes a private 64-word destination row. The copy uses an unbound wait. Phase 2 tracks the MMA. A caller must stop the example on any error.

```c
#include "openbpu4.h"

uint32_t compute_tile(uint32_t panel, uint32_t row[64]) {
    if (ob4_dxa_program_1d(0, panel, 768, 768, 4) != 0)
        return UINT32_MAX;
    if (ob4_dxa_issue_1d_unbound(0, 0, 0) != 0 || ob4_wait_copy() != 0)
        return UINT32_MAX;

    if (ob4_phase_expect(2, 1) != 0)
        return UINT32_MAX;
    const uint32_t old = ob4_phase_arrive(2, 1);
    if (old > 1 || ob4_phase_bind(2) != 0)
        return UINT32_MAX;
    if (ob4_mma_bf16(0, 1024) != 0 || ob4_phase_wait(2, old) != 1)
        return UINT32_MAX;

    for (uint32_t col = 0; col < 64; col += 16) {
        ob4_window_t window;
        if (ob4_tmem_ld(col, &window) != 0)
            return UINT32_MAX;
        for (uint32_t j = 0; j < 16; ++j)
            row[col + j] = window.words[j];
    }
    return 0;
}
```

The four loads cover columns 0–63 in every row. For an example with inline DXA binding, two K64 score panels and BF16 attention, see [the M3 kernel](../../integration/openbpu4/msa/kernel.cpp).

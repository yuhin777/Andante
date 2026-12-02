# Vortex Blackwell-style instruction support

## 1. Software interface

The [single-command architecture](proposal.md) uses the RV32F Vortex kernel ABI. Each core serves one active CTA with private tensor memory (TMEM) and accepts one asynchronous matrix multiply-accumulate (MMA) at a time. A kernel stages operands in Vortex local memory (SMEM), launches an MMA from lane 0, waits on a CTA transaction barrier, then reads FP32 results through a register window.

| Operation | Encoding or kernel interface | Supported behavior |
| --- | --- | --- |
| Dense MMA | CUSTOM-0 (`0x0b`), funct7 `0x35`, funct3 3, integer `rd, rs1, rs2` | BF16 K16 or block-scaled MXFP4 K64, M = 128, N = 64, 128 or 256. Returns zero at command acceptance. |
| TMEM window load | Same opcode and funct7, funct3 5, `x0, rs1, x0` | Load 16 consecutive 32-bit cells per lane into f0 through f15. |
| TMEM window store | Same opcode and funct7, funct3 6, `rd, rs1, x0` | Store f0 through f15 per lane. Return zero in integer `rd` after all writes are acknowledged. |
| Capacity query | CSR `0xCCF`, `vx_blackwell_columns()` | Read the configured column count. Each column contains 128 four-byte cells (512 bytes). The CTA acquires TMEM on first use and releases it after outstanding work drains at retirement. |
| Descriptor packing | Vortex WGATHER, R4 opcode `0x2b`, funct3 0, funct2 0 | Pack four words supplied by lane 0 across lanes 0 through 3 of one integer register. |
| Global-to-local panel copy | Vortex DXA, `vx_dxa_issue_1d_wg` | The issuer passes a programmed descriptor slot, CTA barrier ID, SMEM destination pointer and starting element coordinate. One completed copy settles one registered event. |
| Transaction synchronization | Vortex `barrier::expect_tx`, `arrive`, `wait` | Register events once per issuing warp. Each participating warp arrives once and waits on the phase returned by its own arrival. |

The Blackwell decoder selects only the three funct3 values above within CUSTOM-0/funct7 `0x35`. Upstream WMMA/WGMMA and their sparse forms are disabled in this configuration. PTX `tcgen05.*`, TMA and `mbarrier.*` instructions, explicit TMEM allocation, x32 windows and a separate MMA commit instruction are outside this ISA.

## 2. MMA descriptor and operand layout

`vx_blackwell_mma(a, b, d, flags, scale_a, scale_b, barrier_id)` issues two adjacent WGATHERs followed by the R-type MMA. Lane 0 must be active. Register `rs1` carries `(a, b, d, flags)` across lanes 0–3 and `rs2` carries `(scale_a, scale_b, barrier_id, 0)`. The intrinsic keeps both gathered registers intact through issue. The barrier argument is the packed CTA-local value returned by `barrier.id()`.

| Flag bits | Meaning |
| --- | --- |
| 0 | 0 selects BF16 × BF16 over K16. 1 selects E2M1 × E2M1 over K64 with two E8M0 scales per input row or column. Both produce FP32 D. |
| 1 | 0 supplies FP32 +0 as C. 1 reads each old D cell as C for accumulation. |
| 3:2 | 0, 1 and 2 select N = 64, 128 and 256 respectively. Code 3 is reserved. |
| 4 | 0 selects SMEM A. 1 selects TMEM A. B always comes from SMEM. |
| 31:5 | Reserved. Set to zero. |

| Operand | Units, layout and legal range |
| --- | --- |
| SMEM A or B | Unsigned byte offset from `VX_CSR_LOCAL_MEM_BASE`, aligned to 128 bytes for the native tile buffers. A row `r` begins at `a + 32*r`. B column `c` begins at `b + 32*c`. Each contains 32 packed bytes in increasing K order. The exclusive end, `a + 4096` or `b + 32*N`, must fit within both the configured local memory and the 65,536-byte descriptor range. |
| TMEM A | Unsigned base column `a`, with `a + 8 <= columns`. Each of the 128 rows holds eight consecutive 32-bit words. Pack increasing K from the low bits, two BF16 values or eight E2M1 nibbles per word. |
| D and old C | Unsigned base column `d`, with `d + N <= columns`. Output `(r,c)` occupies TMEM row `r`, column `d+c`. A legal D base can start at any column. |
| MXFP4 scales | Unsigned TMEM base columns with `scale_a + 4 <= columns` and `scale_b + N/32 <= columns`. For A row or B column `x`, read the cell at row `x % 32`, column `scale_base + x/32` (integer division). Bits 7:0 scale K = 0–31 and bits 15:8 scale K = 32–63. BF16 ignores both scale arguments. |

Evaluate all bounds before truncating addresses. For a legal in-place MMA, read each aliased A or scale value as it stood at command entry and use each old D cell for its own accumulation. Software must finish the producing DXA phase, or fence and synchronize LSU stores, before issue. Keep input panels and aliased TMEM stable until MMA completion.

## 3. Issue, rejection and result visibility

The issuing warp registers one event with `expect_tx(1)` and calls the nonblocking `arrive()` before lane 0 issues. Waiting for each warp's own arrival phase covers all required arrivals and registered events. Wait for participants to leave one phase before reusing its barrier slot.

A second MMA stalls while the slot is occupied. The engine delivers one completion event after the final dot results and all D write acknowledgements. It holds the event until the barrier accepts it. The next command may acquire the slot on the following rising edge. Other warps and independent DXA transfers may progress during execution. An MMA's returned status reports launch acceptance. Its barrier phase establishes when software can consume D or reuse its input storage.

With a valid registered CTA barrier, a malformed descriptor (reserved flag or tuple bits, illegal N, misaligned SMEM base or an out-of-bounds operand) returns `UINT32_MAX`, performs no operand access and settles its one registered event. Software must supply the correct barrier and event count for every launch.

## 4. TMEM register window

All 32 lanes must execute `vx_blackwell_tmem_ld(base, &window)` or `vx_blackwell_tmem_st(base, &window)` with the same unsigned base and `base + 16 <= columns`. For hardware warp ID `wid`, lane `i` and word `j = 0..15`, `window.words[j]` maps to row `32*(wid % 4) + i`, column `base + j`. The transfer preserves all 32 bits, including NaN encodings. Unaligned base columns are legal.

A rejected store returns `UINT32_MAX` and writes no cells. A rejected load writes `UINT32_MAX` to each destination word of the active lanes. That bit pattern is also a legal TMEM value. Stores complete after the last write acknowledgement. A CTA using several warps to fill a shared operand synchronizes the producers before MMA issue.

## 5. Kernel example

This BF16 overwrite computes a 128 × 64 tile. Four converged 32-lane warps call `compute_tile`. DXA descriptor slot 0 is preprogrammed for one 6,144-byte transfer at source element coordinate zero, with a 4,096-byte A panel immediately followed by a 2,048-byte B panel. The CTA reserves that much 128-byte-aligned local storage and has at least 64 TMEM columns. Each lane passes its own output window in `first16`. Lane 0 of warp 0 records the return value in `launch_status`.

```cpp
#include <vx_spawn2.h>
#include <vx_barrier.h>
#include <vx_dxa.h>
#include "vx_blackwell.h"

template <typename F>
__attribute__((noinline)) static void from_issuer(F issue) {
    if (get_sub_group_id() == 0 && vx_thread_id() == 0)
        issue();
}

void compute_tile(uint8_t* local, vx_blackwell_window_t* first16,
                  uint32_t* launch_status) {
    const uint32_t a = uintptr_t(local) - csr_read_nv(VX_CSR_LOCAL_MEM_BASE);
    const uint32_t b = a + 4096;
    const uint32_t warp = get_sub_group_id();
    vortex::barrier copy_done(1), mma_done(2);

    if (warp == 0) copy_done.expect_tx(1);
    const uint32_t copy_phase = copy_done.arrive();
    from_issuer([&] { vx_dxa_issue_1d_wg(0, copy_done.id(), local, 0); });
    copy_done.wait(copy_phase);

    if (warp == 0) mma_done.expect_tx(1);
    const uint32_t mma_phase = mma_done.arrive();
    from_issuer([&] {
        *launch_status = vx_blackwell_mma(a, b, 0, VX_BLACKWELL_BF16 |
            VX_BLACKWELL_N64, 0, 0, mma_done.id());
    });
    mma_done.wait(mma_phase);

    vx_blackwell_tmem_ld(0, first16);
}
```

The non-inlined helper reconverges the issuing warp before each wait. The final load reads columns 0–15 of every participating row. Loads at bases 16, 32 and 48 return the remaining columns.

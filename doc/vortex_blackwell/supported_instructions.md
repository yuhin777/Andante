# Vortex Blackwell-style instruction support

## 1. Software interface

The [single-command architecture](proposal.md) uses the RV32F Vortex kernel ABI. Each core has one Tensor Core with a single asynchronous matrix multiply-accumulate (MMA) command slot. Each core serves one active CTA, which owns the core’s tensor memory (TMEM). A kernel stages operands in Vortex local memory (SMEM), launches an MMA from lane 0, waits on a CTA transaction barrier, then reads FP32 results through a register window.

| Operation | Encoding or kernel interface | Supported behavior |
| --- | --- | --- |
| Dense MMA | CUSTOM-0 (`0x0b`), funct7 `0x35`, funct3 3, integer `rd, rs1, rs2` | BF16 M32N64K16 or block-scaled MXFP4 M32N64K64. Returns zero at command acceptance. |
| TMEM window load | Same opcode and funct7, funct3 5, `x0, rs1, x0` | Load 16 consecutive 32-bit cells per lane into f0 through f15. |
| TMEM window store | Same opcode and funct7, funct3 6, `rd, rs1, x0` | Store f0 through f15 per lane. Return zero in integer `rd` after all writes are acknowledged. |
| Capacity query | CSR `0xCCF`, `vx_blackwell_columns()` | Returns 512 columns. Each column holds 32 four-byte cells (128 bytes), for 64 KiB total. The CTA acquires TMEM on first use and releases it after outstanding work drains at retirement. |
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
| 3:2 | Use code 0 for N = 64. Codes 1, 2 and 3 are invalid and follow the descriptor rejection rules in section 3. |
| 4 | 0 selects SMEM A. 1 selects TMEM A. B always comes from SMEM. |
| 31:5 | Reserved. Set to zero. |

| Operand | Units, layout and legal range |
| --- | --- |
| SMEM A or B | Unsigned byte offset from `VX_CSR_LOCAL_MEM_BASE`, aligned to 128 bytes for the native tile buffers. A row `r` begins at `a + 32*r`. B column `c` begins at `b + 32*c`. Each contains 32 packed bytes in increasing K order. The 32-row A panel occupies 1,024 bytes and the 64-column B panel occupies 2,048 bytes. The exclusive end, `a + 1024` or `b + 2048`, must fit within both the configured local memory and the 65,536-byte descriptor range. |
| TMEM A | Unsigned base column `a`, with `a + 8 <= 512`. Each of the 32 rows holds eight consecutive 32-bit words. Pack increasing K from the low bits, two BF16 values or eight E2M1 nibbles per word. |
| D and old C | Unsigned base column `d`, with `d + 64 <= 512`. For `0 <= r < 32` and `0 <= c < 64`, output `(r,c)` occupies TMEM row `r`, column `d+c`. Every base from 0 through 448 is legal, including unaligned columns. |
| MXFP4 scales | Unsigned TMEM base columns with `scale_a + 1 <= 512` and `scale_b + 2 <= 512`. A row `r` uses the cell at row `r`, column `scale_a`. B column `c` uses row `c % 32`, column `scale_b + c/32` (integer division). Bits 7:0 scale K = 0–31 and bits 15:8 scale K = 32–63. BF16 ignores both scale arguments. |

Evaluate all bounds before truncating addresses. For a legal in-place MMA, read each aliased A or scale value as it stood at command entry and use each old D cell for its own accumulation. Software must finish the producing DXA phase, or fence and synchronize LSU stores, before issue. From issue through MMA completion, software must keep input panels stable and keep other writers, including TMEM window stores, out of the command’s input and D cells. The MMA itself may write D over its captured inputs.

## 3. Issue, rejection and result visibility

The issuing warp registers one event with `expect_tx(1)` and calls the nonblocking `arrive()` before lane 0 issues. Waiting for each warp's own arrival phase covers all required arrivals and registered events. Wait for participants to leave one phase before reusing its barrier slot.

A second MMA stalls while the slot is occupied. The engine delivers one completion event after the final dot results and all D write acknowledgements. It holds the event until the barrier accepts it. The next command may acquire the slot on the following rising edge. Other warps and independent DXA transfers may progress during execution. An MMA's returned status reports launch acceptance. Its barrier phase establishes when software can consume D or reuse its input storage.

With a valid registered CTA barrier, a malformed descriptor (reserved flag or tuple bits, illegal N, misaligned SMEM base or an out-of-bounds operand) returns `UINT32_MAX`, performs no operand access and settles its one registered event. Software must supply the correct barrier and event count for every launch.

## 4. TMEM register window

All 32 lanes must execute `vx_blackwell_tmem_ld(base, &window)` or `vx_blackwell_tmem_st(base, &window)` with the same unsigned base and `base + 16 <= 512`. For every hardware warp ID, lane `i` and word `j = 0..15`, `window.words[j]` maps to row `i`, column `base + j`. All warps in the CTA address the same 32 rows. The transfer preserves all 32 bits, including NaN encodings. Unaligned base columns are legal.

A rejected store returns `UINT32_MAX` and writes no cells. A rejected load writes `UINT32_MAX` to each destination word of the active lanes. That bit pattern is also a legal TMEM value. Stores complete after the last write acknowledgement. A CTA using several warps to fill a shared operand synchronizes the producers before MMA issue.

## 5. Kernel example

This BF16 overwrite computes a 32 × 64 tile. The CTA consists of one converged 32-lane warp. DXA descriptor slot 0 is preprogrammed for a 3,072-byte transfer at source element coordinate zero, with a 1,024-byte A panel immediately followed by a 2,048-byte B panel. The CTA reserves 3,072 bytes of 128-byte-aligned local storage. All lanes pass the same pointers. Lane 0 records launch acceptance in `launch_status`. Each lane copies one complete output row into the shared row-major buffer `result_bits`, which holds 2,048 FP32 bit patterns.

```cpp
#include <vx_spawn2.h>
#include <vx_barrier.h>
#include <vx_dxa.h>
#include "vx_blackwell.h"

template <typename F>
__attribute__((noinline)) static void from_issuer(F issue) {
    if (vx_thread_id() == 0)
        issue();
}

void compute_tile(uint8_t* local, uint32_t* result_bits,
                  uint32_t* launch_status) {
    const uint32_t a = uintptr_t(local) - csr_read_nv(VX_CSR_LOCAL_MEM_BASE);
    const uint32_t b = a + 1024;
    vortex::barrier copy_done(1), mma_done(2);

    copy_done.expect_tx(1);
    const uint32_t copy_phase = copy_done.arrive();
    from_issuer([&] { vx_dxa_issue_1d_wg(0, copy_done.id(), local, 0); });
    copy_done.wait(copy_phase);

    mma_done.expect_tx(1);
    const uint32_t mma_phase = mma_done.arrive();
    from_issuer([&] {
        *launch_status = vx_blackwell_mma(a, b, 0, VX_BLACKWELL_BF16 |
            VX_BLACKWELL_N64, 0, 0, mma_done.id());
    });
    mma_done.wait(mma_phase);

    const uint32_t row = vx_thread_id();
    for (uint32_t col = 0; col < 64; col += 16) {
        vx_blackwell_window_t window;
        vx_blackwell_tmem_ld(col, &window);
        for (uint32_t j = 0; j < 16; ++j)
            result_bits[64 * row + col + j] = window.words[j];
    }
}
```

The non-inlined helper reconverges the issuing warp before each wait. After the MMA wait, the warp loads columns 0–15, 16–31, 32–47 and 48–63 for all 32 rows.

# OpenBPU4 tensor path

The integration adds an asynchronous tensor unit to the 32-lane OpenBPU3-SM core. The original MAT4X4 instruction uses its existing execution path. The new instructions use integer registers and share Andante's BF16 and block-scaled MXFP4 dot array, TMEM and completion logic through [openbpu4_tc](../../rtl/openbpu4/openbpu4_tc.sv). The enabled configuration admits one CTA with up to four full warps. It owns a 64 KiB operand scratchpad and a 512-column TMEM partition for 32 × 64 FP32 output tiles.

## Warp instructions

The first eight instructions use the R-type custom-2 opcode `0x5b`, funct7 zero. Every active lane executes the same instruction with the full 32-lane mask. Scratchpad addresses, TMEM addresses and SET indices must agree across all lanes. Each GET index is lane-local. The adapter consumes the low 32 bits of each RV64 integer operand and zero-extends each 32-bit result into its destination register. [C inline assembly wrappers](include/openbpu4.h)

| funct3 | Operation | rs1 | rs2 | rd in each lane |
| --- | --- | --- | --- | --- |
| 0 | Store scratchpad line | 128-byte-aligned byte address | Lane's 32-bit word | Status |
| 1 | Launch a tensor MMA | Packed A descriptor | Packed B descriptor | Admission status |
| 2 | Wait for MMA completion | x0 | x0 | Status |
| 3 | Read TMEM column | Column 0–511 | x0 | FP32 bits for this lane's row |
| 4 | Set window word | Uniform index 0–15 | Raw lane value | Status |
| 5 | Get window word | Lane-local index 0–15 | x0 | Raw lane value |
| 6 | Load x16 window | First column 0–496 | x0 | Status |
| 7 | Store x16 window | First column 0–496 | x0 | Status |

A store writes lane `i` at `address + 4*i`. Pack consecutive BF16 elements into the low and high halves of each word. A occupies 1,024 bytes with element `A[row,k]` at `a + 32*row + 2*k`. B occupies 2,048 bytes with element `B[k,column]` at `b + 32*column + 2*k`. Both bases must be 128-byte aligned and each entire operand must fit in the scratchpad. Software initializes all input lines before launch. For MMA, bits 24:16 of rs1 specify the D base column, with zero retaining the original placement. A tile covers 64 columns from a four-column-aligned base in 0–448. For BF16, bits 31:25 are reserved, and the A scratchpad address occupies bits 15:0. Scalar READ uses an absolute TMEM column. The default MMA computes D = A × B. After earlier accepted writes by the current CTA cover all destination columns, setting bit 31 of the B operand computes D = A × B + old D in FP32. Use the accumulation wrapper for subsequent K panels. In BF16 mode, B bits 15:0 give the byte address and bits 30:16 are zero. Accumulating before initialization returns the invalid status.

A successful launch returns zero as soon as the descriptor has been accepted and its status can retire. Independent instructions can commit while the tensor unit is writing D. The backend holds two MMA records in acceptance order. A second legal MMA may enter while the first is running, including an accumulation on the same tile. The backend grants its old-D read after the older overlapping slice has received its write acknowledgements. When both records are occupied, the waiting third MMA can enter on the edge following the oldest completion transfer. Scratchpad stores, WAIT and TMEM reads wait for outstanding commands to drain. WAIT is valid on an idle unit. READ fetches a 16-column TMEM window and returns the selected column after draining all beats. An invalid operation returns `0xffffffff` in each responding lane. END waits for all accepted commands and responses to drain. CTA release then invalidates D. Scratchpad contents are unspecified on CTA entry.

The warp stages 16 raw words per lane. LD16 snapshots 16 consecutive columns, including unaligned bases, in a single backend request. Each beat transfers a column containing 32 lane words. An unwritten column yields all ones. ST16 requires a fully initialized window and returns after the backend acknowledges all writes. SET and GET can operate during a queued MMA. An invalid GET index or uninitialized slot yields all ones in that lane. An invalid load clears staging validity. END releases the staging registers and TMEM ownership for the next CTA.

### Block-scaled MXFP4

Bit 30 of the B descriptor selects M32N64K64. The low 16 bits of both descriptors are still scratchpad byte bases, and D and accumulation use the BF16 fields. For MXFP4, A bits 31:25 carry the low seven bits of the A scale column, B bits 26:25 carry its high two bits, and B bits 24:16 carry the B scale column. B bits 29:27 remain reserved. BF16 retains its original high-bit checks.

Pack eight E2M1 values per 32-bit word, with increasing K from the least significant nibble. Each A row and each B column occupies 32 consecutive bytes. Load E8M0 scale words into TMEM with ST16. A row `r` takes its scale word from row `r` at the A scale column. B column `c` takes its word from row `c % 32` at B scale column `+ c/32`. Bits 7:0 and 15:8 select the scale for the lower and upper 32 K elements. All three columns must belong to this CTA and must lie outside the destination tile. The B scale column may be at most 510.

### Asynchronous panel copies

For custom-2 funct7=1, funct3=0 launches a copy of one native 3,072-byte panel. All lanes supply the same 64-byte-aligned physical global address in rs1 and a 128-byte-aligned scratchpad byte offset in rs2. Both complete ranges must fit. The host reads immutable panel data through its physical data-memory port. Populate a globally visible source before issuing COPY.

A copy returns zero on descriptor acceptance. The engine reads 48 eight-beat bursts and writes 24 complete lines to the same scratchpad that feeds the MMA. Funct3=1 waits for the last local write. This wait and the MMA wait track their own operation. An independent MMA can read its complete A and B panels while a copy fills a disjoint buffer. A conflicting MMA waits until the copied panel is ready. A copy request presented while the engine is full stays pending. END drains both engines.

### Multi-warp CTA phases

START accepts a uniform warp count in rs1. Values 1–4 launch that many 32-lane warps, and x0 retains the original one-warp launch. An oversized count advances past START without allocating a CTA. Logical thread IDs span zero through `32 * warp_count - 1`. The CTA shares TMEM and scratchpad while each warp has its own x16 staging registers.

The CTA owns eight phase slots. With custom-2 funct7=1, rs1 selects a slot. EXPECT (funct3=2) registers the count of outstanding transactions supplied in rs2, up to 32 per slot. ARRIVE (3) takes a participant count in rs2 and returns the phase before the arrival. Each participating warp arrives once. BIND (4) reserves one event for this warp's next COPY or MMA. A bound command carries its slot through completion, including an ordered rejected MMA. TEST (5) takes the saved phase and returns one when the slot has changed phase. The software wait loop polls TEST and leaves the shared execution port available between queries.

A phase changes after all participants have arrived and the last registered event has settled. A completed phase can be observed on the following rising edge. Before reusing its slot, software synchronizes the participants that still need to observe the previous phase. The last warp's exit releases ownership of the shared state.

## Run on the RTX 5080

Use a case-sensitive Linux filesystem, Git, JDK 17, Mill 0.9.3, Verilator 5, Python 3 and a C++ toolchain. The build pins [OpenBPU3-SM](https://gitee.com/OpenBPU/OpenBPU3-SM/tree/ac278aba83030a5e9eae072d4fb351a00e04ce37) and its difftest submodule. Each mode has its own checkout under `build/openbpu4/`. Set `OPENBPU3_URL` to use a local Git mirror or `MILL` for a specific Mill executable. From the Andante repository root, run

```bash
integration/openbpu4/build.sh baseline
test/openbpu4/run.sh baseline build/openbpu4/baseline/generated/NutCore.v build/openbpu4/baseline/kernel
integration/openbpu4/build.sh integrated
test/openbpu4/run.sh integrated build/openbpu4/integrated/generated/NutCore.v build/openbpu4/integrated/kernel
test/openbpu4_adapter/run.sh
```

The host regression fetches its program over the normal instruction-memory port. Its checks cover legacy MAT4X4, BF16 operand stores, launch retirement, independent register writeback before completion, all 2,048 TMEM results, consecutive launches and CTA release. The focused adapter regression exercises individual handshake boundaries.

See the [execution coverage table](parity.md) for the pinned Vortex comparison and the [cross-K test](../../test/openbpu4/README.md) for the two-panel numerical oracle.

Run the [two-case sparse-attention replay](msa/README.md) against the integrated full-core simulation to compare scores, selected blocks, BF16 outputs and stage timing against Vortex.

# Vortex Blackwell-style Tensor Core proposal

## 1. Purpose and scope

Sparse attention prefill uses BF16 matrix products for projections and attention, and block-scaled MXFP4 matrix products for index scoring. The baseline runs selection, gather and other scalar work on Vortex. The RTL experiment asks how many physical dot lanes Vortex can keep busy with these operand streams. Lane count, TMEM capacity and TMEM read/write bandwidth are independent build parameters.

This proposal targets Vortex v3.0 with one active CTA and **one asynchronous MMA command per core**. The earlier four-MMA-core integration established a reference data path using Vortex tile buffers. Its cycle counts and concurrent-command results apply to that implementation. The single-array design below requires its own RTL measurements.

## 2. Architecture and interfaces

| Resource | Responsibility |
| --- | --- |
| Vortex core | Reuse warp issue, WGATHER operand packing, commit, DXA, banked local memory and CTA transaction barriers. One issuing lane submits a command. Acceptance releases the issuing instruction and DXA can progress during compute. See the [supported instructions](supported_instructions.md). |
| Command slot and slice scheduler | Latch the accepted command, barrier address and tile coordinates. Visit 16 groups of eight output rows and N/4 groups of four output columns, advancing the column group first. The native 8×4 slice is the unit of scheduling and writeback. |
| Operand fetch | Use the RV32, 32-thread, 32-bank dense FEDP2K tile-buffer geometry. Fetch B through the native B buffer. Fetch A through the native A buffer or directly from TMEM. The TMEM A form generates zero reads through the SMEM A buffer. |
| Dot array | Share one array across all slices. Each lane computes one full BF16 K16 or scaled MXFP4 K64 dot, including the FP32 accumulator input. Configure 1–32 lanes for each format independently. Preserve the reduction and FP32 packing rules. [BF16 arithmetic](../allegro/rtl_specs/dot/blackwell_f16tf32_dot.md) · [Scaled FP4 arithmetic](../allegro/rtl_specs/dot/blackwell_fp4_dot.md) |
| TMEM | Each column holds 128 × 4 bytes. Configure column count and the aggregate read and write budgets R and W independently, in 16-byte words per cycle. TMEM A, both MXFP4 scales, old C and explicit loads compete for R. D and explicit stores compete for W. Capacity sets both physical storage depth and the software allocation range. |

```mermaid
flowchart LR
    Issue["Lane 0 issues MMA"] --> Slot["Command slot and slice scheduler"]
    Slot --> Fetch["Fetch slice"]
    AB["SMEM A/B tile buffers"] --> Fetch
    TM["TMEM"] -->|"A if selected, MX scales, old C if accumulating"| Fetch
    Fetch --> Dot["Issue full-K dots"]
    Dot --> WB["Write masked FP32 results"]
    WB -->|"D"| TM
    TM -->|"D write acknowledgements"| Done["Command completion"]
    Done --> Bar["Vortex transaction barrier"]
```

## 3. Pipeline and ownership

| Stage | Transfer and release condition |
| --- | --- |
| Fetch | Assemble eight A rows, four B columns, the required scales and any old C. Mark a slice ready after all required fragments arrive. A fill slot can accept the next slice while dot issue owns the current one. |
| Dot issue | For L lanes, issue the 32 cells in ceil(32/L) accepted beats. Mask unused lanes in the last beat. Hold inputs through the final consuming beat and carry the coordinates and cell mask with each result. Reserve result capacity before launching an unstalled pipeline, or propagate backpressure through it. |
| Writeback | Form masked 16-byte writes. Keep each pending request stable until granted. Release payload storage after its transfers and retain acknowledgement accounting until every accepted write is visible. An aligned slice writes eight words, requiring at least two grant edges at W = 4. A base one column past a word boundary spans two words per row. Adjacent slices then share words with disjoint byte masks. |

All transfers sample valid and ready on the rising edge. A stage may hand off a slice and accept its successor on the same edge. Count every grant and acknowledgement, including simultaneous transfers across banks. An outstanding acknowledgement permits independent slices to advance while buffers have space. Sustained downstream backpressure eventually stalls fetch.

**Aliasing.** Capture command-entry TMEM A and scale values before the first D write that could destroy them. Keep each affected value through its final use, including later slices. Read old C before overwriting the corresponding cell in accumulate mode. Preserve unrelated bytes on every masked write.

**Completion.** After the final slice issues, drain all dot results, pending write requests and outstanding D acknowledgements. Send one completion event to the command's registered barrier and hold it through barrier backpressure. Backpressure another MMA while the slot is occupied. The earliest acceptance edge for its successor is the rising edge after the completion event transfers. The CTA retains ownership until explicit transfers and pending notifications also drain.

## 4. RTL acceptance

1. **Show three stages advancing on one edge.** Run an independent BF16 overwrite stream with ready consumers. After warm-up, record one rising edge with a slice-tagged operand-fetch handshake for i+1, a dot-issue handshake for i and a TMEM write grant for i−1, all from the same command. A stalled valid signal contributes zero transfers. Record useful dots, elapsed and dot-active cycles, A/B refill bytes and TMEM read/write bytes.
2. **Check data and address boundaries.** Cover both precisions, both A sources, unequal K32 scales, overwrite and accumulate. Compare every FP32 bit with independent arithmetic references. Exercise the last legal and first overflowing A bases, unaligned legal TMEM columns, D overlapping A or scales, and preservation of adjacent masked bytes.
3. **Check folded issue and backpressure.** Test 32, 8 and 7 lanes per slice. Independently stall operand returns, dot acceptance, write grants, acknowledgements and barrier delivery. Check stable payloads and exact cell coverage. Hold a second MMA at issue and delay the last D acknowledgement. Require exactly one completion for the first MMA and check the specified slot-reuse edge.
4. **Separate capacity and bandwidth.** At fixed capacity, vary R and W one at a time with concurrent explicit transfers. At fixed R/W, vary column count and check allocation bounds and CTA reuse. Measure the overlap witness on the RTX 5080 RTL host under the stated service conditions.

# Vortex Blackwell-style Tensor Core microarchitecture brief

The proposed Vortex v3.0 baseline serves one active CTA and accepts one asynchronous MMA command per core. Sparse attention prefill uses BF16 matrix products for projections and attention, and block-scaled MXFP4 matrix products for index scoring. Vortex executes selection, gather and other scalar work. One 32-lane Tensor Core executes BF16 M32N64K16 and block-scaled MXFP4 M32N64K64. The experiment measures whether its operand buffers and one 64 KiB TMEM partition sustain one 8×4 slice per cycle. The earlier four-MMA-core integration established the tile-buffer data path. Throughput and overlap for the single-array design require separate RTL measurements. See the [supported instructions](supported_instructions.md) for the kernel interface and operand layouts.

## 1. Top-level organization and resources

DXA stages panels in banked local memory (SMEM). Lane 0 submits an MMA to the command slot. The scheduler feeds the dot array one 8×4 output slice at a time, and the array writes FP32 results to tensor memory (TMEM). The warp register file accesses TMEM through explicit window loads and stores. Solid arrows show commands and data. Dashed arrows show write acknowledgements and completion events.

```mermaid
flowchart LR
    GM["Global memory"] --> DXA["Vortex DXA"] --> SM["SMEM"]
    Issue["Warp issue"] --> Slot["MMA command slot and slice scheduler"]
    Slot --> Fetch["Operand fetch"]
    SM --> AB["Native A/B tile buffers"] --> Fetch
    TM["TMEM"] -->|"A if selected, MX scales, old C if accumulating"| Fetch
    Fetch --> Dot["Dot array"] --> WB["Masked writeback"]
    WB -->|"D"| TM
    RF["Warp register file"] <-->|"Window loads and stores"| TM
    TM -.->|"D write acknowledgements"| Done["Command completion"]
    Done -.-> Bar["CTA transaction barrier"]
    DXA -.->|"Copy completion"| Bar
```

### Execution resources and shared ports

The RV32 core reuses Vortex warp issue, WGATHER descriptor packing, commit, DXA and CTA transaction barriers. Acceptance releases the issuing instruction. The command slot holds the descriptor, barrier address and slice coordinates through completion delivery. Independent DXA transfers can progress during compute.

The 32 dot lanes share the native RV32, 32-thread, 32-bank dense FEDP2K operand geometry. Each lane produces one FP32 output from a full BF16 K16 or scaled MXFP4 K64 reduction and the accumulator input. The two formats use the existing [BF16 arithmetic](../allegro/rtl_specs/dot/blackwell_f16tf32_dot.md) and [scaled FP4 arithmetic](../allegro/rtl_specs/dot/blackwell_fp4_dot.md).

| Storage per TC | Capacity | Use and release |
| --- | --- | --- |
| A ping-pong buffer | 2 × 256 B | Eight rows occupy one slot. Hold the current group for 16 column slices while the other slot fills. Release after the sixteenth consuming handshake. Selecting TMEM A generates zero SMEM A-buffer reads. |
| B tile buffer | 16 × 128 B | Each slot holds four columns from SMEM. The sixteen slots cover the 2 KiB panel. Release each slot after its fourth consuming handshake, in the last row group. |
| C read FIFO | 4 × 128 B | Assemble one old-C slice per entry and supply slices in issue order. Overwrite mode injects FP32 +0. |
| D writeback FIFO | 4 × 128 B | Hold a slice until all its masked write requests transfer. Retain separate accounting for outstanding acknowledgements. |

The four buffers hold 3.5 KiB of payload. Scale storage, tags, valid bits and acknowledgement state are additional. Rolling replacement applies to individual A and B slots. A stall preserves a slot through its last consumer. The next command can refill released slots with its own descriptor after acceptance.

### TMEM partition and bank mapping

The CTA sees 32 rows × 512 columns of 32-bit cells. Two groups of eight banks implement the 64 KiB partition. Each bank contains 256 words of 128 bits, accepts one read and one write per cycle (1R1W), and has a write enable for each 32-bit cell. The partition can grant up to 256 B of reads and 256 B of writes on the same edge when requests occupy distinct banks in each direction.

| Physical field | Logical address bits |
| --- | --- |
| Bank group | `col[2] XOR row[3]` |
| Bank within group | `row[2:0]` |
| Word address within bank | `{row[4:3], col[8:3]}` (concatenation) |
| Cell within word | `col[1:0]` |

A four-column-aligned 8×4 FP32 slice occupies one 16-byte word in each of the eight banks of one group. All eight requests can transfer on one grant edge. The SRAM latency and return handshakes determine when the complete slice is available. Successive aligned column slices alternate groups. Register windows, A prefetch, scales and C share bank read ports. Window stores and D share bank write ports.

## 2. Instruction scheduling

### 2.1 Command acceptance and slice order

Schedule four groups of eight output rows. For each row group, advance through all sixteen groups of four columns before changing rows. Each of the 64 accepted issue beats computes 32 distinct cells. Hold a second MMA at issue while the slot is occupied.

### 2.2 Operand dependencies and prefetch

Mark a slice ready after all its required operands arrive. For TMEM A, an aligned eight-row fragment contains eight 32-bit cells per row. Fetch its two 128 B halves on edges when the corresponding bank group is free. While an aligned C stream occupies alternating groups, the current A slot serves 16 slices, giving the controller time to fetch the next A group before the row transition. Track grants and returns separately. An A-from-SMEM command uses the same 256 B fragment size. B always comes from SMEM.

Retain the two K32 scale factors for each MXFP4 A row and B column across their consumers. When D aliases an A or scale cell, capture its command-entry value before the first write that could destroy it and keep it through the last use. Read old C before overwriting its cell. Concurrent read and write grants to a bank must preserve these rules for same-word accesses.

### 2.3 Dot issue, writeback and backpressure

All transfers sample valid and ready on the rising edge. A stage may hand off a slice and accept its successor on the same edge. Carry the slice coordinates with the dot results. Reserve D capacity before launching a result that cannot stall, or propagate backpressure through the dot pipeline. A delayed acknowledgement can coexist with younger independent slices while buffer and tracking capacity remain available.

For an unaligned D base, a row spans two bank words. Split its requests, apply the corresponding cell masks and preserve neighboring cells, including those shared with an adjacent slice. Hold each pending request stable until grant. Count all grants and acknowledgements across banks on each edge.

### 2.4 Traffic per accepted issue beat

The table divides command traffic by 64 issue beats. It assumes aligned, disjoint operands, no external contention, and one refill per source word. A complete command consumes 1 KiB of A and 2 KiB of B and writes 8 KiB of D. Accumulation also reads 8 KiB of old C. The array consumes 256 B of A and 128 B of B on every issue beat through reuse in the tile buffers.

| Accumulate mode | SMEM read | TMEM read | TMEM write |
| --- | ---: | ---: | ---: |
| BF16, SMEM A | 48 B/beat | 128 B/beat | 128 B/beat |
| BF16, TMEM A | 32 B/beat | 144 B/beat | 128 B/beat |
| MXFP4, TMEM A, word-aligned separate scale regions | 32 B/beat | 160 B/beat | 128 B/beat |

MXFP4 uses 192 scale bytes across 32 rows and 64 columns. In the specified layout each of the 32 TMEM rows holds one A-scale cell and two B-scale cells. When each scale region starts on a word boundary, the two B cells share one word per row. Reading each physical word once transfers 32 words for A scales and 32 for B scales, or 1 KiB per command. Overwrite removes the 128 B/beat C read. Elapsed-cycle throughput also depends on bank arbitration, SRAM latency, startup and drain.

### 2.5 Completion and visibility

After the final slice issues, drain all dot results, pending writes and outstanding D acknowledgements. Deliver one completion event to the registered barrier and hold it until accepted. The next MMA can enter at the earliest on the rising edge after that transfer. CTA ownership extends through outstanding explicit transfers and pending notifications.

## 3. RTL acceptance

Run the following tests on the RTX 5080 RTL host. Record the SRAM return latency, per-client bank grants, cycles without dot issue and elapsed command cycles from acceptance through barrier delivery. Classify issue gaps by missing operand, dot backpressure or unavailable writeback capacity.

1. **Exercise the row-group transition.** Use aligned BF16 TMEM A, accumulate, resident B, ready consumers and no external traffic. Trace C returns and A prefetch grants in the group unused by C. Check whether slices 15 and 16 (zero-based) issue on consecutive edges as A changes slots. Report consecutive issue beats, bubbles and their causes across the full command.
2. **Check layout and arithmetic.** Cover both precisions and A sources, overwrite and accumulate, unequal K32 scales, last legal and first overflowing bases, unaligned legal columns and D overlapping A or scales. Compare every FP32 cell with independent arithmetic references. Check masked neighbors and that TMEM A generates zero SMEM A reads.
3. **Stress arbitration and storage.** Contend scale prefetch and explicit windows with MMA. Check at most one read and one write grant per bank per edge, correct returned data across warps, exact slice coverage and FIFO backpressure. Stall read returns, dot acceptance, writes and acknowledgements independently. Verify the A/B release handshakes and the four-entry FIFO limits.
4. **Delay completion.** Withhold the final D acknowledgement, then stall barrier delivery while another MMA waits. Check exactly one completion, the next-command acceptance edge and CTA retirement after explicit transfers drain.

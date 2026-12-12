# Acceptance for the five MXFP4 profiles

[Software and outputs](../openbpu4/sparse-attention.md) · [Revision 2](proposal.md) · [Service assumptions](analysis.md) · [Current hardware](README.md#what-runs-today)

Use the same stored inputs, quantization, signed weights, page versions, layer and consumer in both arms. Stop a matched comparison at the first unexplained divergence. Test attention independently of ranking.

## CPU contract checks

From the repository root, on a host with Python 3 and C `fmaf` in libm, run

```sh
python3 -B -m unittest discover -s test/openbpu4_andante -p test_mxfp4_contract.py -v
```

The [example](../../test/openbpu4_andante/mxfp4_contract.py) covers row construction, descriptor encoding and range checks, half-plane conversion, local dots, ordered FP32 scoring, radix selection and logical visits. The [tests](../../test/openbpu4_andante/test_mxfp4_contract.py) exercise 1,024 bounds at each length for each profile, masked tails across two key blocks, edge lists and formulas. They use the [integer-significand reference](../../test/vortex_blackwell/reference.py) for the local leaves and C `fmaf` for single-rounding pairs. They do not execute RV64 code, validate a GPU fragment, run attention, establish RTL timing or measure area.

## Arithmetic

1. **K64 cancellation.** Use the [SM120 discriminator](../andante-sm120/datapath.md#tandem-fp4-dot-and-ordered-epilogue). Only dimensions 0, 32, 64 and 96 of one head are active. Q is one, K is `[1,1.5,−1,0]`, Q scales are one and K scales are `[1,2^−24,1,1]`. Give ID 0 this key, IDs 1..k zero and this head unit weight, with all other weights zero. The local truncating reference produces `0x3f800000` then +0, retaining 1..k. Rounding the exact low sum to nearest would give `0x3f800001` then `2^−23`, retaining 0 and 2..k. Record native SM120 low and high bits explicitly. Neither assumption substitutes for that observation.
2. **Weighted reduction.** Use the [fused rounding case](../andante-sm120/analysis.md#4-validation-contract) with weights `1+2^−23` and `−2^−100`, dots `(1.5,0)` for IDs 0..k−1 and `(1.5,1)` for ID k. Expect `0x3fc00002` then `0x3fc00001` and IDs 0..k−1. An FP64 intermediate rounded again can lose the cutoff distinction. Repeat over both H, all four sum lanes, nonzero last heads, subnormals, cancellation and both zero signs.
3. **Faults.** Inject scale 255 even on a zero product. Vary the first bad head, half, padded key and current token. Require live nonfinite detection before ReLU. Capture partials, products, fused terms, lane sums and final raw score bits in an untimed trace. Masked or prefetched operands have no numeric effect. Compare each orientation of native and IDX K64 against the reference before comparing ranking or throughput.

## Selection and mapping

Compare a full sort by descending (finite score, ID) with software and hardware after every retained prefix. Check exact ascending IDs, count, unused `−1` words and guard bytes. Exercise V=0, 1, 15, 16, 17, 31, 32, 33, k−1, k, k+1, 2,047..2,049, 4,095..4,097, 131,072 and 524,288. Include negative, equal, increasing and decreasing scores.

| Witness | Required observation |
| --- | --- |
| A 2,048-word slot starting at revision 1 offset `0xe000` | Its last 128 B overlap the descriptor at `0xff80`. The other old slot at `0xe800` also overlaps. Reject that layout. Verify both new slot extents and alternating k. |
| `V=2049` with late service | The one-entry final run can wait behind a full merge. No stale lane participates. |
| 4,096 equal scores, k=2,048 | A histogram bin reaches 4,096. Twelve bits would wrap. Keep IDs 2,048..4,095. |
| First 2,048 scores all greater than the next 2,048 | The terminal ID line fills early. Continue retiring losers and publish after final ACK only. |
| GLM n=2,051 and 2,052 | Expand 512 groups and three tail tokens, then select 512 of 513 groups and no tail. |
| ERNIE n=128, 129 and 2,176 | Empty remote, then remote token zero, then 2,048 remote plus 128 local. No overlap or duplicated sink. |
| Kimi and Mistral n=2,049 | Equal scores retain 1..2,048. A low current score can exclude it. Verify all 96 Kimi heads and the chosen full Mistral layer. |
| CSA prepared count below `n//4` | Cap V, translate one compressed vector per ID, keep local and compressed page tables separate even for equal numeric IDs. |

For each request compare physical addresses, valid masks, page crossings, scale bytes and every gathered value. Exercise nonidentity index mappings before flattening, independent request pools, a rewritten final partial block, final padding at the aperture end and tiny rows with only local or tail attention.

## Implementation gates

- **Build isolation.** Run [native and enabled regressions](../../integration/openbpu4/baseline/README.md#build-and-run) on both widths. Keep revision 1 images paired with their ABI. For revision 2 reject mixed versions, malformed control bits, wrong mask, unaligned or wrapping spans, nonzero unused bytes and non-null inputs for V=0. Test a legal exact end and one line beyond. Verify the 148-bit request cannot alias a barrier command. Check status retention under integer writeback contention.
- **Producer.** Assert setup lines `0/36/72`, 17 key lines per group, exact masks and beat counts, low feedback, high-bank reservation, the H-dependent last chunk and one ordered rank per eligible key. Randomize tag order and native K64 bursts. Collide DXA and IDX returns to one core with different tags. Test concurrent native K16 and IDX K64 returns. Check FP bit patterns and capture at seven edges against SoftFloat and a native fragment trace separately.
- **SMEM.** Record row, owner, direction, grant, return and terminal flag. Stall a run seal behind a pending merge request, then a terminal write behind DXA. Require held payload, one ACK per write and no read of an unacknowledged line. Verify repeated same-bin increments and stable in-place output with pauses at every line boundary. Replay the [service assumptions](analysis.md#merge-service) and slower legal service. Check the first reusable edge after ACK and the first unblocked reservation after run retirement.
- **Ownership and failure.** Change the barrier between visits. Test an old-parity wait, poll and attempted mutation on the final ACK in separate trials. Delay the wait response past wake, close without a consumer and try LR/SC across an IDX grant. Inject invalid scale, overflow, AXI read/write errors, partial AW/W, timeout and simultaneous faults. Verify priority, no spurious success, complete external drain, fresh CTA and restart at the same addresses.
- **Consumer.** Capture mapped inputs, logical tile order, maximum and denominator rescaling, FP8 conversion and K32 feedback, all BF16 outputs and required FP32 LSE. Compare both paths bitwise using the same consumer and independently check against the pinned workload implementations. For CSA include the [underflow and sink-only case](../andante-sm120/analysis.md#4-validation-contract). A BF16-only PV replacement needs a separate arithmetic profile.
- **End to end.** Compare one fresh-index layer at all three lengths and matched steady load per the [capacity and comparison rules](../openbpu4/sparse-attention.md#capacity-and-comparison). Keep binaries, disassembly, memory extents, counters and claims tied to their input and build hashes. Measure native, serialized and overlapped arms. Report idle cores, transfer costs, exposed contention and tail effects.
- **Physical evidence.** Compare common parameters, device or cell library, macros, constraints and instrumentation. Separate isolated synthesis, full place and route, and [board readback](../../experiments/level3-rtl/e14-fpga/README.md#openbpu4-bring-up). Report RAM packing, FFs, LUTs, DSPs or cell area, critical paths, setup and hold, power and achieved clock. Check the [private RAM alternative](analysis.md#area-and-timing-choices) if the shared row mux or SMEM traffic dominates. A 50 MHz clock request supplies no timing evidence.

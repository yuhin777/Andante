# Query-resident digital SRAM-CIM scorer

The [indexer](README.md) programs a tile of eight adjacent queries once. Every streamed key addresses all eight queries in parallel. One enabled compute edge processes a pair of heads for each query. All profiles use the same 16 columns, the same four slices per column and the same [SRAM-CIM selector](sram-cim.md).

## Resident queries and local products

Each [behavioral slice](../../experiments/level2-sm120/e07-design-space/sram-cim/q_slice.sv) stores 32 rows of 32 E2M1 nibbles. Map [prepared query](programming-model.md#prepared-inputs) row r, head h and dimension d as follows.

```text
column = 2r + (h mod 2)        address = floor(h/2)
slice  = floor(d/32)           lane    = d mod 32
```

Each 32-byte value sector programs two adjacent slices in one column. Route the separate scale and weight sectors into 16 local metadata banks addressed by the same pair index. H32 uses only addresses 0 through 15. Mask absent rows. Finish programming all required sectors before issuing any compute. The next owner reprograms every live location.

A key broadcast carries 128 nibbles and four scales. Within each selected SRAM row, gate the decoded key magnitude by the stored fraction and the stored implicit leading bit. Combine the two contributions locally, apply the resident exponent shift and XOR the signs. The magnitude codebook in units of one half is `0,1,2,3,4,6,8,12`. For resident bits `{s,e[1:0],f}` and broadcast magnitude m in these units,

```text
t = ((f ? m : 0) + (e != 0 ? 2m : 0)) << max(0, e−1)
product = (s XOR key_sign) ? −t : t
```

The design requires isolated compute read paths from resident bits into these gates and a local reduction tree. Sum lanes 0–15 and 16–31 separately in signed quarter units. A slice emits two 13-bit partials, each bounded by ±2,304, plus one bit indicating any nonzero product in the block. A nonzero term that later cancels still sets the bit. No raw Q read port crosses the macro boundary. Across all 64 slices, **2,048 products and 128 group reductions** occur in the memory macros per enabled compute edge. Each enabled edge registers the partials. The pipeline drains at a group stop. The RTL describes observable behavior. Physical bit cells, gating, tree placement, loading and timing need a custom implementation.

## Key delivery

Use four independent single-port slots, each with 34 sectors of 32 bytes and a receipt mask. A contiguous group g of 16 keys occupies slot `g mod 4`. Reserve the slot before its first request. Carry owner, group and sector tags. A slot can fill while a different slot feeds computation. Allow up to 136 outstanding sectors and accept at most one reply per edge directly into a reserved destination. A sector counts only when written. Return its credit once. A stale or duplicate reply cannot alter data or restore credit. A stalled request keeps its payload until accepted or withdrawn on abort.

Start the next group as soon as its last write is visible. Use four enabled edges before every key. Issue two 32-byte value reads and a scale-sector read, then capture the last one-cycle response. Hold the resulting 68 bytes for every pair of heads. This uses one key latch and no replay network. Keep the ring slot until the last key's final pair enters the compute array. Release at e allows its first refill request at e+1. Mask unused rows and IDs at or beyond their exclusive bound V throughout. Missing groups insert bubbles while the pending arithmetic drains. No fixed refill deadline is required.

```text
P = H/2                      compute beats per key
F = 16 × (4 + P)             clocks per group before selection stops
G = ceil(max(V) / 16)        number of groups
```

For the fixed-latency reference let B[g] be the first free edge after g groups, B[0]=0, and let I be the next free request edge, initially zero. With latency L from sector issue to SRAM commit, iterate from g=0. Set `I = max(I, B[max(0,g+1−4)]) + 34` and `B[g+1] = max(B[g], I+L) + F`. The [DMA model](../../sm120/model/frontend/dma.py) adds selection stops separately and conservatively keeps all of this no-stop wait. Out-of-order service must still wait for every receipt. Timings use contiguous addresses and fixed reply latency.

## Continuous issue model

The optional [continuous profile](../../sm120/model/frontend/prefill.py)
models one pair per enabled clock across key boundaries. With P = H/2, a
16-key group takes 16P issue clocks. The reference scheduling rules elsewhere
in this document still apply to the default profile.

* Read scale, low and high sectors on B−3 through B−1 for a first low dot
  at B. Stage the four scales in one 32-bit register. Use the outgoing low
  half before replacing it on B−1 and the outgoing high half before replacing
  it on B. A stop at B suppresses the new low dot while the previous high
  dot completes. Keep the staged key until launch. Delay the high Q address,
  valid, metadata and ID by one enabled clock and shorten upper alignment
  accordingly. The dependent FP32 K64 boundaries and rounding order stay fixed.
* For half h, let g = h >> 1 and b = h & 1. Fetch value sectors 34g + 16b
  through 34g + 16b + 15, then scale sector 34g + 32 + b. These two ranges
  preserve the [external layout](programming-model.md). Use bank h mod 4,
  subslot (h >> 2) mod 2. Keep 136 sector credits. Start one 17-sector burst
  every 8P clocks. With fixed latency L the first scale read is at L+17 and
  the first low dot at L+20. Release after capturing the eighth high half,
  7P clocks after the first low. Reuse starts on the following edge.
  Continuous service requires L+20+7P+1 ≤ 64P. Freeze burst starts at a
  registered stop and let accepted bursts and replies finish.
* Let s follow the final lane ADD, 30 clocks after the last low issue.
  Save old lane 0 at s and lane 2 at s+2 before direct initialization.
  Use the single ADD at s+1 and s+3 for the pair sums. Reuse the saved
  operand register for the first sum and capture the second separately.
  Allow the final ADD from s+8, using the first slot free of normal
  updates. With g missing issue clocks before the next key, its offset
  from s is P+g for g ≤ 4 and 8 otherwise, including drain. Keep the
  pending reduction ID through this grant. Emit rows 0–7 at grant+4
  through grant+11. Sample the old last row before replacing its vector.
* The uninterrupted last-row tail is P+41 clocks and the drain tail is
  49. At the first low issue of a group, count only earlier appends.
  H32 and H64 have four and three outstanding scores per row. With a
  watermark of k+480, occupancy is bounded by k+499 and k+498 respectively.
  A half boundary never starts a selector transaction. Recompute all
  launch decisions using the [new arrival schedule](../../experiments/level2-sm120/e07-design-space/sram-cim/expanded.md#continuous-issue).

The request model assumes fixed, ordered ingress service between pauses.
It rejects a DMA gap in a reduced trace. The [live edge test](../../sm120/test/test_live_issue.py) independently
couples reordered sector returns and single-port retries to score arrivals,
registered stops, exact eligible winners and first legal reuse. It charges
the actual drain when a late half moves a watermark check. Its injected
latencies are diagnostics outside the fixed-service throughput model. Timing closure, independent plane enables
and preservation of the clock under retiming are assumptions.

## Tandem FP4 dot and ordered epilogue

Each D128 result uses two dependent K64 sums. The first starts at +0 and consumes dimensions 0–63. Feed its FP32 result into the second for dimensions 64–127. Both slice pairs compute together. Delay the upper partials and their scales for the low result. Only the alignment, accumulation, conversion and subsequent head reduction sit outside the product macros. Native K16 and K32 remain available. The runtime serializes competing native K64 on the same SM.

Use the grouped fixed-point summation in [MMA-Sim, Algorithm 9 and Table III](https://arxiv.org/pdf/2511.10909#page=9) as the arithmetic model. For one K64 step let e be the sum of the unbiased UE8M0 exponents of a 32-value block and c the input FP32 accumulator. Align to the maximum of the exponent of c and the exponents of blocks with any nonzero product. Use −126 for zero or subnormal c. The block activity rule is an explicit [native oracle](../../experiments/level2-sm120/e07-design-space/sram-cim/native.cu) test. It distinguishes a cancelled sum from disjoint nonzero operands.

For common exponent E truncate each signed quarter-unit group sum scaled by `2^(e−E+33)` toward zero to an integer. Align c to units of `2^(E−35)` with the same truncation. Add the four integers and aligned c exactly, then convert back to FP32 toward zero. A signed 48-bit sum covers four magnitudes of at most 576 plus an aligned accumulator smaller than two, with 35 fractional bits. Use widened signed exponent differences and saturate oversized right shifts to zero. Never merge the two partials before truncation. Require both native K64 boundaries to match. The CUDA check exercises finite synthetic inputs with bounded exponents.

For the cancellation check set query values to one at dimensions 0, 32, 64 and 96 and zero elsewhere. Use unit query scales, key values 1, 1.5, −1 and 0 there and key scales 1, 2⁻²⁴, 1 and 1. Check the low bits against `0x3f800000` and the final result against +0. A changed low result can change cutoff ties.

At pair index p take h=2p and j=p mod 4. Apply the [native head order](https://github.com/flashinfer-ai/flashinfer/blob/785218e74a1e70f9a32014d720b5fbac735ee46f/flashinfer/experimental/sm120_dsa_indexer/csrc/sm120_dsa_indexer.cuh#L2990-L3015) independently per row. All indicated operations round to nearest binary32 with ties to even and preserve subnormals.

```text
z[h]    = max(dot[h], 0)
odd     = mul_rn(z[h+1], weight[h+1])
pair    = fma_rn(z[h], weight[h], odd)
lane[j] = add_rn(lane[j], pair)        initially +0
score   = add_rn(add_rn(lane[0], lane[1]), add_rn(lane[2], lane[3]))
```

## Stalls and finalization

All offsets below count enabled scorer edges. Each row has one multiplier, one FMA, one adder and four accumulators. A pipelined adder takes three edges to register a result, visible on the next edge. Updates of one lane are four edges apart. Initialize the first four lanes directly from the pairs with the signed-zero behavior of adding +0. This frees the adder during initialization.

Let u follow the last pair update issued for a key. The next four slots are free from the key loads. Issue the sums of lanes 0+1 at u+1 and 2+3 at u+3. Issue their sum at u+7, during direct initialization of the next key. The first normal update for the next key can issue at u+8. Retain the final results at u+10 and serialize the eight scores in row order starting at u+11. Keep these slots even when no next group arrives. The minimum distance between successive output vectors is 20 enabled edges. The model reserves 48 clocks after last issue for the pipeline and serialization, allowing up to 29 edges to the last pair update. This is a service assumption. Longer latency or initiation intervals must be charged explicitly.

### Group launch and drain

Only the first key-load edge commits a group of 16 keys. Filling a DMA slot makes its data available without committing a launch. Sample the registered `stop_request` before launching. If it rises on the launch edge, finish this entire group. Never commit a second group in advance. Keep arithmetic, valid bits, reads, metadata, accumulators and the output cursor advancing through the last issued result. The selector accepts every candidate until the drain handshake. DMA can continue into its reserved slots.

The [selector](sram-cim.md#append-and-stop) requests a stop at k+480 records. Under the modeled schedule, the eight results for each key arrive 41 through 48 edges after its last pair enters the scorer. At the next group launch the preceding key's results are due 40 through 47 edges later. With a minimum spacing of 20 edges (H32) or 36 (H64), three or two old keys per row may still be outstanding. Include an arrival on the launch edge. A row below the threshold can therefore grow to at most `k + 479 + 3 + 16 = k + 498`, within the k+512 capacity. Longer tails or additional committed groups require a new bound. Even shorter tails can change the admission trace.

After the last scheduled position drains, offer `pause_valid` if a stop is pending and more groups remain. If no group remains, offer `end_valid` directly. No command shares an accepted edge with a candidate. Resume on the first legal edge after the selector clears its stop. A missed DMA deadline may drain earlier keys before launch. The trace model assumes consecutive groups between stops and checks this condition for the studied link latencies. Physical designs must sample the live stop signal after any wait.

Detect reserved scale 0xff, nonfinite weights, nonfinite dots before ReLU and nonfinite final scores for live positions only. Follow the [abort contract](programming-model.md#faults-and-abort). For ranking, canonicalize either zero to +0, complement all bits of negative scores and flip the sign bit of nonnegative scores. Larger unsigned ranks win.

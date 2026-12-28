# Query-resident digital SRAM-CIM scorer

The [indexer](README.md) programs a tile of eight adjacent queries once. Every streamed key addresses all eight queries in parallel. One enabled compute edge processes a pair of heads for each query. All profiles use the same 16 columns, the same four slices per column and the same [shared heap](../../sm120/model/heap.md).

## Resident queries and local products

Each slice stores 32 rows of 32 E2M1 nibbles. Map [prepared query](programming-model.md#prepared-inputs) row r, head h and dimension d as follows.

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

The design requires isolated compute read paths from resident bits into these gates and a local reduction tree. Sum lanes 0–15 and 16–31 separately in signed quarter units. A slice emits two 13-bit partials, each bounded by ±2,304, plus one bit indicating any nonzero product in the block. A nonzero term that later cancels still sets the bit. No raw Q read port crosses the macro boundary. Across all 64 slices, **2,048 products and 128 group reductions** occur in the memory macros per enabled compute edge. Each enabled edge registers the partials. The pipeline drains after the last key. Physical bit cells, gating, tree placement, loading and timing need a custom implementation.

## Key delivery

The [DMA model](../../sm120/model/frontend/heap_dma.py) reserves four
single-port banks with two half groups per bank. Each half holds the
16 value sectors and one scale sector for eight keys. Reads and returns
carry the owner and sector identity. One sector issue and one direct
fill are possible per edge. A sector counts only when written. Return
its credit once. A stale or duplicate reply cannot change the data or
restore credit. No owned half may be refilled before its last high capture.

## Continuous issue model

The [continuous profiles](../../sm120/model/frontend/prefill.py) issue
one pair per enabled clock across key boundaries. With P = H/2, a
16-key group takes 16P issue clocks. Mask rows and IDs outside their
exclusive bounds throughout the arithmetic and selection path.

* Read scale, low and high sectors on B−3 through B−1 for a first low dot
  at B. Stage the four scales in one 32-bit register. Use the outgoing low
  half before replacing it on B−1 and the outgoing high half before replacing
  it on B. Delay the high Q address,
  valid, metadata and ID by one enabled clock and shorten upper alignment
  accordingly. The dependent FP32 K64 boundaries and rounding order stay fixed.
* For half h, let g = h >> 1 and b = h & 1. Fetch value sectors 34g + 16b
  through 34g + 16b + 15, then scale sector 34g + 32 + b. These two ranges
  preserve the [external layout](programming-model.md). Use bank h mod 4,
  subslot (h >> 2) mod 2. Keep 136 sector credits. Start one 17-sector burst
  every 8P clocks. With fixed latency L the first scale read is at L+17 and
  the first low dot at L+20. Release after capturing the eighth high half,
  7P clocks after the first low. Reuse starts on the following edge.
  Continuous service requires L+20+7P+1 ≤ 64P. A longer fixed
  latency inserts a refill delay every eight half groups.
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
  49. The [FIFO bound](../../sm120/model/heap.md#fifo-bound) accounts
  for every eligible score, including final-group bursts.

The request model assumes fixed delivery between service events. The
[tile checks](../../sm120/model/tests/test_heap.py) separately exercise
variable return latency, bank conflicts and read retries. The
[burst reference](../../sm120/test/test_continuous.py) checks port
occupancy and the first legal reuse edge. Issue frequency and hardware
timing closure remain assumptions.

## Tandem FP4 dot and ordered epilogue

Each D128 result uses two dependent K64 sums. The first starts at +0 and consumes dimensions 0–63. Feed its FP32 result into the second for dimensions 64–127. Both slice pairs compute together. Delay the upper partials and their scales for the low result. Only the alignment, accumulation, conversion and subsequent head reduction sit outside the product macros. Native K16 and K32 remain available. The runtime serializes competing native K64 on the same SM.

Use the grouped fixed-point summation in [MMA-Sim, Algorithm 9 and Table III](https://arxiv.org/pdf/2511.10909#page=9) as the arithmetic model. For one K64 step let e be the sum of the unbiased UE8M0 exponents of a 32-value block and c the input FP32 accumulator. Align to the maximum of the exponent of c and the exponents of blocks with any nonzero product. Use −126 for zero or subnormal c. The [arithmetic tests](../../sm120/model/tests/test_mxfp4.py) exercise the block activity rule. It distinguishes a cancelled sum from disjoint nonzero operands.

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

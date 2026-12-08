# H64 attention phases

[phases.py](phases.py) describes FlashInfer revision
[4f3c43c, dual MG prefill](https://github.com/flashinfer-ai/flashinfer/blob/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh).
The modeled dispatch is DSV4, BF16 QK, UE8M0 footer scales, two head groups,
64-entry pages, runtime lengths, a sink, and ordinary output. The native
and remapped schedules use this same body. The persistent schedule uses
the [specified overlay and pass ordering](../../doc/andante-sm120/rtx5090.md#kv-panel-lifetime)
with the same math as a design assumption. Register residency, spills and
the machine instruction sequence of that variant still need a kernel build.

## Counting units

Each query has two 32-head passes. In one pass, four I/O warps feed eight
math warps. Each math warp covers eight KV entries in QK and eight output
dimensions per 64-wide chunk in XV. It executes both groups of 16 heads.
For local and compressed lengths \(a,b\), the pass runs
\(T=\lceil a/64\rceil+\lceil b/64\rceil\) panels. Here both lists
are nonempty, \(a\le128\) and \(b\le512\). Masked slots retain padded
matrix dimensions. Native prefill redirects their payload and footer
addresses to the zero row. Persistent I/O masks them before lookup.

The following counts apply to one panel of one pass.

| Work | Derivation | Warp operations |
| --- | --- | ---: |
| BF16 QK | 8 warps × 2 groups × (28 non-rotary + 4 rotary) | 512 |
| BF16 rotary XV | 8 warps × 2 groups × 4 K steps | 64 |
| FP8 XV | 8 warps × 2 groups × 7 chunks × 2 K steps | 224 |
| Local max and sum shuffles | 8 warps × 2 groups × 2 statistics × 2 heads per lane × 2 XOR steps | 128 |
| Weight scale atomic maxima | 8 warps × 2 groups × 7 chunks × 2 heads per lane | 224 |
| Direct B loads and permutations | 8 warps × 7 chunks × 2 K steps × (8 loads + 6 permutations) | 896 + 672 |

The [paired warp helpers](https://github.com/flashinfer-ai/flashinfer/blob/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/include/flashinfer/attention/sparse_mla_sm120/compute/warp_tiles.cuh)
share each B operand. The 28 common QK steps each read two packed halfwords
per lane, convert two E4M3 pairs to half, widen four halves, multiply
by the scale, and pack two BF16 pairs. This dequantizes \(64\times 448\)
values once. Each group still loads its own A matrix. The
[direct B helper](https://github.com/flashinfer-ai/flashinfer/blob/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/include/flashinfer/attention/sparse_mla_sm120/common/d2_load_b.cuh)
is also common to both groups. The rotary XV helper reads each 16-bit
value once for the pair. Its four K steps use separate accumulators for
each group.

The rotary QK gather issues eight 32-bit loads per lane in each math
warp. Four lanes share one half sector. Native rotary XV issues sixteen
16-bit loads per lane and eight lanes share one half sector. Each phase
therefore references 512 sectors per 64-entry panel with 256 distinct
sectors for distinct, aligned entries. The diagnostic counts use padded
geometry before any masking or aliasing. Actual reusable payload remains
separate. The persistent scenario skips the XV global reread.
The [indirect-load probe](probes/indirect.md) tests pointer readiness,
and the [operand pipeline probe](probes/pipe.md) tests conversion and
shared loads feeding paired HMMA instructions.

The model uses source-level operations. A scalar add, maximum, product
or fused update takes one FP32 slot. Each exp2, log2 or reciprocal takes
one SFU slot. Loads, stores, conversions, permutations and atomics take
issue slots. The footer and address calculation uses four integer
operations per entry for page and slot extraction and two scaled offsets.
The estimate omits most predicates, loop control, pointer updates, compiler
packing, optional mega rotations and retries on a contended atomic. It
charges a four-byte read and a four-byte write per atomic update. It
assumes nonzero denominators and executes the probability path for all
lanes in a partial panel. Counts for these operations are estimates.
Hardware counters or disassembly are needed to establish instruction totals.

Lines 512–528 rescale when either head of a lane pair changes its maximum.
Any active lane causes the warp to issue that branch under a divergent
execution model. All eight warps see the same maximum for each head.
For \(P\) grid panels the number of active group-panel pairs lies
between zero and \(2P\). Each contributes \(8(7\times 4+4+2)=272\) warp
multiplications. The default uses the upper endpoint. Passing an untimed
`rescale_groups` to the helper changes this work and its mean phase cost.
The default grid builder has no input logits. Neither endpoint bounds the
full execution time.

## Dependencies and service

* Lines 131–133 initialize the CTA once. Each of two Q copies ends in a
  math barrier inside `compute/q_stage.cuh`. Register preload and maximum
  initialization precede one more math barrier.
* Lines 159–242 stage indices ahead of use. I/O may start the first two
  native panels before any release. Reuse of slot \(i\bmod N\) requires
  the release of panel \(i-N\). The model uses the warm index latency
  and the greater of one bulk copy with wait and one warm footer load for
  the first available data. Aggregate traffic, outstanding sectors and
  shared bandwidth constrain the whole grid. A single warm copy does
  not characterize the completion distribution of 64 concurrent copies.
* Each panel requires both BulkReady and AddressReady. The late-reader
  wait overlaps an outstanding copy. The counted address handoff follows
  that wait. KvFree stalls only a producer needing the same slot.
  The grid counts both handoffs once and tracks bulk waits separately.
* Lines 464–563 separate local maxima, cross-warp reduction, weight
  maxima and normalization with four math barriers. Seven more publish
  FP8 weights, one per chunk. The first pack stands alone. Each of six
  middle intervals combines the previous XV with the next pack on the
  opposite parity. The final XV completes before reuse. Line 713 and
  the barrier inside `xv_rope_mma_mg` add two, for 13 per panel.
* Lines 730–855 reduce the deferred denominator across warps, normalize
  with the sink, stage BF16 output and store FP32 LSE. This costs two
  reduction barriers, two output staging barriers and one between groups.
  Persistent passes drain before the next pass. Rotary values remain in
  registers through FP8 XV, then use an 8 KiB shared write and read.
  Native XV instead reads published pointers and reloads rotary values.

Within a math interval, take the maximum of shared-front-end demand
(tensor grant cycles plus scalar issue cycles), individual pipeline
demands, shared bank service, scalar shared load issue and modeled
feedback chains. The QK non-rotary and rotary chains are independent.
The main chain has 28 dependent BF16 instructions. The XV chains have
two FP8 or four BF16 steps. Native rotary XV includes one warm load
latency on its chain. Math barriers delimit the intervals. The producer
also consumes grid issue and shared resources while overlapping math.

Bank service uses 32 four-byte banks. One D2 scalar load addresses eight
distinct words in four banks after broadcast. Each 128-byte submatrix of
an A load spans eight rows of four words. Strides of 912 and 80 bytes
cover all banks. A 128-byte stride repeats the same four banks eight
times. Scalar BF16 staging stores with 128 or 1024 byte row pitch also
span eight different words per active bank. For those patterns replace
ideal payload service with the corresponding bank rounds. Preserve the
original payload in grid statistics. These are address-derived scenarios.
Packed stores and matrix transaction decomposition need independent checks.

The two groups each execute seven pairs of signed shared atomic maxima
per warp. The word index is `112*g + 16*chunk + 8*half + (lane >> 2)`.
Each instruction covers eight contiguous banks with four updates per
bank. Atomic updates to the same word cannot use a broadcast. For these
full-warp contiguous groups let `D` denote lanes per word. Take the larger
of two bandwidth rounds for a read and a write, and `D` rounds for the
per-instruction bank conflict. The [independent atomic probe](probes/amax.md)
tests this envelope against packed and serialized alternatives. The weight
interval already includes the read and write payload. Charge only
`8 * 28 * (max(2, D) - 2)` extra rounds per panel. No extra payload enters
the shared traffic counter. This assumes the same mapping for persistent
attention. It does not describe arbitrary histograms, return-value atomics
or partially active warps.

The dependency estimate and grid service compete by maximum in the event
engine. Adding them would charge the same instructions twice. Grid totals
give a mean number of panels per pass. The helper interpolates neighboring
integer pass lengths and averages complete passes per resident CTA.
This loses per-wave imbalance and correlations between branch choices,
cache misses and warp arrival times. [Static tests](test_phases.py)
check matrix geometry, shared operands, bank indices, collectives,
rescale limits and hand-calculated slot schedules.

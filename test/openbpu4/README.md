# Cross-K acceptance on the RTX 5080

The integrated replay must run the legacy program and the cross-K program through
the same NutCore binary and instruction port. The cross-K program enters one CTA,
writes two distinct K=16 BF16 panel pairs into the scratchpad and uses D at column
zero for all launches. Its 48 warp stores cover the four nonoverlapping ranges.

For row `r`, column `c` and depth index `k`, the first A value is
`(128+r+2*k)/128`. The first B value is `(128+k+(c if k<2 else 0))/64`
with the sign reversed for `k=1`. The second A adds 8/128 and the second B
doubles the first B. The oracle sums the 16 products for each panel. These
dyadic products and their sums fit exactly in FP32. Each panel contributes
at every coordinate, and the negative term helps distinguish swapped columns.

1. Launch the first pair with a zero accumulator, then WAIT. Launch the second
   pair with bit 31 of the B operand set, then WAIT. Each of the 64 column reads
   and each dependent register copy must return the exact FP32 sum of both
   matrix products across all 32 lanes.
2. With that sum still in D, launch the second pair again with bit 31 clear.
   WAIT and check all 2,048 results and their dependent copies against the
   second product alone.
3. Require one request and retirement per custom instruction, successful status
   in all lanes, one backend completion per launch and a drained CTA at END.

The integrated command in the [host integration guide](../../integration/openbpu4/README.md)
runs both programs. The cross-K image, PC/event map and trace are under
`cross-k/` in that command's build directory.

## Two-command admission

The `queue` replay stages the same 48 lines as `cross-k`. It omits the wait
between the overwrite and accumulation. Both launch statuses must retire before
the first completion. WAIT must observe both completions before the first sum read.
The numerical checkpoints and dependent copies are identical to the waited run.

After checking the sum, the program issues three adjacent MMAs using the first
pair, the second pair with accumulation, and the second pair with overwrite.
The first two descriptors must occupy different records concurrently. The third
request must hold its operands throughout backpressure, including the oldest
record's completion edge. It must enter that record exactly once on the next
edge while the second record remains live. The three completions must identify
the records in admission order. WAIT then covers all three descriptors before
the program reads back the second product alone.

At the TMEM ports, check all eight tagged D write acknowledgements for each
of the 64 producer slices before its first corresponding C read handshake.
The checker resolves physical record reuse from admission and retirement,
and decodes C slices from the granted bank and word address. It requires at
least one younger C read in each pair while its producer still owns a record.

## Selectable D

The `d-base` program writes the first product into columns 4–67 and the second
into columns 448–511. These origins exercise four-column alignment and the last
legal 64-column tile. Check all 2,048 values in each after WAIT. Add the second
product to each destination in succession, wait and read both tiles in reverse
order. The low tile must hold the sum of the two products and the high tile
twice the second product. Every read also feeds a dependent register copy.

Require invalid status for an accumulation at D=8 (four of its columns have no
writer), overwrites at D=3 and 452, an A operand with reserved bit 25 set, and
reads at 3, 68, 447 and 512. Only the four legal launches may reach the backend.

## x16 TMEM windows

The `window` program stages 512 distinct raw words through sixteen SETs,
stores them at unaligned column 495, clears staging with an invalid load, and
reloads them with a single LD16. Compare every GET and dependent copy with
the input words. Compare the same 512 words and copies using sixteen scalar
reads. Each x16 transfer must use one backend request and exactly 16 beats.
The scalar comparison must use sixteen requests and 256 beats. A store status
can retire only after the backend's store completion handshake. Check that all
160 bank writes receive acknowledgements before that completion.

Check lane-selected GET indices, including mixed in-range and out-of-range
lanes. A load at 496 contains fifteen written columns and one unwritten
column at 511. Reject an incomplete store, nonuniform SET/LD16/ST16, an
out-of-range SET, and loads/stores at 497. Invalid loads clear the previous
snapshot. The succeeding CTA must see empty staging and unwritten TMEM,
including every column stored by its predecessor.

## Block-scaled MXFP4

The `mx` program writes two distinct signed E2M1 K64 panel pairs, then uses
ST16 to publish row-dependent A scales at column 325 and column-dependent B
scales at 331–332. Each operand has separate E8M0 scales for K=0–31 and
K=32–63. Check every stored scale word and require only two MMA admissions.
An uninitialized scale window, D overlapping the scales, a missing second B
scale column and a reserved encoding must each return invalid status.

Overwrite D at column 80 with the first scaled product, then accumulate the
second into the same D. Compare all 2,048 FP32 words and dependent register
copies after each WAIT with the [Vortex dot reference](../vortex_blackwell/reference.py).
Every final cell differs from its first-panel result.

## Scalar FMA in the attention epilogue

After priming the scalar multiplier with 2 × 3, execute FMADD.S(+0,3,0.5)
and FMADD.S(2,−0,0.5) on a full warp. Both must return 0.5 in every lane.
Repeat with alternating zero and nonzero first operands, expecting 0.5 and
6.5 in alternating lanes. Zero times infinity must still return canonical
NaN. Compare the dependent integer copy of each result. These cases exercise
the floating-point instructions used by the sparse-attention softmax.

## Asynchronous global panel copy

The DMA program loads three independent 3,072-byte BF16 panel pairs from global
memory into two 128-byte-aligned scratch buffers. Global panels are preloaded
through the testbench data-memory image. Submit COPY0 and wait, overlap COPY1
with MMA0, then overlap COPY2 with MMA1. Accumulate MMA2 from the reused low
buffer and check all 2,048 FP32 cells and their dependent copies against the sum
of the three products. At least one actual global response beat must transfer
during each of the first two dot issue intervals. Check the last operand read of
the low buffer against the first physical write that reuses it.

Back-to-back copies without a wait must hold the second descriptor until the
first completes. END must drain the final copy. The next CTA must see an idle
copy engine and invalid D. Three malformed copies test global alignment, local
alignment and the exclusive scratch end. Across the five accepted descriptors,
check every 64-byte external read request, every 64-bit response word, and every
128-byte scratch line address and payload.

## Four-warp CTA phases

The `barrier` program submits four full warps and checks the architectural
thread IDs 0–127 by adding the unchanged lane TID (0–31) to that warp's
THREAD_BASEID CSR (0, 32, 64 or 96). Check the base against its dispatched
CTA ordinal and physical warp ID. Each warp writes its own TID-dependent payload into staging
slot zero. Warp zero expects two transactions on barrier slot zero, delays, then
binds one COPY and one MMA. All warps ARRIVE once and poll TEST until the phase
changes. The checker correlates every TEST status with the actual request edge,
the fourth arrival, the copy's last physical write and the MMA completion event.
All three consumer warps must observe a pending phase before progress.

After the phase change each warp checks its private staging values, then reads
all 2,048 BF16-product FP32 outputs and their dependent copies. Only the producer
loads a new TMEM register window. A second four-arrival phase precedes each
warp's final staging GET so that the producer sees the loaded D column and all
three consumers still see their own staged words. After CTA release, a fresh
single-warp CTA checks phase zero, empty staging and an unwritten D tile.

## Scalar attention operations

The full-core `attention-arithmetic` program issues FMIN.S, FMAX.S and FSUB.S on
all lanes, then checks the dependent integer copy of each result. Cases include
a negative-infinity reduction seed, NaNs in either operand, both signed zero
orders, swapped exponents from a real attention logit, and exact cancellation
under RNE and RDN. The directed stall probe uses the FP32 close path generated
inside the pinned NutCore. Run on the RTX 5080 after integrated generation:

```sh
iverilog -g2012 -s tb_close_path_stall -o /tmp/ob4-close.vvp \
  test/openbpu4/tb_close_path_stall.sv build/openbpu4/integrated/generated/NutCore.v
vvp /tmp/ob4-close.vvp
```

# From cached-prefill inputs to kernel work

[software.py](software.py) builds grid and grid-phase nodes from the
[shared fixture](../../experiments/level1-rtx5090/shared-baseline/batch.py).
[Prepared.run](../../experiments/level1-rtx5090/shared-baseline/prep.py)
starts with hidden states, trained-shape matrices and a resident history. Model
setup, generating random inputs, historical packing, model loading, allocation
and oracle evaluation lie outside the operator. A stream edge orders each grid
after its predecessor. A fused phase waits on its predecessor within the same
launch. This approximation exposes the full launch cost of each distinct
kernel. Programmatic dependent launch may hide some of that cost in practice.

The pinned FlashInfer source is
[4f3c43c](https://github.com/flashinfer-ai/flashinfer/tree/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee).
The model assumes uniform cached chunks aligned to four raw tokens, positive
cached and appended lengths, one compressed key per four tokens, 64 heads,
128 index dimensions, 512 attention dimensions, a 128-token sliding window,
Top-512 and 64 tokens per page. B0 and B1 use the prefill path. The automatic
[planner](https://github.com/flashinfer-ai/flashinfer/blob/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/flashinfer/mla/_sparse_mla_sm120/_policy.py)
can choose split-K decode at 64 total queries or fewer. The automatic small
grid case is unsupported. Andante invokes the prefill entry directly for each
slice, including a short final slice.

## Preparation

For batch \(B\), rows per request \(Q\) and final raw length \(L\), set
\(T=BQ\). Each matrix below has shape \((M,K)\times(K,N)\).
The same GEMMs and elementwise transformations precede every architecture.

| Operation | M | K | N | Output |
| --- | ---: | ---: | ---: | --- |
| Query latent | T | 4096 | 1024 | BF16 |
| Query expansion | T | 1024 | 32768 | BF16 |
| Local KV | T | 4096 | 512 | BF16 |
| Index query | T | 1024 | 8192 | BF16 |
| Query Hadamard | 64T | 128 | 128 | BF16 |
| Head weights | T | 4096 | 64 | BF16 before scaling and conversion |
| KV compression | T | 4096 | 2048 | FP32 |
| Index compression | T | 4096 | 512 | FP32 |
| Key Hadamard | T/4 | 128 | 128 | BF16 |

For CTA tile \((m,n)\), let \(u=\lceil M/m\rceil\),
\(v=\lceil N/n\rceil\). The padded BF16 instruction count in
m16n8k16 equivalents is \(uvmnK/2048\). A and B request
\(2(MKv+KNu)\) bytes before cache reuse. C occupies
\(C_b=MN\cdot\mathrm{sizeof}(C)\) bytes. Shared traffic counts a fill and
a read of each staged operand. Actual register-fragment reloads may be higher.

The static path assumes one grid per GEMM, 32-wide K stages, double buffering,
128 or 256 threads, and one accumulator register per output cell divided among
threads plus 32 temporary registers each. The declared tiles are analytical
scenarios. A cuBLAS heuristic can choose a different tile, instruction, K
partition, or multiple launches for the same logical multiplication.

For an implementation-driven prediction use the following command on an E1
Nsight Systems export for a **single** full graph. Keep its output in the
local experiment directory.

```sh
python3 extract_grids.py "$RUN/input.sqlite.gz" "$RUN/gemm.json"
```

[The extractor](extract_grids.py) projects only kernel identities, grid and
block dimensions, register, shared and local memory metadata in database row
order. It does not query timestamps, intervals or durations. The generated
object goes in the workload's `gemm` field. The importer checks the launch
order, nine complete matrix shapes, the layer-normalization grid as a row
anchor, CUTLASS layout and tile encoding, grid coverage and resource fields.
It rejects unknown fields, unrecognized images, spills and multi-grid
Hadamard decompositions. Its row-order contract requires an ordered
single-stream export. A reordered or concurrent profile needs a distinct
extractor and validation.

For recognized CUTLASS kernels the symbol lists the contiguous output width
first. Translate that tile to \((n,m)\). The spatial CTA count is
\(g_xg_y=uv\) including grid swizzling. The number of K partitions is
\(z=g_z\). The grid has \(uvz\) CTAs with the same total multiply work.
An explicit cuBLASLt reduction adds a workspace store and read of \(zC_b\)
bytes each and \((z-1)MN\) additions, followed by one final C write. Without
a separate reducer, a multi-slice grid assumes chained output updates,
\(zC_b\) writes and \((z-1)C_b\) reads. The accumulation workspace precision,
edge padding within K partitions and serial handoff protocol need independent
verification. This input changes grid work and occupancy only. The predictor
does not open a profiler database.

RMS normalization and rotary transforms follow each projected row's width and
head count. Both compressors pool eight value/gate pairs per feature with
stride four, using four cached predecessors for the first pool. Two Hadamard
transforms precede packing. Each packed index vector contributes 64 E2M1 bytes
and four UE8M0 bytes. The shared preparation appends \(T\) local and \(T/4\)
compressed KV slots of 584 bytes each. Andante writes the packed key planes to
the per-request group layout and assumes the historical keys already use that
layout. Counts for elementwise, reduction, conversion and address operations
are source-level lane operations grouped into warps. They omit compiler-specific
fusion, predicated instructions, bank conflicts and spill service unless a
supported launch explicitly rules out spills.

## Index and selection

The [Python entry](https://github.com/flashinfer-ai/flashinfer/blob/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/flashinfer/experimental/sm120_dsa_indexer/_api.py),
[host binding](https://github.com/flashinfer-ai/flashinfer/blob/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/flashinfer/experimental/sm120_dsa_indexer/csrc/binding.cu)
and [device code](https://github.com/flashinfer-ai/flashinfer/blob/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/flashinfer/experimental/sm120_dsa_indexer/csrc/sm120_dsa_indexer.cuh)
define the following dispatch.

* Global row \(r=bQ+j\) sees \(v_r=\lfloor(L-Q+j+1)/4\rfloor\) keys
  starting at \(s=bL/4\). The H64 block shares a key stream between two
  consecutive queries. Its full scan covers
  \(t=\lceil((s\bmod128)+\max(v_r,v_{r+1}))/128\rceil\) aligned tiles.
  Both rows execute all padded lanes before masking. A score needs
  \(64\cdot128\) MACs. Each 128-key, two-query tile issues
  \(8\cdot2\cdot8\cdot2=256\) m16n8k64 warp MMAs. Each score accounts for
  64 ReLUs, 32 multiplies, 32 FMAs, 32 lane-local additions and eight
  shuffle-add lane operations. The four-lane reduction and K64 issue
  compete for warp issue. The longest CTA supplies a separate issue floor.
* The row-setup grid has 256 threads per CTA. Classes cover up to 16384,
  32768 and 49152 keys per row. The longest row determines a pair's class.
  Explicit offsets launch all classes through the shape bound. Empty
  classes read the class mask and return. H64 resident CTAs visit pairs in
  reverse order, striding by grid size. The score rows occupy four scratch
  slots in the first class and two in later classes. The ordinary selector
  accounts for a histogram sweep and a bitmap/list sweep, adding a 512-key
  two-digit floor sample for rows with at least 4096 keys. Rows with at most
  512 keys publish all valid IDs directly. This is an ordinary-path estimate.
  Crowded bins, repeated narrowing, cut-list length, ties and atomic conflicts
  require additional untimed information. The [selector recurrence](selection.py) models each CTA's scratch slots.
  Pair \(i\) starts scoring after both the preceding score block and the last
  consumers of slot \(i\bmod S\) finish. Three warp claimers take rows in
  producer order. Eight math warps can take remaining claims after the last
  score block. For each sweep a warp has 32 values per lane in flight,
  giving \(\lceil v_r/1024\rceil\) load steps. Each step charges a warm L2
  trip and a single partition's classification and mask instructions.
  A full step references eight half sectors per active lane across eight
  vector instructions. The two sweeps have different scalar cleanups.
  The sample stride is at least eight words, so all 512 sample words use
  distinct sectors. For each pass the load floor is the greater of its
  warm round trips and its unique sectors times warm latency divided by
  the SM credit count. This optimistic scenario allows complementary
  halves to merge. [Sector contrasts](probes/sector.md) test that scenario
  separately from the alternative that forwards all warp requests. The
  bitmap scan switches to lane chunks at 8192 visible keys
  (16 times Top-K). Report the sum of slot waits separately from the
  longest CTA. The latter constrains the enclosing grid. This recurrence
  approximates preclaimed work and does not resolve memory requests inside
  a warp.
* Longer histories use chunks of at most 4096 rows. Short pairs still use
  their resident class. SAMPLE visits
  \(a=\min(t,64,\max(\min(32,\max(8,\lfloor t/8\rfloor)),\lceil t/16\rceil))\)
  tiles. Each gathers eight 16-key boxes at relative offsets
  \(16\lfloor it/a\rfloor\) for \(0\le i<8a\). Q is reloaded for each
  work piece. SCAN partitions the remaining full-tile prefix across SMs,
  reloading Q on a split pair. The two-query buffer has two stages and the
  K buffer five. Threshold and finalize phases run after grid barriers when
  chunk rows fit the SM count, otherwise in their own launches. Each
  threshold and ordinary finalizer has four dependent 8-bit radix passes.
  The critical path includes the 256-bin stride-eight reader, warp prefix,
  owner comparisons, barriers and final bitmap scans. It omits data-specific
  shared atomic serialization. A fused grid keeps 384 threads per CTA.
  Standalone row CTAs use 1024 threads. Their final prefix CTA has its
  own dependency path. A fused grid gives the prefix to the last block
  after its own rows and one barrier. For each chunk of as many two-row
  blocks as CTA threads, charge a warp scan, a scan of warp totals and
  four barriers. A wave uses the maximum over its actual CTA indices.
  Uniform grid totals still approximate wave-level traffic and issue.

  Vector ingress is limited by both rounds of vector instructions and
  the SM sector window. Threshold reads one array and finalization reads
  two. Each threshold thread updates the shared valid count once. Four
  radix passes read every key. For a nonempty selected order statistic,
  the first pass updates all N keys and each later pass updates at least
  one. Charge a logical read and write per update at the lower count
  N + 3 and report the threshold upper count 4N. Repeated updates to one
  word and simultaneous updates to different words in one bank can have
  different service. The [atomic probe](probes/histogram.cu) checks that
  distinction. Actual prefix survival and bank occupancy remain unknown.
* The ordinary static scenario assumes the threshold hits its target
  \(\min(2K,\lfloor\sqrt{8192K}\rfloor)=1024\) candidates, no boundary
  tie and an empty fallback queue. This is a hypothesis about work, never a
  claim about any seed. Supply untimed `candidates` overrides indexed by
  global row and `fallback` passes for an input-dependent estimate.
  Counts outside [512,8192] require a flagged row. A listed row without a
  count models a forced infinite threshold and zero initial candidates.
  The ordinary finalizer selects four 8-bit digits, then orders selected IDs
  by bitmap prefix if it fits or a 512-element sorting network otherwise.
* EXACT always launches. An empty queue exits before setup. Each flagged row
  replays three 11/11/10-bit score digits and collection. When tied IDs would
  overflow capacity, three more ID digits precede collection. Only the
  flagged query performs MMA, while the two-query TMA box is still loaded.
  All seven barriers remain even when ID work is skipped. The binding's
  split search uses its 3% tie-break on waves per split, independent of
  predicted durations. The model charges histogram sweeps and finalization
  with 512 collected candidates. Extra cutoff ties retained in a four-pass
  collection, data-dependent histogram atomics and a second ordinary ID
  radix selection remain unresolved.
  At the end of each active histogram pass, the last split for a row
  reads 2,048 bins. Its 256 math threads each read eight consecutive
  words in reverse order. Across the warp each scalar instruction touches
  32 sectors. The group issues 2,048 sector references to 256 distinct
  sectors. The prefix depends on the full group. With warm latency L
  and local sector concurrency M, use `L * max(1, 256/M)` on the elected
  SM. Other splits cannot lend it credits. Keep the alternative with
  2,048 in the numerator as a diagnostic. Both assume the same concurrency
  for regular and strided requests. The [reader probe](probes/prefix_load.md)
  tests that assumption independently. The grid traffic ledger retains
  the optimistic distinct payload. The owner delay replaces one warm
  trip in the serial fence and ticket chain. It is charged once per active
  digit assuming that owners from different rows can overlap. Collection
  and skipped ID digits do not perform a histogram read.
* P1 consumes the dedicated producer's dense valid FP32 prefix for each row
  with stride \(L/4\) values. It follows the
  [E2 read control](../../experiments/level1-rtx5090/e2-selection/indexer.patch)
  and omits native QK and reduction. P2 and P3 bypass software selection.

Resource counts for the H64 score grids use the compiler attributes collected
by [E2](../../experiments/level1-rtx5090/e2-selection/indexer.patch) for the
stock role. H64 launches use 384 threads. Resident uses 168 registers and
88688 shared bytes. SAMPLE and SCAN use 168 registers and 72304 bytes. EXACT
uses 110 registers and 72304 bytes. Each fits one CTA per SM. The threshold
and finalizer use the native development build's 39 and 64 registers per
thread for their 1024-thread grids. The row classifier uses 26 registers
and 1024 shared bytes. The count and mapping kernels use 13 and 34
registers respectively. Other compiler builds can differ. These attributes
do not encode runtime service rates.

## Count, mapping and sparse attention

B0 counts nonnegative IDs then maps the fixed-width lists. B1 maps the IDs
and writes \(\min(v_r,512)\) in one grid, valid under the selector's dense
prefix contract. Persistent mode counts after acquiring globally published
IDs. Remap mode adds a row-order producer and an indirection in the mapper and
consumer. Every output retains its original global row address.

The [dual MG kernel](https://github.com/flashinfer-ai/flashinfer/blob/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh)
uses two 32-head passes per row. The two cache sections are rounded to
64-token panels separately. Per pass and panel, BF16 QK uses
\(32\cdot64\cdot512/2048\) warp instructions. Weighted values use
\(32\cdot64\cdot448/4096\) FP8 and \(32\cdot64\cdot64/2048\) BF16
instructions. Charge scale conversion, running maxima, exponential and
denominator work, weight quantization, sink normalization and stores.
Native passes request each valid KV payload and footer plus a second
128-byte rotary read for XV. The [persistent schedule](../../doc/andante-sm120/rtx5090.md#kv-panel-lifetime)
retains rotary data locally. It keeps a CTA for the whole tile with one or
two panels and rounded submission space. The native kernel has two panels,
97936 shared bytes and one CTA per 32-head pass. The modeled output boundary
includes BF16 values and FP32 base-two LSE.

For random locality the expected distinct compressed slots in a request
update as \(U'=U+(v_r-U)\min(v_r,512)/v_r\), assuming independent uniform
subsets per row. Linear locality selects the last visible keys. Untimed
`addresses` overrides both with physical compressed slots in the correct
per-request pool, excluding padding. The [physical gather model](gather.md)
retains sector identities across waves, including the separate footer.
Physically linear fixture pages preserve the logical winners. The static
trailing-key hypothesis represents a different input and cannot validate
that permutation.
The [phase model](phases.md) charges padded arithmetic and reads of the
shared zero row in masked slots of short native panels. These
predictions do not certify IDs, page translation, numerical agreement,
compiler schedules or measured kernel latency.

### Rotation transactions and spill addresses

In the [preparation source](../../experiments/level1-rtx5090/shared-baseline/prep.py)
adjacent partners share an angle. A 128-element CTA issues two scalar angle
loads per warp, each covering sixteen FP32 words. The 512-element layout
packs four elements per lane and issues four scalar angle loads per warp,
each covering 32 words. Count distinct sectors within each instruction.
Repeated instructions remain separate requests to the hierarchy. The
model does not grant an L1 hit for repeatedly accessed gains or angles.
[The independent layout check](rotation_check.py) reads matching
`_normalize_rotate-*.ttgir` and `.sass` files named by compilation hash.
Use `cuobjdump -sass` on the corresponding Triton cubins. A compiler
change in vectorization or load selection requires a new check.

P1 writes a sector-rounded FP32 causal prefix at each row's fixed pitch.
The software reader consumes valid entries only. The fully associative
cache numbers sampled sectors first within each row. This preserves the
sector set intersection with full scans and EXACT on that row. It
approximates the order of evictions within an individual row. Both the
start of the row and the 16-entry sample boxes are sector aligned.

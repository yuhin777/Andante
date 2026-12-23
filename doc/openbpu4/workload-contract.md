# OpenBPU4 V2 attention build

The [selected workloads](../workloads.md) define the arithmetic. The
[E6 protocol](folded/experiments.md) distinguishes two-request diagnostics
from independent request streams. Both arms use `ATTENTION_ONLY=1` with
four physical warp contexts. The wider eight-warp configuration exercises
the generic ISA in directed tests.

Use two cores, eight lanes per warp, one CTA per core, `DOT_P=2`, 32 KiB
instruction memory, 64 KiB each of SMEM and TMEM per core, and 128 KiB
shared L2. Enable K32, Direct Fetch and Vector together and enable Folded only for Andante. Link one identical Main section
across the consumer images within a case and schedule. Keep both kernels
on the same instruction, memory and timing interfaces.

Use [one synchronous L2 directory](rtl_specs/cache/openbpu4_l2_cache.md#tag-port-and-installation) in both arms. In Andante, native FP4 and the [scorer](folded/proposal.md#digital-sram-cim-fp4-scorer) share K64. The [Top-K selector](folded/proposal.md#digital-sram-cim-top-k-selector) exports the same ordered IDs. The access schedule can change completion times without changing the operand or output formats.

## Work and coverage

For suffix row r of R, let n = L − R + r + 1. H is the number of D128
index heads. The attention head count is separate. The paired fixtures below use two
independent requests with R=4. No shortened list, supplied winner or
precomputed physical address replaces charged work.

| E6 case | H, bound, k | Main execution |
| --- | --- | --- |
| CSA 24 Ki | 64, floor(n/4), 512 | First 16 heads, or 32 for the cohort handoff. Two M8 batches share each gather |
| CSA 88 Ki | 64, floor(n/4), 512 | All 64 heads in four cohorts. Retain the tiled selector, 128 KiB score stride and 32 MiB request arenas |
| dots3 14 Ki | 64, n, 2,048 | First eight of 128 heads. Tiled selection and a full 8 KiB ID list per row |

Use all index heads on partial Main runs. Only a complete head set qualifies
for completed rows. The [CSA build](../../openbpu4/kernels/csa/assemble.sh)
offers reference, exp8, map, overlap and combined schedules. The
[dots3 build](../../openbpu4/kernels/dots3/assemble.sh)
uses its own reference schedule.

The [E6 stream drivers](../../experiments/level3-rtl/e12-kernel-performance/stream/)
and [E8 board fixtures](../../experiments/level3-rtl/e14-fpga/stream/)
exercise seven prepared-input profiles. Each request keeps R=4 and
all Indexer heads. Report the actual number of active Main heads separately.
A partial-head replay covers only those outputs. The fixtures start after
projection and input preparation. Use the family-specific arithmetic for
[FP8](../../experiments/level3-rtl/e12-kernel-performance/stream/fp8/) and
[BF16](../../experiments/level3-rtl/e12-kernel-performance/stream/token/).

| Profile | Index H | Full Main heads | k | Valid prefix V | Consumer |
| --- | ---: | ---: | ---: | --- | --- |
| DeepSeek CSA | 64 | 64 | 512 | `min(prepared entries, floor(n/4))` | Separate local and compressed pools, one vector per selected ID, sink and LSE |
| GLM | 32 | 64 | 512 | `floor(n/4)` | Expand each group to four tokens. Append `n mod 4` tail tokens even at V=0. Use FP8 latent KV |
| ERNIE | 64 | 64 | 2,048 | `max(0,n−128)` | Append the last `min(128,n)` tokens once, include the sink and use BF16 attention |
| Kimi | 32 | 96 | 2,048 | `n` | Include the current token among candidates. Share one list across all BF16 attention heads |
| Mistral | 32 | 64 | 2,048 | `n` | Full-index layer with FP8 latent KV |
| dots3 | 64 | 128 | 2,048 | `n` | Non-sliding layer with BF16 latent KV |
| A.X-K2 | 64 | 64 | 2,048 | `n` | Full token list with FP8 latent KV |

Do not hardwire one head count, k, page permutation, input range or tile
count into the shared scorer. Preserve the [Folded interface](folded/supported_instructions.md)
including one to 1,024 rows, odd last tiles and zero bounds. A live V can
reach 131,072 for k=512 or 524,288 for k=2,048. Preserve partial groups and
aligned, padded storage. The paired CSA and dots3 diagnostics consume complete tiles.
A wider domain with partial tiles must skip invalid visits before mapping,
zero invalid masses and bind only actual transfer bytes as specified in
[CSA](csa.md). Full-tile instructions alone cannot establish this behavior.

## Minimum program interface

The following is the instruction set required by the current source
families, including cold branches, compiler expansion and alternative
schedules. A hardware build can implement a superset. Refer to the
[base encodings](supported_instructions.md) and [V2 extensions](isa.md)
for operand fields, failure modes, alignment and status.

| Resource | Minimum operations and dependencies |
| --- | --- |
| Control | START_WARP, END_WARP, LANE_ID, CSR reads of mhartid and THREAD_BASEID, CSR writes of SIMTMASK, JAL, JALR, BEQ, BNE, BLT, BGE, BLTU, BGEU. Keep illegal-word traps on failure branches |
| Integer | LUI, AUIPC, ADD, ADDI, ADDIW, SUB, SUBW, AND, ANDI, OR, XOR, XORI, SLTU, SLTIU, SLL, SLLI, SLLW, SRLI, SRLIW, SRLW, SRAIW. Keep RV64 sign extension on W operations |
| Exchange | SHFL.UP, SHFL.BFLY and SHFL.IDX on low words. Selection and bounds checks need lane exchange, masked stores and first-active-lane control |
| Memory | LW, LWU, LD, SW, SD, FLW, FSW. Check every active address before issue. Preserve aligned row fragments, per-lane masks, split responses and store visibility |
| Scalar FP32 | FADD, FSUB, FMUL, FDIV, FMADD, FMIN, FMAX, FSGNJN, FSGNJX, FCVT.W.S, FCVT.S.W, FMV.X.W, FMV.W.X. Explicit RNE and dynamic rounding with reset frm=RNE. No selected kernel changes frm |
| Tensor and Window | MMA, MMA_COMMIT, WAIT_MMA, READ, LD16 and ST16. Distinguish record admission, output acknowledgement and actual RF writeback |
| Transfer and synchronization | TMA_DESC, TMA_ISSUE_1D, WAIT_TMA, BAR_INIT, ARRIVE_EXPECT_TX, PHASE_TEST, PHASE_WAIT, FENCE.ASYNC.SMEM and FENCE.GMEM |
| Vector | MULMAX, PACK modes 0 and 1, UPDATE modes 0 and 1. Two tagged sigma slots and independent scalar and Vector flag accrual |
| Andante only | AIDX_TRY_SUBMIT with uniform full-mask operands. Hold the descriptor through the response, retry BUSY, fail the join on a missing ordinal |

### Register and issue ownership

- Keep x0 as zero, writable x1–x31 and all f0–f31 in every active lane.
  RV64 pointers start at 4 GiB in DDR. MMA fields reach bit 50 and Vector
  parameters use bits 63–32. A narrower X path would require a new encoding
  and memory ABI. The consumer needs two X sources and FMADD needs three
  F sources, including the addend. Window accesses to f0–f15 overlap
  scalar work on other registers. In the [producer](../../openbpu4/kernels/common/producer.S)
  f16–f19 hold reduction chains, f20–f27 weights and f31 zero.
  [dots3](../../openbpu4/kernels/dots3/main.S)
  saves the row as raw f31 bits across integer selection.
- Keep one PC per warp. Use uniform control, compute lane predicates as
  data and restore the mask after [Top-k compaction](../../openbpu4/kernels/common/topk.S).
  Preserve inactive lanes and the issuing instruction's mask through
  writeback. No dynamic divergence stack or out-of-order instruction
  scheduler is required. Keep operand and destination interlocks for
  variable-latency LSU, FP, Window and command operations. An available
  command slot or a pending write does not imply a readable result.
- Scan starts one warp with x0. Standalone Main uses two. Native and mixed
  each start three with a full-mask constant load followed by START_WARP.
  Native warp 0 coordinates two scoring helpers. Warp 2 exits after
  reduction and warp 1 becomes the Main issuer. In mixed mode warp 2
  submits the next request while warps 0 and 1 consume the joined list.
  A one-owner scan can express the algorithm but removes overlap and
  invalidates the two-helper Native baseline.
- Three active contexts fit a 128-entry file per lane with a two-bit
  physical warp index and five-bit register index. Retain three-bit external transaction tags.
  Only IDs 0–3 may access physical storage. The paired Router accepts
  those same ports. All eight response-ready bits must be high, including
  during pause. Revisit its cursors and held responses before enabling
  additional contexts or output backpressure. Reject a nonuniform or
  oversized initial START after its source becomes readable. The separate
  historical four-helper experiment needs five contexts and uses the
  generic build. The selected paired kernels and two-helper matrix never
  require it.

### Constant integer products

The paired profile omits scalar integer multiply and divide. Apply the same expansion
to both arms of a comparison and reassemble all images from one revision.
The constants below describe storage layouts or software ownership.
Input IDs, page numbers, row ordinals and helper IDs remain runtime values.

| Use | RV64 computation |
| --- | --- |
| Native key group and query offset | Advance four physical groups by (4096 + 256) bytes per block. Scale the row by (4096 + 512) for 64 heads or (2048 + 256) for 32. Preserve the query byte credit |
| Native helper ownership | Multiply the helper ID by 8, 4 or 2 with a shift for one, two or four helpers. The single-warp code bypasses the helper entry |
| CSA physical map | After both required bounds checks, multiply the physical page by (32768 + 4096 + 512). For in-page token i, use (i + 8i) × 64 for the payload and 36864 + 8i for the scale |
| CSA scratch and phase | Select group 2b + b for batch b. Convert the low group bit to an all-zero or all-one mask, AND with 12 and add 3 for done slot 3 or 15 |
| dots3 map | Scale each physical record by (1024 + 128) after lookup. Query rows use (131072 + 16384) and output rows use 131072 |

All additions and shifts preserve the low 64 bits. Keep the original map
loads, status checks, per-lane masks and tile visits. A changed layout
requires checking the stride expansions again. Charge the additional
instructions and the resulting execution time in both arms.

### Numerical boundaries

1. Keep the [ordered index calculation](sparse-attention.md#bit-and-list-contract).
   Each MXFP4 dot executes two dependent grouped K64 operations with
   FP32 feedback. Preserve the four signed weighted-ReLU chains, the
   odd multiply before the even fused operation and the final pairwise
   reduction. Check live nonfinite inputs and results before masking
   with a maximum. Normalize signed rank zero, break cutoff ties by
   larger ID, emit valid IDs ascending and pad to k with signed −1.
   ID zero is valid. Even an all-qualifying row needs numerical checks.
2. Use binary32 RNE with gradual underflow. Preserve each fused and
   separately rounded step in the [scalar code](../../openbpu4/kernels/common/scalar.inc).
   Keep flag OR, FS state, active masks, signed zero, NaN behavior and
   IEEE conversions. FMV transfers raw low words, FMV.X.W sign extends,
   and the load or store width for FLW and FSW is four bytes.
3. [CSA QK and PV](csa.md#ordered-arithmetic) visit 128 local then 512
   compressed entries in the selected cases. Preserve the ordered K16
   BF16 QK feedback, per-token UE8M0 scaling, online FP32 maximum floor,
   exponential and denominator order. Ordinary PV uses adjusted masses,
   E4M3 weights and two K32 feedback steps on unscaled values. Rotary
   PV uses BF16 packing and four K16 updates. Keep the denominator-only
   sink once, the all-underflow case, BF16 outputs and FP32 base-2 LSE.
   Preserve the documented limits on exceptional footers and test them
   separately before extending numerical qualification.
4. [dots3](../../experiments/level3-rtl/e12-kernel-performance/dots3/README.md)
   processes 32 tokens per tile. Use 36 ordered BF16 K16 QK updates,
   scaling by 1/√192, FP32 masses for the denominator and rounded BF16
   masses for PV. Begin PV from +0, apply two K16 steps, round the old
   numerator scaling and addition separately, multiply by the reciprocal
   and narrow. No sink, local window or LSE belongs in this case.

### Data movement, order and visibility

- Native produces scores, joins both helpers, performs exact resident
  Top-512 or tiled Top-512/2,048 selection, then fences the local list.
  In dots3 move the overlapping list from offset 0xe000 to 0xd800
  in ascending address order. Folded writes the full list to DDR and
  Main reloads it after a successful launch join. Keep disjoint request
  arenas, cache-cold launch behavior, every preload, output and guard.
  Core c indexes rows 2c and 2c+1 in each R=4 Folded scan. Native and
  Main own c and c+2. A local fence cannot publish to another core.
- Retain a 128-byte descriptor at SMEM offset 0xff80. Payload, page
  tables, scale footers and row metadata remain caller-owned through
  their last readers. CSA uses distinct pools, 37,376-byte pages,
  576-byte payloads and eight-byte footers. Its two bound TMA copies per
  visit cover 384 and 128 bytes. LSU supplies the remaining 64 bytes
  and the footer. dots3 loads full 1,152-byte BF16 records through
  nine-line TMA copies. Preserve unbound query and ID transfers too.
- Native needs M8N16K64 with scale windows in TMEM. Main needs M8N16K16
  and M8N32K16 BF16 plus M8N32K32 E4M3, clear and accumulate, SMEM
  and TMEM A, direct B layouts 1, 2, 4, 5 and pitches 5 and 9.
  Preserve four TMEM groups, source validity and per-slice hazards
  through final acknowledgements. Software owns disjoint live regions
  and reuse order. Check conflicts again at grant under backpressure.
- Preserve all 16 phase slots. The producer uses 0–2, 4–7 and 12. Main
  uses 8 for tile readiness, 9 and 10 for QK, 11 and 13 for packed
  operands, 3 and 15 for PV, and 14 for transfer bytes. In the
  [split schedules](../../experiments/level3-rtl/e12-kernel-performance/diagnostics.md#experimental-csa-schedules)
  warp 1 computes the second softmax and warp 0 issues PV0. Slot 8 flips
  three times per tile. Preserve startup polling on 12, old-parity
  observations, byte credits, commit snapshots and wake-before-response.
  Never replace waits with a fixed number of clocks.
- Preserve rejection before allocation, first-error priority, same-edge
  suppression of visible side effects and drain of accepted bus work.
  Retain B acknowledgements from both cores and independent AW/W ownership.
  A stall, kill or timeout cannot publish partial output. Keep external
  service identical in absolute time across frequencies.

## Hardware decisions and verification

| Decision | Reason and gate |
| --- | --- |
| Use a 128-entry X file and a 128-entry F file per lane | Four addressable contexts cover three live warps. Check the first illegal launch, external return tags, reset, closing and repeated CTA allocation before reuse |
| Store the low 32 F bits and regenerate the high all-ones box | Only single-precision writes from FP, FLW and LD16 are live. Reject double load, store, arithmetic and conversion including FCVT.S.D. Assert the box on every enabled F write. Raw transport must preserve all low bits |
| Remove the integer divider, all scalar integer products, RV64 A and standard FENCE operations | All linked products have constant strides or counts. Request ownership and ordered publication use the custom fences and joins. Reject removed opcodes with no side effects. Preserve the scalar floating-point divider |
| Defer further narrowing | Optional shuffle forms, FP16, unused direct layouts, arbitrary rounding controls and unused TMA modes need separate cost and encoding checks. Keep FP exceptions and signed data. A single trace cannot justify removing a selector, hazard or barrier |
| Classify LSU routes in parallel | An admitted vector has one legal aperture for every active lane. A mixed or malformed vector cannot issue even if its speculative route differs. Keep the first failing lane, address and fault priority. Inactive lanes and an empty mask must follow the architectural rules. |
| Preserve first-use interlocks and separate X and F arbitration | Software cannot predict asynchronous completion under backpressure. Test simultaneous wake, reply, WB denial and cancellation, plus a divide or masked store crossing a warp switch |

The [kernel inventory](../../openbpu4/test/kernel/kernel_contract.py)
accepts a linked directory, `programs.tgz` or a complete evidence folder.
It checks every aligned nonzero word against the source-family instruction
list, distinguishes immediates from register operands and includes implicit
Window use. Zero words include linker fill and intentional fault traps.
It checks the immediate before each START, identical linked Main images
and Folded binding. Trace mode also checks full-run warp instruction totals,
named PC markers and any available core-0 schedule samples. The optional
samples cover only part of Main. The built-in list is stricter than the
hardware. Review any new encoding before admitting it. The C3 inventory
rejects integer MUL. Use the inventory from the corresponding earlier
revision when reading pre-C3 trace archives.

```sh
python3 -B openbpu4/test/kernel/kernel_contract.py "$linked"
python3 -B openbpu4/test/kernel/kernel_contract.py --trace "$evidence"
```

Repeat after changes to assembly, compiler, profile, operation ownership
or launch shape. Pair the inventory with the linked issuer checks and
RTL replay against the independent oracle. It cannot prove dynamic
register contents, branch targets, initialization or hardware correctness.
Check candidate workload sizes, coverage and hashes separately. Retain
the [ranking and sink witnesses](../workloads.md#numerical-checks),
V=0, k−1, k and k+1, all ties, last legal spans, rejection paths, delayed
completion and cross-core publication. Reprice storage, transfer width,
ports and activity for the selected build before using its physical results.

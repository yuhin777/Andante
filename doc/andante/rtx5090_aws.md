# Andante on RTX 5090 with warp specialization (A-WS)

Can the next query use Tensor Core slots that sparse attention leaves idle?
A-WS keeps the native FP4, FP8 and BF16 paths. Four index warps in a persistent
CTA score row `i+1` while the other warps consume the confirmed winners of row
`i`. A separate operand path feeds the same Tensor Cores. A fixed epilogue,
an exact selector and a paged gather engine handle the work between the two
sets of warps.

**Decision to test.** Start with one active scan per SM and one row per scan.
This bounds winner state even for 2,048 token IDs. The cost is little Key
reuse within an SM. Measure whether shared prefix reads across SMs and
available tensor issue slots compensate for it. A busy tensor pipeline or
poor prefix sharing can make the dedicated [cluster indexer](proposal.md)
preferable.

This is a Level 2 hardware proposal. The [RTX 5090 model](../../model/rtx5090/README.md)
supplies the baseline. A stock board can run the software controls. The
operand bypass, result tap, selection SRAM, gather engine and memory policies
below require new hardware. The Vortex instruction set and the existing
[experiment definitions](../../experiments/README.md) stay unchanged.

## Machine and workload

| Boundary | Assumption |
| --- | --- |
| Board | GeForce RTX 5090, GB202, compute capability 12.0, 170 active SMs, 96 MiB L2, 32 GB GDDR7, 512-bit interface at 28 Gbit/s per pin. The nominal peak is 1,792 GB/s. |
| Execution model | Use the publication runtime's `sparse-5090` profile. Core, interconnect, L2 and DRAM clocks are 2,895 / 2,895 / 2,317 / 13,801 MHz. Retain 5,500 cycles per actual launch and four modeled tensor units per SM. |
| CTA admission | Check 48 warps and 65,536 32-bit registers per SM, register allocation granularity, and the model's 101,376 B opt-in limit per CTA. Count every index warp and its control registers. No cross-CTA shared memory, `wgmma`, `tcgen05` or TMEM is required. |

Sources include NVIDIA's [RTX Blackwell white paper, Table 1](https://images.nvidia.cn/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=14),
[CUDA device list](https://developer.nvidia.com/cuda/gpus) and
[Blackwell occupancy guidance](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html).
The clock tuple and service rules are simulation inputs. Verify the staged
configuration before replay and flag any difference from the
[checked-in resource limits](../../model/rtx5090/gpgpusim.config).

Use two [workloads](../workloads.md). Both have 64 index heads, one shared
Key head and head dimension 128. Let `q` be the zero-based absolute query
position and `N` the number of prepared entries in the index cache.

| Profile | Visible entries V | Scoring inputs per Key | K | Consumer of one ID |
| --- | --- | --- | --- | --- |
| DeepSeek-V3.2 DSA | `min(N, q+1)` | 128 E4M3 bytes and one positive FP32 scale | 2,048 | One token, modeled as a 576-element BF16 MLA row |
| DeepSeek-V4-Flash CSA | `min(N, floor((q+1)/4))` | 64 packed E2M1 bytes and four UE8M0 scales | 512 | One compressed vector, plus a separate window of up to 128 original tokens per query |

DSA stresses capacity and scattered reads. CSA provides the existing
[RTX 5090 fixture](../../experiments/level1-rtx5090/README.md). A CSA query
at position 2 has no compressed entry. Position 3 can select entry 0 even
though the local window still covers tokens 0 through 3. Keep both sources.
Other layouts, threshold selection and block expansion require separate
consumer contracts.

## One CTA, two rows in flight

```mermaid
flowchart LR
    K["Index Keys via L2"] --> F["Two Key buffers"]
    Q["Query and weights"] --> T["Shared SM Tensor Cores"]
    F --> T
    T --> E["FP32 score epilogue"]
    E --> S["Exact Top-K"]
    S --> I["Committed IDs"]
    S -. "optional hints" .-> L["L2"]
    I --> G["Paged gather"]
    L --> G
    G --> P["Two shared KV panels"]
    P --> A["Attention warps"]
    A --> T
    T --> O["Attention accumulators"]
```

1. **Prime.** Prepare the current layer's queries, index Keys and KV through
   each row's causal boundary. Publish that input epoch before admission.
   The first row pays the full scan and selection delay.
2. **Overlap independent rows.** The main warps stream confirmed KV panels
   for row A. The index warps work on row B. Each row owns a distinct ID
   bank. Within B, score production overlaps selection. No query can consume
   its own tentative winners. Pair similar visible lengths when possible.
3. **Switch.** Once A finishes and B has committed, main warps acquire B.
   A's retired bank can then accept C. Do not start C while A still owns its
   bank. The final attention write drains the pipeline.

For example, a candidate CTA has eight attention warps and four index warps.
At a uniform allocation of 128 registers per thread this needs 49,152
registers before rounding. Two 16-row DSA panels occupy 36,864 B, leaving
64,512 B of the opt-in budget for other shared data and synchronization.
Check the compiled register count, spills and static plus dynamic shared
memory. A kernel already using the shared-memory budget must reuse its
existing panel buffers or run the software control.

Prefill supplies adjacent ready rows. Mixed prefill and decode can pair
independent requests with separate cache views, subject to the decode
latency budget. Batch-one, single-token decode has no next independent row.
It can overlap selection and speculative reads with the scan, but the next
generated token depends on this output. Projection or MoE time counts as
overlap only with a demonstrated co-resident schedule and ready inputs.
A separate kernel cannot inherit a CTA's local tickets.

## Sharing the tensor pipeline

Map one group of eight Keys to four `m16n8` fragments. Index warp `w`
owns heads `16w..16w+15`. Each warp accumulates four K32 instructions for
DSA or two K64 instructions for CSA in increasing dimension order. Mask
invalid columns in the final group before selection and suppress their
memory accesses. The [model's instruction forms](../../model/rtx5090/sass_primary_hints.rules)
define the fragment arithmetic. The proposed tap redirects the completed
fragment to a private accumulator bank. Main warp results retain normal
register writeback.

| Mode | Tensor grants per eight Keys | Model service per physical unit |
| --- | --- | --- |
| DSA | 16 E4M3 K32 | 16-cycle dispatch interval, 32-cycle K32 recovery, 32-cycle latency |
| CSA | 8 MXFP4 K64 | 16-cycle initiation interval, 25-cycle latency |
| Foreground BF16 | Determined by attention | 32-cycle initiation interval and latency |

Use the [publication timing rules](../../model/rtx5090/README.md#instruction-and-shared-memory-timing)
for dependencies, issue gaps and unit recovery. On each eligible grant, prefer
a ready main warp. After 31 eligible contests lost by a continuously ready
index request, grant it the next eligible contest. Rotate ties within each
class. An index grant can delay a main instruction that arrives one cycle
later. Record that delay as well as forced grants. A warp waiting for a Key,
an accumulator or output credit cannot reserve the tensor unit.

An optimistic all-unit service floor per full group is `16 × 32 / 4 = 128`
SM cycles for sustained DSA and `8 × 16 / 4 = 32` for CSA. This ignores
dependent issues, operand delivery, fill and drain. With only one quarter
of those service opportunities available, the corresponding steady-state
budgets become 512 and 128 cycles. Count legal grants on the actual units
during the foreground interval. An average utilization number cannot tell
whether the next dependent instruction fits.

### Operand delivery and score production

* Store Q in four independently addressed 2 KiB banks, one per warp.
  The CSA scales fit beside its packed data. Keep 64 FP32 weights separately.
  Fill alternate 8 KiB Key banks in chunks of 56 DSA or 120 CSA entries
  (7,392 or 8,160 B). Shorten chunks at segment and causal boundaries.
  Release a bank after its last operand read. A fill cannot overwrite it
  on that edge.
* Budget 64 B/cycle from each Q bank and 64 B/cycle from the active Key
  bank. A DSA K32 fragment needs 512 B of Q and 256 B of Key data.
  Fetch the eight FP32 Key scales once per DSA group. A CSA K64
  fragment needs 544 B and 272 B including scales. Serialize Key reads
  across warps unless a simultaneous identical request can broadcast.
  Charge staging latches and stalls before granting the instruction.
* Reserve one of two 2 KiB accumulator banks for the entire group before
  its first grant. Each holds `4 × 16 × 8` FP32 values. After all four warps
  finish, read eight head values per cycle in logical order. The epilogue
  therefore needs at least 64 cycles per group, already twice the ideal
  CSA tensor interval. Include reduction dependencies and FIFO stalls.
  Drain groups in Key order and release the bank after its last score
  enters the 16-entry score FIFO.

For the DSA design point, fold query scaling into the signed FP32 head
weights. Apply ReLU to each completed dot, multiply by its weight, sum
heads with a balanced adjacent-pair tree, then multiply by the Key scale.
Round each operation to FP32, nearest even. This defines a proposed
reference order. Require a matched software scorer before claiming DSA
equivalence. Test selection separately on supplied scores until then.

For CSA follow [ordered_head_scores and check_index](../../experiments/level1-rtx5090/shared-baseline/reference.py#L135-L187).
Apply ReLU before weighting. Round the odd product first and combine it
with the even product using one final rounding per pair. Accumulate eight
tiles in order in each of four lanes, then add lanes as `(0+1)+(2+3)`.
Check the dot values as well as the winners. A different reduction order
can move the cutoff even if the selector is exact.

## Exact selection with bounded storage

A negative head weight can make a score negative after ReLU. Rank a finite
FP32 value by canonicalizing both zeros to +0, complementing all bits for
negative inputs and flipping the sign bit for nonnegative inputs. Compare
the resulting unsigned word first and the unsigned logical ID second.
Larger wins in both cases. A nonfinite score fails the row before publication.

1. Append tuples in ascending ID order to a `2K` pool. After the first
   compaction, discard an incoming tuple only if its top rank byte is
   strictly below that of the last exact cutoff. The Kth rank cannot
   decrease as new candidates arrive. A matching byte always passes.
2. On filling the pool, stop accepting scores. Find the Kth rank with four
   most-significant-byte-first passes. Count only tuples matching the prefix
   chosen so far. Walk bins from high to low, subtracting counts above the
   target bin from the remaining rank. Use 256 counters of 32 bits each.
3. In a forward pass retain all ranks above the cutoff. Of the equal ranks,
   discard the earliest excess IDs. The write cursor never passes the read
   cursor. This preserves ascending ID order and leaves exactly K survivors.
   Resume on the edge after compaction. At end of scan compact any remaining
   excess, copy `min(K,V)` IDs to the reserved bank and pad to K with `-1`.

The invariant is that every discarded tuple already has K better tuples in
the processed prefix. For `K=2` and scores `[3, 1, 1, 1, 4]`, the first
compaction keeps IDs 0 and 3. The last score displaces ID 3, so only 0 and
4 may drive attention. No cutoff estimate authorizes early consumption.

Model one 64-bit single-port pool access per cycle. For M candidates,
budget four M-entry reads, four histogram clears and descending bin walks,
then M reads and K writes for compaction. Charge histogram dependencies,
including repeated hits to one bin. A flat 131,072-entry DSA stream fills
the pool 63 times. Even with one counter update per cycle, each full
compaction takes at least `5 × 4096 + 2048 = 22528` pool cycles. When the
FIFO fills, stall the epilogue and then new index groups. The selector
must be able to compact without another score or a free attention panel.

Run the [executable selection check](../../experiments/level2-sm120/e07-design-space/check_aws.py)
from the repository root with Python 3.

```sh
python3 experiments/level2-sm120/e07-design-space/check_aws.py
```

## Software contract and KV delivery

The following names are proposed compiler intrinsics. Use one 64-byte
aligned, little-endian descriptor per row. Pointers are device addresses.
All inputs remain immutable until the row retires.

| Byte offset | Field |
| --- | --- |
| 0, 8, 16, 24 | Four u64 pointers to Q, index Keys, FP32 weights and a KV view |
| 32, 36, 40, 44 | Four u32 values for absolute query position, prepared entry count, sequence ID and cache epoch |
| 48, 50, 51 | u16 K, u8 profile (0 DSA, 1 CSA), u8 prefetch percentage (0 disables, otherwise 1–100) |
| 52, 54, 56 | u16 multicast group (0 private), u16 reserved zero, u64 row cookie |

Q stores 64 consecutive vectors and Keys store N consecutive vectors.
DSA uses 128 B per Q and a scale after each Key. CSA appends its four
scale bytes to each Q and Key. Charge any packing from separate arrays.
The KV view binds layer, address space, page tables, pool bases and bounds,
and the two CTA panel offsets. Use distinct local and compressed tables for
CSA. Validate profile, K, view bounds and disjoint panel ranges at admission.
Use widened arithmetic for position increments and byte addresses.

| Operation | Issuer and effect |
| --- | --- |
| `idx.cfg(desc)` | One elected lane reserves the scan context and a free ID bank atomically, snapshots the descriptor and returns a CTA-local (bank, generation) ticket. Busy returns retry without partial allocation. |
| `idx.fill(ticket, first, count)` | The producer warp queues the next contiguous chunk into a free Key bank. The response marks that bank readable after all bytes arrive. |
| `idx.mma(ticket, first, step)` | Each of four warps issues its fragment for this eight-Key group and dimension step. The warp ID selects its heads. Only accepted, in-order steps advance that warp. |
| `idx.commit(ticket)` | The producer seals the row after all required steps have issued. Hardware drains pending results, verifies exactly V scores, finalizes selection and publishes count and IDs with release ordering. An empty row may commit immediately. |

Each accepted fill advances a per-row cursor. Require a positive count
within the profile bank limit, current segment and visible prefix.
Chunks begin on eight-entry boundaries and only the final chunk may be
short of a multiple of eight.
Issue groups in order. All four warps finish issuing a group before any
warp starts the next. Group completion and epilogue drain may overlap
later issue. Tag delayed returns with the bank generation and group number.

The producer warp also owns one fragment. Interleave nonblocking fill
attempts with its arithmetic so it never waits for a buffer that only its
own pending step can release. Synchronize the four warp roles before sealing.
The scan context becomes reusable one edge after publication. The ID bank
remains owned until the consumer releases the ticket.

**Confirmed reads.** After an acquire of the ready ticket, the gather engine
walks the local window first, then ascending committed IDs. For logical ID
`j`, use `p = table[j // 64]` and `s = j % 64`. The DSA byte offset is
`(64p+s) × 1152`. In the [packed CSA fixture](../../experiments/level1-rtx5090/shared-baseline/reference.py#L280-L308),
a page starts at `base + p × 37376`. Read 576 bytes at `576s` and eight
footer bytes at `36864 + 8s` relative to that start. Using a 584-byte
per-token stride would read the wrong payload for slot 1. Pack the payload
and footer together in the destination. Preserve every logical occurrence
when merging identical sector reads. A full 16-entry merge table stalls new
misses while replies continue to drain. Split rows into sectors and retire
each table entry independently once its bytes reach all destinations.
A panel can therefore span more sectors than there are table entries.

**Panel handoff.** Reserve panel `t mod 2` before issuing up to 16 entries.
Tag requests by ticket, panel ordinal and destination lane. Out-of-order
replies fill their assigned locations. After all writes are visible, signal
the panel's CTA barrier with its ticket, phase and valid length. Toggle
each physical panel's phase on every reuse, including across rows. Main
warps acquire the matching ticket and phase, consume only valid entries
and send one aggregate acknowledgement after all readers finish. The next
fill may reuse the panel on the following edge. A stalled panel 0 permits
panel 1 to fill but blocks panel 2. Never wait for the entire row to fit
in shared memory. An empty stream publishes a zero count without a panel
wait. A CSA row with zero compressed winners still consumes its local window.

The consumer releases the ID bank after the last panel acknowledgement
and output write. A release at edge `e` permits admission at `e+1`. Reject
stale tickets. On a fault, wake waiters with error, suppress successful
completion, drain outstanding requests and rerun the affected work in
software. Drain before generation wrap, page reuse or CTA exit. A failed
row cannot supply an input to another layer.

**Optional lookahead.** Zero disables hints. For a positive percentage P
(default 70), use the first nonfinal compaction at which
`100 × scores_seen >= P × V` in 64-bit arithmetic. Count gated scores too.
Send up to 16 surviving IDs from that pass as L2-only hints.
Skip if there is no such compaction or no hint credit.
Hints retain cache identity, never reference CTA storage and may be dropped.
Confirm every address again from the final IDs. Eviction, a wrong guess or
a late response must have no effect on count, barrier phase or attention.
Charge all hint traffic. On teardown cancel queued hints, promote
noncancelable reads and translation dependencies to P1, and drain replies
independently of CTA credits before page reuse or exit.

## Sharing a prefix without a global barrier

A 131,072-token DSA prefix uses 16.5 MiB of index Keys including scales.
For CSA the same history has 32,768 compressed entries and uses 2.125 MiB.
With one row per SM even a warm L2 can serve many duplicate reads. Separate
GDDR7 bytes, L2 reads, network link bytes and bytes received by the SMs.

At the modeled core clock the nominal board peak divided equally among
170 SMs is `1792 / (2.895 × 170) = 3.64` B per SM cycle. At the ideal
128-cycle DSA group interval each SM consumes `8 × 132 / 128 = 8.25` B/cycle.
Even at the 64-cycle CSA epilogue limit it consumes `8 × 68 / 64 = 8.5`
B/cycle. Thus a full chip at those rates needs more than half of the Key
bytes supplied by reuse, even before foreground traffic. Compare delivered
Key bytes per GDDR7 byte against this bound. Lower issue rates reduce the
required reuse. Use the staged DRAM clock for simulated service.

**Elastic multicast.** Form logical groups of up to eight active SMs with
the same address space, layer, sequence, epoch, Key base and format. These
groups require fabric support and imply no physical cluster topology.
Divide the stream into 4,096-entry segments. Let `b` be the oldest incomplete
segment for the group. Admit segments `b` through `b+3`. Snapshot eligible
members at allocation, excluding rows ending before that segment. Merge
identical line requests and fan out only to destinations with fill credit.
Late readers can reread from L2 or memory. Clear a member bit after the
last required chunk arrives or on explicit exit. A zero mask releases
the segment record on the next edge.

Only future index fills wait at the window limit. If the oldest member
makes no progress for 1,024 core cycles, detach it, clear its bits and
continue its remaining reads privately. Preserve already accepted requests
and their destination tags. A full directory also falls back to private
reads. Sweep the timeout and window size. No consumer waits for other SMs
to reach its causal boundary.

**L2 replacement.** Start with 32 protected, 28 ordinary and four streaming
ways per 64-way modeled set. This partitions 96 MiB into 48, 42 and 6 MiB.
Use the protected class for confirmed KV and translations, ordinary for
other traffic and speculative KV, and streaming for index Keys. A confirmed
hit may promote a hinted line. Reclaim streaming lines preferentially when
their last group releases them. Masks govern reuse priority, never pin data.
A four-segment DSA window occupies 2.0625 MiB, so three disjoint windows
already exceed 6 MiB. Charge conflict misses and refetches even below the
aggregate limit.

**GDDR7 arbitration.** At each controller rank ready demand traffic (P0),
urgent scan reads (P1), normal scan reads (P2) and speculative reads (P3).
Promote a scan when the main row finishes or its oldest pending read has
waited 256 controller ticks. Reserve demand queue credit. Give the oldest
P1 a turn after 31 eligible losses to P0. Within each demand class age
requests and arbitrate fairly, including writes and page walks. Limit P2
bursts to 4 KiB of contiguous ready requests and reconsider P0 at each
transaction boundary.

Broadcast two bits every 64 controller ticks using queue occupancy thresholds
of 50%, 75% and 90%. Below 50% admit all classes. At 50% halve hint admission,
at 75% drop hints and halve P2 admission, and at 90% admit only P0 and P1.
Age requests at the source as well, so a blocked P2 can become P1 without
first entering the controller. Keep response credits independent. These
are sweep points. Progress assumes eventual memory service, fair warp
scheduling and consumers that acknowledge ready data.

## Cost and evaluation

| Added data storage per active SM | KiB |
| --- | ---: |
| Q and weights | 8.25 |
| Two Key banks | 16 |
| Two accumulator banks | 4 |
| 4,096 tuples of 8 B | 32 |
| Histogram and 16-tuple FIFO | 1.125 |
| Two banks of 2,048 four-byte IDs | 16 |
| **Total** | **77.375** |

The active-SM subtotal is 12.85 MiB across 170 SMs. CSA uses the same
silicon with fewer live entries. This is a data capacity estimate. Add
operand staging, descriptors, tags, gather destinations, merge comparators,
multicast directories, queue credits, wiring and SRAM peripherals. Price
the Q ports, accumulator feedback, eight-wide FP32 epilogue and tensor
result mux at the achieved clock. Include any frequency loss on dense
kernels. There is no area credit for removing K64. Compare a narrower
epilogue and smaller Key banks before increasing SRAM. Report area and
energy only after matching process, macros, frequency and activity.

For R independent equal rows with isolated scan time S and attention time A,
an ideal two-stage pipeline takes `S + (R-1) × max(S,A) + A`. Serial time
is `R × (S+A)`. At R=1 they coincide. If S=A and R=4 the ideal ratio is
8/5. Shared tensor and memory service can erase this benefit. For variable
rows use `scan_end[i] = max(scan_end[i-1], out[i-2]) + S[i]` and
`out[i] = max(scan_end[i], out[i-1]) + A[i]` with zero times for
negative indices. The second preceding output frees the required ID bank.
This optimistic bound ignores the extra edge for reuse. Replay bank
occupancy and contention for predictions.

| Comparison | Decision and observable |
| --- | --- |
| E4 and E5 | Validate the actual K32, K64 and attention instruction mix against software. Compare fastest full-batch B1 with A-WS from preparation to last output and separately from first score work to that same write. Include packing, launches, warm-up and drain. |
| E6 | Keep the dedicated P1–P3 series intact. For A-WS compare matched serial software, tapped scoring with a charged software score sink, hardware selection with serial rows, then identical hardware with row overlap. Toggle hints, multicast, quotas and arbitration separately. Compare dedicated P3 and equal-area B2/B3 under the same workload. |
| E7 and E8 | Cross 128K and 512K histories with batch 1 and 32 where resident. Use 1,024 new CSA queries per request and 128/512-query scheduling groups. Include cold causal tails, single-token decode and mixed traffic. Sweep legal grant availability, 4/8/16 epilogue lanes, pool size above K, fabric fanout and congestion. Report incomplete waves, occupancy, lost foreground grants, compaction stalls, useful hints, bytes and decode p99. |
| E10–E14 | If selected for RTL, test ties, last-fragment stalls, phase reuse, full merge tables, detached members, faults and sustained congestion on the RTX 5080 host. Compare selector and gather timing with the model and synthesize the complete added path. |
| E15 | Apply only validated sparse-path predictions to the matching fraction of serving time. Report TTFT and TPOT separately for prefill and mixed iterations. |

Reject a configuration on any ordered-ID, count, mapped-address or output
mismatch against its matched oracle. Report full-batch losses even when
the grouped schedule improves. Prefer the simpler serial path when overlap
slows the operator or violates the decode budget. A dedicated scorer earns
its area only if it beats shared issue at matched cost and correctness.

# Andante-OpenBPU4 storage and service

These are logical sizes and conditional bounds for the [SRAM-CIM target](proposal.md). The [revision 1 model](model.md) covers a different producer. The [SM120 study](../andante-sm120/sram-cim-ppa.md) uses a different memory system and launch scheduler.

## Private storage

| Per indexer | Organization | Bytes |
| --- | --- | ---: |
| Q SRAM-CIM | 16 columns × 4 slices × 32 addresses × 128 bits | 32,768 |
| Scales and weights | 8 rows × 64 heads × 8 B | 4,096 |
| Key ring | 4 slots × 17 lines × 64 B | 4,352 |
| Candidate SRAM-CIM | 8 rows × 2,560 records × 51 bits | 130,560 |
| Shared branch masks | 2 × 80 groups × 32 bits | 640 |
| **Total** | **168.375 KiB per core** | **172,416** |

The four-core cluster adds 673.5 KiB and the two-core cluster adds 336.75 KiB. Both budgets use the same physical capacity. The 127.5 KiB record array dominates. Reusing the 64 KiB native SMEM for it would require reducing the tile or spilling records. The only SMEM reservation for the indexer is the 128 B descriptor row during submission.

Count the descriptor snapshot, four read tags, receipt masks, 64 B metadata latch, key latch, FP pipelines, counters, 64 B store assembler, L2 write ownership and routing separately. A full request also reserves `1024 × k × 4` bytes in DDR, 2 MiB or 8 MiB. Each concurrent request needs distinct storage through last use.

## Score production

For a nonempty native row, the [M8N16 schedule](../openbpu4/sparse-attention.md#direct-score-windows) issues H/4 commands per group of 16 keys. Each takes at least `128/P` dot issue edges. One native row thus costs at least `32H/P` issue edges per group excluding staging, dependency stalls, window reads, head reduction and selection. The indexer computes up to 16 D128 dots per enabled beat across **eight** rows. It keeps the [SM120 four key-load edges](../andante-sm120/datapath.md#key-delivery).

| H | Native issue per group per row, P=4 / P=2 | Indexer clocks per key | Indexer clocks F per group per tile | Key B/clock per indexer |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 256 / 512 | 20 | 320 | 3.400 |
| 64 | 512 / 1,024 | 36 | 576 | 1.889 |

F is `16 × (4 + H/2)` even for the last partial group. Useful work is `128H × sum(V)` products per tile. Neither the issue ratio nor an assumed common frequency gives an operator speedup.

The [ordered epilogue](../andante-sm120/datapath.md#stalls-and-finalization) needs one multiplier, FMA and adder per row at initiation interval one. The next use of the same accumulation lane is four edges later. The four load slots and direct lane initialization leave room for the final tree. The [revision 1 FP pipeline](rtl_specs/openbpu4_idx_reduce.md#fp32-pipeline) makes a dependent result usable after eight edges. Reusing it unchanged would break this schedule. A slower implementation must reschedule the recurrence and recheck the tail and storage reserve.

## Group stops and merge service

Assume rows 0..7 reach the selector 41..48 edges after each key's last pair. Let `d = F/16`. At a launch at most `ceil(48/d)` keys per row remain from earlier groups, including a result on that edge. Sampling the registered stop allows at most one additional group.

```text
max records = k + 479 + ceil(48/d) + 16
            = k + 498 for H32, k + 497 for H64
capacity    = k + 512
```

Any change that lets issue outrun the selector must preserve this bound or change the launch threshold. Missing data can change the stop trace. Always resample the stop before a delayed launch.

With one split per clock, two clocks to drain counts and one decision per bit, a [merge](../andante-sm120/sram-cim.md#selector-service-bound) of N records costs M clocks. For consecutive groups with the stated tail, budget the following service in local clocks.

```text
M(N)            = 32 × (ceil(N/32) + 3) + 2N
nonfinal pause  = 48 + 1 + 8 + sum(M(N) for rows with N >= k+480)
terminal drain  = 48 + 1 + 8 + sum(M(N) for rows with N > k) + 2 × 8 × k
```

The 2N term covers the fetch and conditional copy of each record in source order. Each stop pays one tail, one command and eight row checks. Final export includes padded row slots. An empty tile needs no scorer tail. Charge only exposed drain if a wait already drained the pipeline. Add one selector start, programming, `G × F`, pauses, terminal service, exposed refill and store stalls, and writer retirement. Do not add overlapping intervals twice.

For one all-tied row with consecutive group launches and enough groups left, the first nonfinal merge sees k+496 records, costing 3,136 or 7,744 clocks. A strictly decreasing stream can avoid all merges. The same count of admitted ranks can yield different pauses across rows. Replay scores and actual group launches.

## L2 and completion

Let a count valid rows, u count rows with positive bounds and `G = ceil(max(V)/16)`. Count requested bytes before cache effects.

| Transfer | Tile bytes | 64 B lines |
| --- | ---: | ---: |
| Q and metadata | `72 × H × u` | `18 × (H/16) × u` |
| Shared key scan | `1088 × G` | `17 × G` |
| Ordered IDs and padding | `4 × k × a` | `k × a/16` |

A full tile with all rows nonempty reads 288 or 576 Q lines and writes 256 or 1,024 ID lines. With [pairwise metadata writes](proposal.md#programming-q-and-streaming-k) each Q block requires 16 value writes and 16 metadata writes. If each metadata handshake adds a separate capture edge and blocks the next eight edges, allow at least `16 + 2 × (1 + 8) = 34` clocks per Q block. Eight independent native scans request `17 × sum(ceil(V[r]/16))` key lines in the minimal schedule. L2 hits and coalescing can reduce traffic to DDR on either path.

The four read tags serve all four key slots. At uninterrupted cadence a necessary steady-state condition is `17L/F ≤ 4` for mean tag occupancy L including stalls and reuse delay. At H32 this permits about 75 clocks. Four H32 engines together request 13.6 B/clock of key payload. The [shared port](../openbpu4/rtl_specs/cache/openbpu4_l2_cache.md#mshr-coalescing) handles at most one operation per clock. A cold, distinct read needs a lookup and a fill, capping those reads at 32 B/clock before fanout, native requests, Q loads and stores. This average cannot guarantee deadlines.

Measure from preparation through final attention visibility. For a scan-only launch the slowest core's assigned tiles determine the writer tail. Count issuer retries, skew, host submission, I-RAM preload, store acknowledgements, launch drain and the [next launch](supported_instructions.md#request-completion). Overlap only work from independent requests that actually ran concurrently. Compare native, enabled but idle, serialized offload and pipelined requests at matched load.

## Physical comparison

Include the cost of isolated read paths, product gates, local reduction trees, metadata routing and key fanout. For the selector include 32 simultaneous bit senses, mask read-before-overwrite, population count and the copy latch. Compare against ordinary SRAM with external logic at the same precision, issue rate and activity. A BRAM plus logic implementation can test behavior. Establishing custom memory area or energy requires characterized macros. Check both clusters with matched clock constraints, arbitration and instrumentation. The U250 50 MHz figure is a target. Report achieved timing and full resource use separately.

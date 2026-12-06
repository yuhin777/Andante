# Andante B on SM120

The proposed endpoint moves Indexer scoring and exact selection off the SM. It lets the next group's scoring proceed while ordinary SMs gather KV and run sparse attention on the current group. The [runtime](../../model/andante-sm120/) extends the RTX 5090 timing profile. It preserves every original SM, tensor format, register, shared memory allocation, instruction latency and issue interval. No native FP4 area credit is assumed.

## Data path and placement

One domain serves four consecutive logical SM numbers. Each domain contains one scanner and two rank slices. Each pair of slots shares a rank slice. Slot identity routes work and memory traffic. It does not reserve the corresponding SM. The 170-SM profile has 42 complete domains and one two-slot domain. The packed driver maps full groups onto the complete domains. Physical die costing must also cover disabled units if manufactured.

| Resource | Provision in the default domain | Service constraint |
|---|---|---|
| Scanner | 16 FP4 or 8 FP8 D128 vector dots per core cycle | One FP8 dot consumes two lane credits. A CSA candidate needs 64 dots, so the sustained arithmetic ceiling is one candidate every four cycles. |
| Index SRAM | 64 KiB including two 4.5 KiB Key banks | The Q port supplies 1,152 B/cycle. The Key port supplies 144 B/cycle, broadcasting an identical record once per cycle. |
| Rank SRAM | Two 96 KiB slices | Each pair has a 32 B/cycle rank port, one 32-item run sorter, a retained-run merger and two independently released output tags. |
| Domain link | 64 B/cycle | Remote Q, cross-pair scores, forwarded Key sectors and remote results share this budget. |
| Memory path | 32 outstanding sectors, at most five 32-byte injections per cycle | Descriptor, Q and publication traffic precede demand Key traffic, then prefetched tiles. All use the existing interconnect, L2 and DRAM paths. |
| Submission | One active row and 16 queued pointers per slot | A full FIFO delays the whole coalesced doorbell packet. Reader credits separately bound result reuse. |

The domain contains 256 KiB of logical SRAM. A Key bank reserves 32 records at 144 bytes even when a format transfers fewer bytes. For CSA each record uses 64 data bytes and four E8M0 scale bytes. A resident query requires 64 × (68 + 4) = 4,608 bytes including FP32 weights. Eight Key banks therefore leave 28 KiB for Q, sufficient for four simultaneous rows. Merely increasing bank count can remove Q residency. Admission charges both resources before DMA.

The 16-lane scanner needs nine 64-bit Q reads per lane per cycle. Doubling its width doubles this port requirement and the scorer arithmetic. It does not double the Key or rank port. The optional 32-lane configuration has a 2,304 B/cycle Q port and a ceiling of half a complete CSA score per cycle. A serial 32-item run takes 15 sort steps plus two transfers of the run at the rank port. Each 512-score tile then merges run heads with the previous retained winners at up to one winner per cycle. A second rank slice permits another row to make progress during this work.

## Bounded overlap

1. The producer writes a descriptor and rings its slot using the [SM120 submission protocol](supported-ptx.md). The endpoint fetches the descriptor over the memory hierarchy, reserves a result tag and working storage, and reads Q and weights.
2. Rows with a shared Key base can share a resident tile. The optional prefix policy loads up to the maximum live visible length and masks each row at its own causal limit. The model gives current tiles priority over speculative fills. A striped tile becomes usable only after remote sectors have crossed the link. Retiring the last overlapping reader invalidates reusable data at that address.
3. Scoring uses the native CSA FP32 head-reduction order. Equal scores prefer the higher logical ID. The scorer stops issuing when the six-cycle score pipe and its queue together reach capacity or the current tile fills. The default queue holds 32 tuples. Optional staging reserves another 16 KiB per active scoring row from existing rank SRAM. It accepts up to four tuples per pair per cycle through two 128-bit 1R1W banks. With staging, a new tile can start when the previous merge starts. Without it, scoring waits for merge completion.
4. With K = 512 the scoring workspace holds two 512-tuple tiles and two 512-tuple retained runs, a total of 16 KiB per row. The separate output reservation adds 4 KiB. Two rows with staging use 72 KiB per pair. Q storage releases after the last dot, work storage before result DMA, and the output tag after publication and all declared readers. The consumer receives exact winners in ascending logical ID order.
5. The packed mapper waits per row and translates both the 128-token local window and compressed winners. Its final reader releases the tag after copying IDs to mapped slots. The attention kernel reads those slots independently. The pipeline submits group g+1 between mapping g and launching attention g. Serial delays that submission until attention g retires. The packed path still has a group boundary before attention. A separate persistent diagnostic explores per-row consumption and partitioned selection.

The packed consumer launches two CTAs per query, each using 97,936 bytes of shared memory. At most one fits in a 100 KiB SM. A group of 84 queries can occupy 168 SMs and assign one query to each rank pair. A group of 168 can reuse more Key traffic but needs two attention waves. Short final groups spread over as many domains as possible. A request boundary changes the Key base and page-table offsets even inside one group. ID and completion arrays are per row and descriptors occupy a bounded ring in global memory. A mapper never waits on a producer CTA queued behind it.

### Two groups in flight

With one or two rows per domain each pair uses tag `g mod 2`. Submit
groups 0 and 1 before the first mapper, then submit g+2 after mapping g
and before launching its attention. This uses the existing two descriptor
banks and two output tags. A slot can hold one active row and a queued
successor. If the next tag is still live, admission waits. By default,
the next submission waits for the last mapper in the older group.
Four rows per domain consume both tags and require the single-group policy.

In the early schedule the SMs form the latent query, index Q, weights and
incoming compressed index records first. Only those finalized index arrays
and the existing index history are visible to the scanner. The SMs can now
prepare attention Q and update the two KV pools while the endpoint works.
The mapper follows these updates on the same stream. Both sides still
compete for memory service. Separate the launch-order control from early
submission and from a change in projection kernel. For this schedule the
same-cycle dot and BF16 counter before the first completion reply measures
preparation overlap. Later coincidence measures attention overlap.

### Four groups in flight

A longer context can require more dot cycles than the preceding attention
wave provides. Let the scanner start earlier, after producing all index
inputs and before forming the remaining attention inputs. The extended
schedule primes up to four groups. Each physical pair uses one scoring
slot, three queued pointers behind the active command and four output
tags. Select tag and descriptor bank by g mod 4. Each mapper returns the
same tag and generation. Refill group g+4 only after the corresponding
mapper release in g. The four priming submissions can finish even if no
mapper has yet executed. A queued row does not need the previous row's
reader to free its distinct tag.

Provision 96 KiB per rank pair for this mode. One active scorer reserves
16 KiB of work and 16 KiB for staged selection. Four result reservations
cost another 16 KiB. The independent staging banks and rounded work
macros still count in area. Each global descriptor bank holds at most 84
commands of 96 bytes each. Four banks cost at most 32,256 bytes. The
[lead analysis](../../experiments/level2-sm120/e07-design-space/csa/README.md#scanner-lead)
prices the queue and tags separately. Keep hardware constant when
comparing this schedule with a two-group launch.

### Refilling from the mapper

In the optional fused schedule, a mapper for group g also issues the
descriptors for group g+d, where d is the initial submission depth of one,
two or four. Each CTA waits for its own generation, reads its IDs, finishes
the ID barrier and releases the result tag. Lane zero fences the release
and the CTA synchronizes before issuing new commands. The same stream
still launches the packed attention after all mapping CTAs retire.
Each refill avoids one separate submission launch. The extra synchronization,
address calculations and potentially scattered stores remain on the SM.

For one or two rows per domain, physical pair p uses descriptor p in bank
g mod the bank count (two or four). Each bank extends through the largest used pair, at most 84
global descriptors. If the incoming pair was active in g, only its old
mapper can refill it. For an idle pair, incoming row j belongs to CTA
j mod rows(g). The rule partitions the next group even when the number
of rows increases. No CTA waits on another mapper. At depth d, up to d−1 intervening
commands for this slot may already be present. Their submissions precede
this kernel, they own different tags and they can run independently of
attention. Any FIFO stall still delays the
refilling CTA. Four-slot packing retains separate submission and dense
descriptor indexing. This schedule adds no endpoint ports or SM state.

## Paired Key issue

This optional B variant trades Q bandwidth for adjacent Key reads. Keep one
scanner per four SMs and one selection slice per pair. Use the even slot of
each pair for scoring and rotate through the configured output tags. With L even FP4
lanes, issue up to L/2 heads of a single row per cycle. Broadcast each
72-byte query and weight to the two Key paths. Place even and odd 68-byte
records in separate nine-bank halves of a 144-byte port. An odd final Key
disables the second path. No beat crosses a 32-Key bank or a 512-score tile.

A pair takes ceil(128/L) busy cycles. Unused lanes on the last beat stay
idle. A ready row yields after its pair. A blocked row can be skipped.
Reserve space for both results in the score pipeline and FIFO before
issuing a complete pair. Keep two vectors of 64 FP32 dots and preserve the
original head reduction order for each Key. If the last beat is at t, the
results become eligible at t+6 and t+7. With L at most 64, even back-to-back
pairs cannot collide at the reduction output. The DMA and shared link
capacities remain unchanged. Check the benefit against the increased Key
read traffic and partial head beats.

The independent compact option provisions 64 KiB per pair. With K at most
512 the active workspace occupies 16 KiB, optional lookahead holds another
16 KiB and two live output tags reserve up to 8 KiB. Two dedicated 16 KiB
staging banks supply the independent paths. Two more macros hold working
state and tags. Do not admit a second scoring slot, even if staging is off.
These options use the existing v2 CSA score-select descriptor. Other
families, odd slots and merge descriptors require the standard mode.

## Choosing group boundaries

A query uses two attention CTAs. When one CTA fits on each SM, a contiguous
group of n queries needs at least ceil(2n / active SMs) waves. A shorter
group can still occupy a complete wave. Each group also has a busiest
scanner domain. Reducing its width only helps the dot floor if this reduces
the maximum work per domain. For two active rows in each of 42 domains,
a group with 43 rows still assigns two rows to one domain under the packed
mapping. A group of 42 or fewer can use a single row per domain.

Use the [physical probe](../../experiments/level2-sm120/e05-operator/csa-pipeline/calibration/README.md#group-service-on-hardware)
to test the constant-per-query assumption. Preserve the CTA grid, hardware
profile and clocks when deriving service costs. Compare short-first and
short-last partitions with the same row set. At depth two, a younger
group can occupy a free slot in the same domain and compete for issue
before the first group has finished. Include depth one in this comparison.
Early submission during preparation can already hide some of the fill.

## Choosing a design

The [capacity and traffic study](../../experiments/level2-sm120/e07-design-space/csa/) compares private, shared, mixed, multicast and hierarchical alternatives under common whole-die caps. It prices macro rounding, ports, routing, registers, queues and feeders. Compare gross and net area at zero removal credit before considering a hypothetical removable native unit. The preferred cap is 3% and the exploratory cap is 5%. Macro and activity proxies are estimates. A cycle budget does not establish physical frequency closure.

Use [paired workload runs](../../experiments/level2-sm120/e05-operator/csa-pipeline/) to evaluate candidate settings. Keep preparation, exact selection, mapping, gather and final output inside the primary interval. For original isolated selection I, attention A and full time C, the no-contention reference is C − min(I,A). Evaluate a finite group schedule with its actual fill, drain and slot dependencies. Compare the fastest correct Native with Pipeline and compare identical Serial and Pipeline hardware separately. Maximize the smaller fraction of recoverable time saved at 128K and 256K before optimizing geometric mean or area efficiency. Hardware targets and simulated cycles require separate denominators.

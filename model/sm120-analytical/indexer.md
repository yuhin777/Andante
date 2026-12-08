# Autonomous Indexer timing and evidence

[The SM120 proposal](../../doc/andante-sm120/rtx5090.md) defines the storage,
grants, reduction order, selector reservation and publication protocol. The
[finite-wave analysis](../../doc/andante-sm120/analysis.md) defines the work
counts. Both describe proposed hardware. The implementation uses these
contracts as design assumptions and derives all work from causal prefixes.
It takes no operator times, hardware simulator events or fitted scoring rates.

## Scope and ablations

[The DAG builder](indexer.py) calls the common preparation and consumer
builders in [software.py](software.py). It assumes the immutable history is
already packed. The append producer writes the new packed entries once.
Importing a cache with separate value and scale planes would require a conversion
kernel and is outside this profile. Descriptors and IDs use aligned allocations.
There is no progress feedback, follower delay or Key multicast. The controller
still accepts both peers together and releases the whole wave. Control timing
includes a descriptor snapshot, CTA synchronization, next-edge eligibility,
a publication fence and a global barrier. Simultaneous readers submit in
parallel. This is a successful-execution model.

| Design | Producer, handoff and consumer |
| --- | --- |
| P1 | Dedicated scoring and reduction write visible FP32 scores. The software selection-only path reads the dense spill. Consumption follows all selection. |
| P2 | A private selector merges rank blocks during scoring. All ID stores are fenced before the first consumer. |
| P3 | The preceding wave's consumer starts after the current submission. Release waits for both its final store and the current producer's fenced publication. A consumer-only wave drains the last IDs. |

P1 is a hypothetical export interface. Each row has a private rank slice.
A rank write on edge `e` reserves the next selector grant at `e+3` for a
read, then two address-generator slots at `e+4` and `e+5`. The Key cursor
waits on those slots. Reserve `2(1+ceil(Lmiss/64))` of the finite DMA
credits for score writes, enough for a pair every 64 cycles through the
assumed acknowledgement window. Charge the tail acknowledgement and the
shared fabric and DRAM traffic. Round each visible row to 32 B sectors,
with the last sector masked. Reject a misaligned score stride or no remaining
Key credit. The private recurrence uses the nominal response window even
when shared bandwidth slows the aggregate scan. Irregular store
backpressure inside a frame needs an independent transaction-level check.

Native scheduling gives the unmodified prefill consumer contiguous flattened
slices. Its readers are ordered by request and then by row. Remapping and
persistent scheduling distribute adjacent tile pairs cyclically over requests,
retaining an empty partner's ordinal. Remapping adds an explicit row-order
buffer. Persistent CTAs use one ordinal per tile and execute both passes.
The persistent launch spans the waves, with a new consumer launch in P1
after the intervening software selection. Decoupled submission incurs a
dispatch per wave. The B32 pair mapping at eight rows gives 24 full waves
and a final 16 readers before drain. Different launch counts and Key reuse
under these policies are part of the comparison.

## One reader

For valid query position `q`, visibility is `V = min(C, floor((q+1)/4))`.
The cached-prefill fixture has `C = length/4`. Let `Vmax` be the maximum
within the tile. Then

- `G = ceil(Vmax/16)`, `F = 64R`, `p = min(G,d)`. Reject `G > 8192` and
  any dispatch outside the [legal table](../../doc/andante-sm120/rtx5090.md#dispatch-parameters).
- Setup reads 144 sectors per valid row and writes 152 masked fields.
  Each scale sector occupies two private edges. The next issue depends
  on the previous issue and the handoff one credit window earlier.
  A handoff also waits for a free entry in the two 128 B transfer lines.
- Each group of `n` Keys requests `2n + ceil(n/8)` sectors. Values occupy
  sectors 0 through `2n-1`, scales start at 32. The timing model aggregates
  those requests into a prefix footprint per request. This preserves sector
  counts and suppresses masked data. The partial final group's gap before
  scales is compacted in this cache approximation.
- The first issue aligns strictly after setup to `3j mod F` for ordinal
  `j`. One group may enter the ring per boundary while `I-S < d`. The first
  admission waits for the whole primer. At boundary `B`, check receipts
  before the port write. Nine reads at `B+22+16k` release the slot at
  `B+150`. Since `F >= 256`, the following boundary is the first possible
  reuse. A write on the sampling boundary delays its group's admission.
- The private SRAM has one 128 B masked port. Offsets 0, 6 and 8 modulo
  16 permit a FIFO pop unless a rank write or staging read owns that edge.
  The remaining slots are reserved for query metadata, operands and
  selection. A full frame uses `53R+43` cycles including 34 sector writes.
  The eight-sector FIFO accepts at most one reply on a non-pop edge.
  One token issues per cycle at most. Credit returns on handoff and is
  available next edge. The model serves offers in order of availability
  and breaks ties by token. Arbitrary positive per-token delays allow a
  younger group to arrive ahead of an older one.
- Group `g` computes at `t = B_g+F`. Row `r`, partition `p` and grant
  `i` issue at `t+64r+8p+16i` with a result 25 cycles later. The second
  half therefore captures the first after 32 cycles. The reducer spends
  64 beats per row from `t+64r+64`, then writes ranks at `t+64r+144`.
  The last padded row still reserves time. Masked rows produce no ranks.
  This is `16RG` grants of 8192 MACs each and a ceiling of 2048 MACs per
  SM-cycle. The native tensor resource receives no private grants.
- The first block lengths come from [rank ownership](../../doc/andante-sm120/rtx5090.md#rank-and-winner-ownership).
  A row closes a regular job at each `first + 512k < V` and one final job
  if nonempty. Consecutive regular closes are separated by at least 1856
  cycles across all legal modes. One spare suffices for a reservation
  `M <= 1856`. Job latency is the full reservation even for short blocks.
  [The functional selector](indexer.py) separately performs four byte
  passes over finite binary32 ranks, normalizes signed zero and discards
  the earliest excess ties before compacting in ascending ID order.
- Export reads `ceil(min(V,512)/16)` winner lines per valid row. Two
  transfer lines hold 128 B stores through the last sector issue. The
  DMA writes all 2048 bytes per row including padding and waits for
  acknowledgements. A zero-visibility tile skips the Key calendar.

## Bounds and acceleration

Take the first eligible Key issue as cycle zero. For a nonempty tile,
let `J` count failed boundaries after the primer, `N` count nonempty rows
and `E` be the last regular close. With no regular job, drop the second
argument of the maximum. The time to selector drain is

```text
B_last = B_0 + (G - 1 + J) F
T = max(B_last + 2F + 80, E + M) + N M
T >= (p + G + 1) F + 80 + N M
T <= B_0 + (G + 1 + J) F + 80 + (N + 1) M
```

The upper bound is conditional on primer completion and `J`. Full service
has `J=0`. Without eventual backend service there is no finite upper bound.
For a fixed mean request-to-handoff latency `L` and `K` credits, steady
full-group throughput is at most
`min(1/F, K/(34L), 1/34, (11R-9)/(34F))` groups per cycle, before
device-wide bandwidth constraints. Under guaranteed full service it is
exactly `1/F`. The nominal service fraction is `G/(G+J)`. Divide first
misses by `G` only for nonempty scans.

The event implementation jumps to the next request, handoff, refill or
boundary. At fixed delay it can translate a repeated boundary state by
whole groups and cycles. Equality covers both preceding frame-valid bits,
relative issue and request cursors, unfilled counts, FIFO order and each
outstanding token with its relative due time. The primer has drained.
The masked final group is excluded from the translated interval. The
expanded admission times retain every missed boundary, including those
inside a repeated period. Per-sector delay sequences disable translation.

## Shared resources and evidence limits

The [common scheduler](engine.py) arbitrates native work and DMA using the
same cache, fabric, DRAM and outstanding-sector budgets. The local service
floor uses the miss delay for the Key primer and the warm delay for steady
Keys, setup and ID acknowledgements. The shared scheduler applies its own
traffic-dependent occupancy and bandwidth constraints to the same interval.
It takes the most restrictive service rate. The calculation never adds two
complete latency predictions for a single transfer.

The grid model takes the slowest reader separately at setup, scan and
export. This can expose extra synchronization for unequal tiles. Shared
contention stretches a grid interval and does not feed individual delays
back into the local receipt calendar. FIFO peaks, missed checks and first
QK offsets are conditional internal estimates. They cannot establish
contention-specific per-edge behavior or a measured execution boundary.
No translation faults, duplicate tokens, aborts, unaligned descriptors,
peer-feedback protocol or clock-domain crossings are simulated. A native
K64 arithmetic oracle, RTL correlation and independent memory traces
remain necessary for hardware validation.

Run `python3 -m unittest -v test_indexer` with Python 3.10 or newer.
[The independent reference](reference.py) steps every edge, explicitly
tracks sector identities and all grants, and checks progress under bounded
reply delays. Differential coverage runs from Key issue through selector
drain. Setup and export have focused capacity tests. The tests also check
all dispatch settings, conservation, same-edge rejection, causal tails,
ties, wave dependencies and overlap. Vary `dma_credits`, `selector_cycles`,
`l2_latency`, `dram_latency`, `wave_cycles` and shared bandwidths within the
[hardware scenarios](hardware.md), holding work fixed. Compare the same
consumer and input in every design. These scenarios provide sensitivity
bounds under stipulated service. They carry no statistical confidence.

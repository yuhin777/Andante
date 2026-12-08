# Physical compressed-KV requests

This optional path consumes untimed, **ordered** physical winner slots from
`Workload.addresses`. Each global query row lists its valid compressed slots
once, in the order consumed by attention. The caller validates row lengths,
distinct slots and request-local pool bounds in [software.py](software.py).
Verifying that a winner was causal requires its logical ID and page map.
The physical list alone does not prove causality. Without this input the
consumer retains the static footprint estimate described in
[software.md](software.md). Neither path reads timestamps.

## Layout and issue order

The pinned FlashInfer revision is
`4f3c43cf9029a5028fb0b8e039e91f75b44d6fee`. The source paths below are
relative to its [SM120 sparse MLA directory](https://github.com/flashinfer-ai/flashinfer/tree/4f3c43cf9029a5028fb0b8e039e91f75b44d6fee/include/flashinfer/attention/sparse_mla_sm120).

* `model/kv_cache_traits.cuh` defines DSV4. A tightly packed 64-token page
  has 1,168 sectors of 32 bytes. For slot $64p+i$, the first sector of
  its payload is $1168p+18i$. The first 14 sectors hold non-rotary data,
  the next four hold rotary values. The 8-byte scale word starts at byte
  $8(i \bmod 4)$ of sector $1168p+1152+\lfloor i/4\rfloor$.
* `kernels/fp8_prefill/prefill_mg.cuh` maps two adjacent H64 CTAs to the
  same row. Each CTA gathers one 64-entry panel at a time. The model uses
  the given row order, even when a resident wave cuts a CTA pair. A
  persistent consumer assigns one CTA per published request-local tile.
  It finishes both 32-head passes of a row before advancing to the next
  row. Short tiles stop contributing independently.
* `common/kv_cache_io.cuh::io_gather_scales` loads one 64-bit word per
  valid I/O lane. Four adjacent slots share a scale sector. Each 32-lane
  warp requests each such sector once. Different warps can request it
  again. Masked lanes use the separate zero row already charged by the
  consumer.
* The 448-byte bulk copy and `compute/q_rope.cuh` prefetch together read
  the 576-byte payload. `kernels/fp8_prefill/xv_rope_mma.cuh` reloads
  the 128 rotary bytes for both head groups together. The persistent
  design retains these values as described in [phases.md](phases.md).
  Rotary reads count unique sectors per CTA per phase. This idealizes
  intra-CTA caching of repeated sub-sector scalar loads.

## Cache and service

[engine.py](engine.py) exposes `Cache(size_bytes)` as an alias of
`gather.SectorCache`. Its `capacity` and `used` are in sectors.
`touch(tag, start, stop)` returns resident sectors in a dense half-open
interval and promotes the interval. Physical gathers use
`PhysicalGather.access(cache, first, last, ctas)` for the specified
half-open CTA wave. The two interfaces share one fully associative LRU
budget. Dense intervals can evict physical sectors and conversely.
Preparation provides only the volume of compressed appends, without the
destination page map. These writes consume capacity in a separate namespace.
This omits potential append-to-gather hits and avoids assuming appends
always populate the first physical pages.

One round groups corresponding panels of active CTAs. It looks up the
whole panel before replacement. For a run of $w$ sectors with $h$
resident and $r$ requests, the round charges $w-h$ misses,
$(r-1)(w-h)$ merged requests and $rh$ hits. The model promotes scales,
non-rotary runs and rotary runs in that order, breaking ties by first
appearance. Native XV probes the rotary runs again after replacement.
Cross-panel reuse must survive eviction. An ordered map stores one width
and age per physical run of 14, four or one sectors. Partial eviction
retains the remaining width. Every subsequent access covers that full
run, so the count recovers its exact sector overlap. This bounds cache
state by resident tokens and footer sectors, independently of total rows.
The data structure is checked against an explicit per-sector LRU in
[test_gather.py](test_gather.py).

`gather_reads`, `gather_misses`, `gather_hits` and `gather_merges` are
subtotals of the common service counters. `gather_scale_reads` and
`gather_rope_rereads` count issued sectors after the stated coalescing.
A scale sector without a neighboring sector in the same warp load and
aligned 128-byte line receives the engine's isolated-sector service.
A cold sector uses this DRAM classification only when every issuing
warp saw it isolated. This uses the existing scatter-bandwidth scenario.
The mapping from sector adjacency to achieved throughput remains a
hypothesis requiring independent validation.

`gather_payload_runs` counts forward contiguous payload runs in each
ordered list, ending at each page footer. `gather_page_distance` sums
absolute page-number changes and `gather_page_jumps` counts changes
larger than one. All three include repeated passes. These diagnostics
describe the supplied address order, independent of the timing estimate.
A bijective page permutation can change the latter two counters while
preserving every cache hit and warp transaction. The model predicts no
timing change in that case. No measured partition hash, TLB, page-walk
cost or DRAM row policy is available to justify a page-distance penalty.
The model also omits the bulk-copy eviction hint, relative CTA skew,
exact instruction arrival times and interference within an issue round.
Local-window traffic still uses the dense approximation. These limitations
matter when assessing locality sensitivity.

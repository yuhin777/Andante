# Evidence for modeling shared L2 traffic in V11

This design review separates the **addresses presented to L2**, the **new
transactions sent to memory**, and the **time needed to serve them**.
An accurate total time can hide an error in any one of the three. The
references below motivate tests and alternative models. Their cache
parameters and reported errors apply to the devices studied by the authors.
Source links identify public revisions inspected for this review, which
may differ from the code used to produce the papers.

## What to retain from analytical GPU models

[PPT-GPU-Mem, ICS 2020](https://laro.lanl.gov/esploro/outputs/conferenceProceeding/Fast-accurate-and-scalable-memory-modeling/9916369267303761)
compares reuse profiles built from one or several blocks.
[PPT-GPU, SC 2021](https://sc21.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap571.html)
uses instruction and memory traces for scalable performance prediction.
[AMALI, ISCA 2025](https://doi.org/10.1145/3695053.3731064)
targets LLM inference on GPUs. The two public memory modules share
substantial implementation detail. Agreement between them provides
little independent evidence about a cache policy.

| Operation | PPT-GPU | AMALI | Implication for Andante |
| --- | --- | --- | --- |
| Interleave traces by position and deduplicate line addresses within a warp | [Interleaving and coalescing](https://github.com/NMSU-PEARL/PPT-GPU/blob/0351db7b62007aed0752900eee98b3a2e4f753b0/src/memory_model.py#L23-L48) | [Interleaving and coalescing](https://github.com/ShihengCao/AMALi/blob/ba586f6206941877116fbf939d7cb5470b69ae74/src/memory_model.py#L23-L48) | Keep the distinction between combining lanes of one instruction and reusing a sector across independent clients. |
| Form a shared trace across SMs and collect a reuse profile for one kernel | [Shared profile](https://github.com/NMSU-PEARL/PPT-GPU/blob/0351db7b62007aed0752900eee98b3a2e4f753b0/src/memory_model.py#L376-L391) | [Shared profile](https://github.com/ShihengCao/AMALi/blob/ba586f6206941877116fbf939d7cb5470b69ae74/src/memory_model.py#L381-L397) | One trace per isolated kernel misses interference between a native grid and independent, paced DMA streams. Give them a common clock and persistent cache state. |
| Apply the estimated L2 miss fraction to global-memory transactions | [Transaction estimates](https://github.com/NMSU-PEARL/PPT-GPU/blob/0351db7b62007aed0752900eee98b3a2e4f753b0/src/memory_model.py#L429-L438) | [Transaction estimates](https://github.com/ShihengCao/AMALi/blob/ba586f6206941877116fbf939d7cb5470b69ae74/src/memory_model.py#L435-L444) | Validate read sectors, store traffic and writebacks separately. A missing tag and a new DRAM read need not coincide. |

**Check the hit function before adopting it.** For positive reuse
distance `d`, the [PPT-GPU estimator](https://github.com/NMSU-PEARL/PPT-GPU/blob/0351db7b62007aed0752900eee98b3a2e4f753b0/src/memory_model.py#L148-L172)
and [AMALI estimator](https://github.com/ShihengCao/AMALi/blob/ba586f6206941877116fbf939d7cb5470b69ae74/src/memory_model.py#L148-L178)
take the absolute distance from the associativity threshold before
applying a Gaussian tail function ([PPT-GPU helper](https://github.com/NMSU-PEARL/PPT-GPU/blob/0351db7b62007aed0752900eee98b3a2e4f753b0/src/helper_methods.py#L138-L139),
[AMALI helper](https://github.com/ShihengCao/AMALi/blob/ba586f6206941877116fbf939d7cb5470b69ae74/src/utils.py#L104-L105)).
Consider a synthetic cache with 1,024 lines and 16 ways. For uniformly
and independently mapped intervening lines, the number of conflicts in
the original line's set follows a binomial distribution. This gives a
simple cross-check for LRU with immediate fills.

```python
from math import comb, erf, sqrt

for d in (960, 2048):
    p = 16 / 1024
    mu = d * p
    z = abs(15 - mu) / sqrt(mu * (1 - p))
    approximate = (1 + erf(z / 1.41421)) / 2
    reference = sum(comb(d, i) * p**i * (1 - p)**(d - i) for i in range(16))
    print(d, approximate, reference)
```

The approximation rises from 0.5000 to 0.9988 while the binomial
probability falls from 0.5681 to 0.0006. This checks a conditional
probability in the linked implementations only. The effect on a workload
depends on its distance histogram. A simpler control counts distinct
intervening lines **in the same set**. Under LRU a previously filled
line survives when that count is below the number of ways. A sectored
cache still needs a validity check for the requested sector.

## How a detailed model distinguishes hits, merges and transfers

[Accel-Sim, ISCA 2020, sections IV–V and figure 4](https://people.ece.ubc.ca/~aamodt/publications/papers/accelsim.isca2020.pdf)
uses microbenchmarks to constrain unknown parameters and compares L2
reads, L2 read hits, DRAM reads and execution cycles separately. Its
[setup script](https://github.com/accel-sim/accel-sim-framework/blob/7ba54ded60c4ba0083410c37d22d719166acd6dc/gpu-simulator/setup_environment.sh#L65-L69)
selects the Accel-Sim fork of GPGPU-Sim by default. Useful implementation
checks from that backend follow.

* [Tag probes and replacement](https://github.com/accel-sim/gpgpu-sim_distribution/blob/4195dd4f229cbf03f4f38c49139ae94d01d23f03/src/gpgpu-sim/gpu-cache.cc#L252-L321)
  distinguish a valid hit, a reserved sector, an absent sector on a matching
  line, and failure to find a replaceable way. LRU and FIFO can produce
  different victims with exactly the same request stream.
* [Sector granularity](https://github.com/accel-sim/gpgpu-sim_distribution/blob/4195dd4f229cbf03f4f38c49139ae94d01d23f03/src/gpgpu-sim/gpu-cache.h#L691-L692)
  determines the [address tracked for an outstanding miss](https://github.com/accel-sim/gpgpu-sim_distribution/blob/4195dd4f229cbf03f4f38c49139ae94d01d23f03/src/gpgpu-sim/gpu-cache.h#L826-L828).
  A line tag can cover several independently fetched sectors.
* [Miss status holding register (MSHR) capacity](https://github.com/accel-sim/gpgpu-sim_distribution/blob/4195dd4f229cbf03f4f38c49139ae94d01d23f03/src/gpgpu-sim/gpu-cache.cc#L555-L573)
  limits both distinct outstanding addresses and requests per address.
  The [read path](https://github.com/accel-sim/gpgpu-sim_distribution/blob/4195dd4f229cbf03f4f38c49139ae94d01d23f03/src/gpgpu-sim/gpu-cache.cc#L1377-L1414)
  merges a waiter or enqueues a new downstream transaction. The
  [L2 fill path](https://github.com/accel-sim/gpgpu-sim_distribution/blob/4195dd4f229cbf03f4f38c49139ae94d01d23f03/src/gpgpu-sim/l2cache.cc#L547-L568)
  also checks port availability. A merged read can wait even though it
  adds zero DRAM bytes. A timing approximation that only merges reads
  within a delay interval leaves admission pressure unresolved.

## Experiments that discriminate among simpler models

| Question | Literature evidence | Suggested control |
| --- | --- | --- |
| Can the same addresses give different traffic? | [Li et al., ASPLOS 2017, sections 3–4](https://cfaed.tu-dresden.de/files/user/akumar/pdf/asplos_2017_final.pdf) exploit inter-CTA locality by clustering work on an SM. [CCWS, MICRO 2012, section 3.3](https://people.ece.ubc.ca/aamodt/publications/papers/tgrogers.micro2012.pdf) uses evicted tags to detect locality lost under competing wavefronts. Both focus on private GPU caches. | Hold the K base, footprint and reference count fixed while varying launch skew and Main ordering. Change replication separately. A change in replica count also changes the footprint. |
| Does a higher hit rate explain every speedup? | [Nugteren et al., HPCA 2014, section 4.4](https://cnugteren.github.io/downloads/Nugteren2014b.pdf) extend reuse analysis with outstanding requests. [Coordinated cache bypassing, HPCA 2015, figures 8–9](https://nicsefc.ee.tsinghua.edu.cn/nics_file/pdf/publications/2015/HPCA15_22.pdf) measures hit rate and pipeline stalls separately. Both study GPU L1. | Compare early and late same-sector repeats, same-line different-sector reads and forced evictions. Distinguish capacity from merge fan-in. Transfer no entry counts from these papers. |
| How much sampling is safe? | [UCP, MICRO 2006, sections 3.3–3.4](https://users.ece.northwestern.edu/~rjoseph/eecs453/papers/quereshi-micro2006.pdf) relates sampling error to variation across sets in a shared CPU cache monitor. | Select whole sets. Preserve all clients' accesses to each selected set. Compare small full runs against different sample fractions and seeds, including strided and skewed streams. Sampled sets alone cannot recover exact global queue occupancy. |
| Can contention occur below a bandwidth ceiling? | [PCCS, MICRO 2021, figure 2](https://yuanchaoxu6.github.io/files/MICRO2021.pdf) reports slowdown under sub-saturation on a heterogeneous SoC. [Elvinger et al., SoCC 2025, section 4.3](https://anakli.inf.ethz.ch/papers/gpu_interference_socc25.pdf) vary footprint and offered traffic separately on disjoint H100 SMs. | Vary working set at fixed traffic, then pressure at fixed working set. Keep measured residuals even when a bandwidth-only model predicts none. |

## Applying these controls to the shared heap

Use the [V10 tile schedule](../../sm120/model/heap.md#request-scheduling)
and the [physical layout](programming-model.md#prepared-inputs) to generate
ordered DMA accesses. Give each private request a separate history
identity. For Main, an ordered ID list supplies addresses only after the
physical mapping and head grouping are known. It leaves issue order,
scratch traffic, L1 filtering and store timing uncertain. Report any
traffic component supplied by an isolated counter as a calibration input.

Keep cache state between windows. Advance each trace cursor according
to the service actually delivered. A read admitted speculatively beyond
a window can evict another client's line too early. Halving the window
and swapping the order of simultaneous requests test this approximation.
Preserve [V10's single charge for isolated service](grid-service.md#independent-calibration).
On an unchanged isolated workload with feasible port demand, additional
contention delay should vanish. If the predicted bytes violate a port
floor, expose that discrepancy separately.

Retain fixed external traffic as a reference, immediate-fill LRU as a
locality control and delayed, mergeable fills as a timing hypothesis.
Rank them by held-out traffic, speed and cost separately. Include both
serial orders before attributing a change to overlap. Joint counters
identify only the total traffic of the measured range. Separate per-client
slowdowns and elapsed time remain necessary when one client finishes
well before the other.

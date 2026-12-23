# Compare Baseline and Andante on OpenBPU4

Use the [hardware and kernel comparison](../../../experiments/README.md#hardware-configuration)
and [workload contract](../workload-contract.md) for both implementations.
Each entry below includes its own run commands and output checks.

| Experiment | Scope |
| --- | --- |
| [E6 · Kernel performance](../../../experiments/level3-rtl/e6-verilator/README.md) | Six CSA requests at 18 Ki with 16 Main heads. Report total cycles and interior throughput. |
| [E7 · ASIC PPA](../../../experiments/level3-rtl/e7-asic/README.md) | Both complete clusters. Estimate energy over two CSA requests at 24 Ki with 16 Main heads. |
| [E8 · U250](../../../experiments/level3-rtl/e8-fpga/README.md) | Resources and timing for each image. Full-head, six-request streams on the same card. |

Both representative runs keep all 64 index heads. Compare ratios within
one workload and measurement window. Record the actual revision, input,
Main binary, service and head counts. Report only results from matched
runs. A gate replay and a board run have different clocks and memory service.

<details>
<summary>Engineering reference for finite diagnostics, workload selection and earlier runs</summary>

## Shared request shape

For Fast Iteration and Full Architecture Evaluation use two independent requests A and B. Each appends R = 4 causal rows to its own resident history. L counts original tokens including the suffix, Ki means 1,024 and row r sees `n = L − R + r + 1` tokens. Native and Folded generate fresh scores with all 64 D128 MXFP4 index heads, both ordered K64 steps and signed FP32 weights. Apply the [ranking rules](../../workloads.md#ranking-and-output-format) within each row's exclusive bound V. Never rank padding or supply preselected IDs.

Four rows are the minimum to give both cores one complete two-row Folded tile each. Core c scans rows `2c, 2c+1`. Native and Main own rows `c, c+2`. Two requests exercise cross-core publication, fill, one mixed launch and drain. They do not exercise repeated submission per core or measure an interior throughput interval.

## Fast Iteration

Choose the smallest relevant regression. Build both sets of [launch images](../../../openbpu4/kernels/README.md) from the same frozen inputs. Check the linked Main and the numerical oracle before comparing costs.

| Case | L | V | Selection | Active Main heads | Use for |
| --- | ---: | --- | --- | --- | --- |
| DeepSeek-V4-Flash CSA | 24 Ki | `floor(n/4)` | Top-512 compressed entries | 0–15 of 64 | Default for core scheduling, paged reuse, FP8 K32, correction and joins |
| dots3-note-prev BF16 | 14 Ki | `n` | Top-2048 tokens | 0–7 of 128 | Long lists, full-token selection, BF16 operand supply and storage changes |

For changes affecting both paths, check both. An Andante mixed replay against a host oracle can serve as a smoke test without a Native denominator. To compare costs, use Native and Andante with the same inputs and active heads under the [paired timing rules](#paired-replay). Keep every visit, conversion, wait and output for each active head. Check inactive output guards.

Keeping the full Indexer and reducing Main to 16 heads in CSA lowers RTL simulation and gate replay cost. It also brings the scan and Main windows close at a shorter context. Use those runs for scheduling, stage balance and [matched E7 activity](#physical-evidence). Report the active heads, window and simulator cost. Full Main shifts the balance toward longer contexts. Use full-head runs for complete-row performance and never scale energy or throughput by the head-count ratio.

### CSA diagnostic

Generate the full query and sink inputs in the original order and execute the first [two-batch cohort](../csa.md#work-and-launch-boundaries). Each D512 head visits 128 local positions then 512 compressed entries. Keep separate page tables, online softmax, PV, correction, sink, BF16 output and FP32 base-2 LSE. Use the same ordered arithmetic as the full case.

- Use the short four-row fixture with the [CSA seeds](#csa-fixtures), 16 MiB per request, 256 compressed page slots and compressed permutation `p ^ (p >> 1) ^ (129*j)`. The last row has 6,144 candidates. The resident Top-512 path fits.
- Gather each of ten tiles once per row for both M8 batches. Check 80 gathers, 160 M8 tile computations, 4,096 IDs, 65,536 BF16 results and 128 LSE values across the pair. Match the issuer and owner loop counts, including the last notification.
- This exercises reuse within a cohort. It misses the other three cohorts, their state resets, address changes, longer list lifetime, cache pressure and the large-history tiled Top-512 path. Keep a directed two-cohort check for handoff changes.

### BF16 diagnostic

Use the [dots3 fixture semantics](../../workloads.md#additional-sm120-fixtures). Preserve the non-sliding layer. Rescale the projected Q latent by `sqrt(5120/1024)` before its use in the fixture and RMS-normalize the 64-channel K tail before applying rotary embedding. Include the current token. Use ordered token IDs without expansion, a local window or a sink. Keep the BF16 consumer and the OpenBPU4 scheduling and service model.

- Each M8 processes 2,048 selected records in 32-token tiles. Carry FP32 QK feedback across 32 latent and four rotary BF16 K16 steps. Apply `1/sqrt(192)` to the resulting logit. Start the online maximum and denominator at `(−∞,0)`. Use unrounded FP32 masses for the denominator and round to BF16 for PV. V aliases the first 512 KV components. Start each tile PV from +0, apply two K16 steps and combine with the rescaled FP32 numerator. Multiply by the reciprocal of the safe denominator before BF16 output. Check 16,384 IDs and 32,768 BF16 outputs across the pair. There is no LSE output.
- Freeze the generated operands, maps and oracle before replay. Verify exact score bits, ordered IDs, support and gathers, then every active output against the BF16 fixture's FP32 reference with `atol=0.0015` and `rtol=0.015`. Check the exponential, reduction tree, MMA feedback and fused versus separately rounded updates independently. A prepared-input CPU sample alone cannot qualify the port.
- Allocate disjoint 32 MiB request arenas. Raw BF16 KV alone needs 15.75 MiB per request. Include index data, maps, padded scores, outputs and guards. Use the tiled Native Top-2048 selector. A row of IDs occupies 8 KiB. Reserve it outside live control and submission storage. Folded writes 32 KiB of IDs per request and Main reloads them. Charge all list moves, fences, layout copies and real KV reads. Check [storage and operand lifetimes](../sparse-attention.md#bf16-token-consumer).

### Selecting fast cases

The [balance targets](#choosing-the-point) guided the context search at fixed work per active head. Use CSA H32 to check handoff between cohorts and the dots3 case for BF16 arithmetic and longer lists. Check model-specific logic such as group expansion, tail handling and scaled K32 feedback with the corresponding [stream profile](#workload-matrix).

<a id="current-performance-workload"></a>

## Full Architecture Evaluation

Use the same point on [both arms](#paired-replay). The sweet spot tests how closely a Folded scan overlaps the complete V2 consumer of another request. Its result cannot establish average speedup over contexts, models or arrival patterns.

| Parameter | Shared by both runs |
| --- | --- |
| Layer | One fresh-index DeepSeek-V4-Flash CSA layer with fully prepared, resident history |
| Request shape | A and B each append R = 4 original suffix rows at final length L = 88 Ki = 90,112 original tokens |
| Indexer | 64 D128 heads, MXFP4, both ordered K64 stages, exact Top-512 and ordered logical IDs |
| Main Attention | All 64 D512 heads, 128 causal local visits followed by 512 selected compressed visits per head |
| Required work | Physical page translation and gather, QK, running online softmax across both pools, PV, correction, sink, BF16 output and FP32 LSE |

Use `V = min(L/4, floor(n/4))`. The four exclusive bounds are 22,527, 22,527, 22,527 and 22,528. Never rank padded lanes. Check all eight original rows, 4,096 selected IDs, 262,144 output elements and 512 LSE values per run. Preserve the [ranking rules](../../workloads.md#ranking-and-output-format), [mixed precision](../sparse-attention.md#mixed-precision) and [ordered arithmetic](../csa.md#ordered-arithmetic). In particular QK applies the footer to K, ordinary PV applies it to the masses, and rotary PV retains its BF16 sequence.

## Choosing the point

The fixed 88 Ki point probes overlap between an isolated Folded scan
and another request's Main. The context search used an analytical model of
the [two-batch kernel](../csa.md#work-and-launch-boundaries). Treat these
as selection criteria. Never tune the history length to a measured speedup.

- Measure Native score production through exact selection and local list readiness on the critical core of request q as `N_q`. The target was `(N_A + N_B) / T_native >= 0.50` including launches in the denominator.
- Measure the isolated Folded launch through successful writer join as `I_q`. Measure ID reload, attention and completion in the isolated consumer launch as `C_q`. The target was `0.8 <= I_B / C_A <= 1.25`. Include the reload once.
- At H=64 the [score pipeline](analysis.md) processes 16 keys per group. The 88 Ki point needs 1,408 groups per core. Account for drain, exposed stalls and [actual merge sizes](../../../openbpu4/test/folded/folded.py). Main processes four cohorts and ten tiles per cohort, with 40 gathers and 80 batch computations per row.

## Common build

Use [two cores](../../../openbpu4/rtl/core/openbpu4_cluster_top.sv), eight lanes, four active warp contexts per core, `DOT_P=2` and 128 KiB shared L2. Keep Main, external memory service, instrumentation and timing fixed. Select `ENABLE_FOLD=1` only for Andante. Both images include native K32, Direct Fetch and Vector.

Use the same [single-read synchronous Tag pipeline](../rtl_specs/cache/openbpu4_l2_cache.md#admission-and-synchronous-lookup) in both arms. In Andante the [Scoring and Top-K banks](README.md) reside in the Folded engine. Count the two shared K64 lanes once per core. Distinguish native K64 accepts from live Indexer issues, and report overlap with Main K16/K32 separately from time spent waiting for input or selecting IDs.

Keep the RTL manifest, pipeline stages, port counts, memory latency, read-during-write semantics and backpressure identical across ASIC and FPGA for a given build. Requalify both targets after changes to capacity or service.

Use the [absolute service model](../../../openbpu4/sim/absolute_service.h)
for the 64 B AXI interface. The service calendar advances in 5,000 ps
slots independently of the core period. AR, AW and W are sampled at the
first eligible core edge of slot `s` and blocked at `s mod 5 = 0`,
`s mod 7 = 1` and `s mod 3 = 2` respectively. Read responses become
eligible `3 + (7*RID mod 11)` slots after acceptance. B becomes eligible
`5 + (11*BID mod 23)` slots after pairing AW and W. Preserve arbitration,
ordering and backpressure across launches. Record the core period.
The [stream specialization](../../../experiments/level3-rtl/e12-kernel-performance/stream/service.py)
uses thirds of a picosecond for exactly 300 MHz. Keep this separate from
the paired simulator's integer 3,333 ps setting and the U250 memory system.

### CSA fixtures

See the [paired generator](../../../openbpu4/sim/fixture.cpp) and
[device layout](../../../openbpu4/kernels/csa/layout.h).

For both CSA cases keep the four-row generator order. For request index j in {0,1}, keep 32-bit index seed `0x56b362ed ^ (0x97531caf*j)` and consumer seed `0x82c57b97 ^ (0x31415926*j)`. Freeze hashes of both input arenas, maps, expected ordered IDs and reference outputs before timing. Use disjoint descriptors and histories. Each page contains 64 entries. Map absolute local page p to `(5*p+3+j) & 7`. Folded exports 8 KiB of IDs per request and the consumer reloads them. Native keeps its local list.

The full CSA fixture uses these bounds.

1. Enable all eight M8 batches with the four-row generator. Map compressed page p to `p ^ (p >> 1) ^ (257*j)`.
2. Reserve two nonoverlapping 32 MiB arenas. Check the request stride, descriptor bounds and address probes together. Reserve 512 physical compressed page slots at 37,376 B each for 352 live logical pages. The permutation can reach page 511. Allow 1,408 local map entries and eight physical local pages. Guard every region. Report allocation separately from transferred bytes.
3. A padded Native score row needs 90,112 B. Reserve a 128 KiB stride. The resident 12,288-key selector cannot cover this case. Start from the tiled exact histogram path, charge the padded score stores, every histogram and compaction read, spills and scratch, and retain the fastest qualified Native schedule. Count physical transactions in addition to useful payload.

## Paired replay

Use one finite pair per arm. Native runs request A followed by B.
Andante scans A, consumes A alongside scan B, then consumes B.
The linked Main must be byte-identical across consumer images.
Use the [release tags](../releases.md) to reproduce earlier architectures.

Start the clock at common configuration with prepared operands resident. Include every launch and its 32 KiB instruction preload. Join the entire A writer before reloading A. Join **both** jobs of the middle launch before consuming B. Stop after the last output, any required LSE, write responses, completion and status readback. Preserve a continuous clock and the same reset and cache policy across launches. Charge any extra preprocessing, format copies, scratch traffic, synchronization, retries and drain to the arm that needs them. Record any common preparation outside the interval and all additional storage. Do not give either arm a preselected list or a pretransposed cache.

### Performance checks

Let F be common configuration, U the Native launch and row overhead outside N and Main, and M the Native consumer without a Folded reload. With disjoint intervals use

```text
T_native = F + sum_q(U_q + N_q + M_q)
T_serial = F + I_A + C_A + I_B + C_B
T_mixed  = F + I_A + elapsed(consume A alongside scan B) + C_B
T_ideal  = F + I_A + max(C_A, I_B) + C_B
```

Use observed elapsed time for the middle interval. The ideal model assumes unchanged isolated service and complete overlap of the shorter stage. Report deviations, even if negative. Do not count concurrent intervals twice. Report pair makespan, time to A and B completion and, for full evaluation only, completed original rows per finite interval. A replenished stream would have an ideal interval of `max(I,C)` per request under identical service. Neither that bound nor half the pair time measures steady state.

Archive the following evidence under the main checkout's local E6 run ID.

- Record per-core stage boundaries and the critical path for score, selection, export, reload, gather, QK, softmax, PV, output and joins. Include startup and last correction in phase utilization. Report useful dot positions, dynamic warp instructions, wait reasons, merges, retries and concurrent activity.
- Count RF, SMEM, TMEM, L2 and external transactions and bytes, including discarded work and copies. Distinguish logical visits, distinct pages and allocated capacity. Record the build, service parameters, inputs, binaries, counters, simulator cost and hashes. Use 64-bit ticks and totals.
- Report Native over Andante for the matched scope. Separate predicted cycles, measured RTL cycles, achieved clocks, time, power and energy. Count all launches and charge any frequency loss. Keep idle-enabled, serialized, isolated and alternate Native schedules available to diagnose discrepancies without making them extra default performance runs.

## Extended Evaluation

The [E6 stream protocol](../../../experiments/level3-rtl/e12-kernel-performance/stream/)
uses independent requests and continuous service. The [board protocol](../../../experiments/level3-rtl/e14-fpga/stream/)
uses XRT. Keep simulated intervals, observed completions, board counters
and end-to-end host time in separate columns. For a six-request board
stream, record all six completion times. Report `4 / (C5 − C1)` for
the four interior intervals in seconds, together with each interval,
fill, drain and total elapsed time. A finite sample alone cannot
establish stationary throughput.

### Workload matrix

Use the [seven profiles](../workload-contract.md#work-and-coverage)
at R=4. Record actual Main and Indexer head counts, context length in
original tokens, request count, preparation boundary and device arithmetic.
Separate diagnostic partial-head runs, full-head runs and Index-only runs.
Index-only publishes complete lists to DDR on both arms. It excludes Main.

The [CPU shape enumerator](../../../openbpu4/test/folded/folded.py)
also retains the historical five-profile R=16 matrix at 8, 16 and 32 Ki.
Its 15 shapes exercise index coverage only.

## Physical evidence

**[E7 ASIC PPA](../../../experiments/level3-rtl/e7-asic/README.md)**
uses the [ASIC flow](../../../openbpu4/asic/README.md). Record the
workload and observation window for each estimate. Compare Native and
Andante over matched dual-core intervals, including idle logic. Separate
Index-only, paired end-to-end and local macro results. Report activity
coverage, clock, process corner, [private arrays](analysis.md#private-storage),
ports, gates, routing assumptions and leakage. Count each memory once.
Report off-chip energy and missing views separately. Claim energy per
completed request only for a complete window with the stated active heads.

**[E8 FPGA](../../../experiments/level3-rtl/e8-fpga/README.md)** checks
the same functional RTL with technology-specific mapping. Use the
[U250 guide](../../../openbpu4/fpga/README.md) for both 40 MHz compute
units. The 50 MHz out-of-context check does not set their runtime clocks.
Check Q slice addresses, candidate bank inference, mask read-before-overwrite
and first reuse. Record routed setup and hold, clock, resources, counters,
errors and readback. Board checks alone cannot establish ASIC energy.

</details>

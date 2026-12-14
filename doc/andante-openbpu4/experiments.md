# OpenBPU4 RTL performance experiments

This page defines the E12 workloads, timing rules and E13 activity window for OpenBPU4 and Andante-OpenBPU4. The [V2 specification](../openbpu4/v2/README.md) defines the proposed machine. The [workload contracts](../workloads.md) define the arithmetic. [Andante-SM120](../andante-sm120/README.md), RTX 5090 alignment and FPGA bring-up retain their own protocols.

| Stage | When to use it | What it establishes |
| --- | --- | --- |
| [Fast Iteration](#fast-iteration) | During V2 development, select the case that exercises the change | Correctness, stage costs and resource balance for the active heads |
| [Full Architecture Evaluation](#full-architecture-evaluation) | After V2 stabilizes, run the same complete CSA pair on four builds | Finite end-to-end performance and the matching E13 activity window |
| [Extended Evaluation](#extended-evaluation) | Later, with qualified consumers | Model coverage, context sensitivity and sustained throughput |

## Shared request shape

For Fast Iteration and Full Architecture Evaluation use two independent requests A and B. Each appends R = 4 causal rows to its own resident history. L counts original tokens including the suffix, Ki means 1,024 and row r sees `n = L − R + r + 1` tokens. Native and Folded generate fresh scores with all 64 D128 MXFP4 index heads, both ordered K64 steps and signed FP32 weights. Apply the [ranking rules](../workloads.md#ranking-and-output-format) within each row's exclusive bound V. Never rank padding or supply preselected IDs.

Four rows are the minimum to give both cores one complete two-row Folded tile each. Core c scans rows `2c, 2c+1`. Native and Main own rows `c, c+2`. Two requests exercise cross-core publication, fill, one mixed launch and drain. They do not exercise repeated submission per core or measure an interior throughput interval.

## Fast Iteration

Choose the smallest relevant regression. Running both cases on both arms for every change would consume most of the full V2 replay budget. Qualify the fixture and consumer before timing either case. The existing drivers do not implement these V2 replays.

| Case | L | V | Selection | Active Main heads | Use for |
| --- | ---: | --- | --- | --- | --- |
| DeepSeek-V4-Flash CSA | 24 Ki | `floor(n/4)` | Top-512 compressed entries | 0–15 of 64 | Default for core scheduling, paged reuse, FP8 K32, correction and joins |
| dots3-note-prev BF16 | 14 Ki | `n` | Top-2048 tokens | 0–7 of 128 | Long lists, full-token selection, BF16 operand supply and storage changes |

For changes affecting both paths, check both. A V2 Andante mixed replay against a host oracle can serve as a smoke test without a Native denominator. To compare costs, use V2 Native and V2 Andante with the same inputs and active heads under the [paired timing rules](#paired-replay). Use isolated stages as needed to check balance. Record the active head count and simulator wall time. **Partial heads cannot establish completed-row throughput, full-layer speedup or E13 power.** Keep every visit, conversion, wait and output for each active head. Check inactive output guards.

### CSA diagnostic

Generate the full query and sink inputs in the original order and execute the first [two-batch cohort](../openbpu4/v2/csa.md#work-and-launch-boundaries). Each D512 head visits 128 local positions then 512 compressed entries. Keep separate page tables, online softmax, PV, correction, sink, BF16 output and FP32 base-2 LSE. Use the same ordered arithmetic as the full case.

- Use the short four-row fixture with the [CSA seeds](#csa-fixtures), 16 MiB per request, 256 compressed page slots and compressed permutation `p ^ (p >> 1) ^ (129*j)`. The last row has 6,144 candidates. The resident Top-512 path fits.
- Gather each of ten tiles once per row for both M8 batches. Check 80 gathers, 160 M8 tile computations, 4,096 IDs, 65,536 BF16 results and 128 LSE values across the pair. Match the issuer and owner loop counts, including the last notification.
- This exercises reuse within a cohort. It misses the other three cohorts, their state resets, address changes, longer list lifetime, cache pressure and the large-history tiled Top-512 path. Keep a directed two-cohort check for handoff changes.

### BF16 diagnostic

Port the [dots3 fixture semantics](../workloads.md#additional-sm120-fixtures) to OpenBPU4. Preserve the non-sliding layer. Rescale the projected Q latent by `sqrt(5120/1024)` before its use in the fixture and RMS-normalize the 64-channel K tail before applying rotary embedding. Include the current token. Use ordered token IDs without expansion, a local window or a sink. Do not substitute the unqualified FP8 consumer or import SM120 concurrency, GPU head partitions or timing.

- Each M8 processes 2,048 selected records in 32-token tiles. Carry FP32 QK feedback across 32 latent and four rotary BF16 K16 steps. Apply `1/sqrt(192)` to the resulting logit. Start the online maximum and denominator at `(−∞,0)`. Use unrounded FP32 masses for the denominator and round to BF16 for PV. V aliases the first 512 KV components. Start each tile PV from +0, apply two K16 steps and combine with the rescaled FP32 numerator. Multiply by the reciprocal of the safe denominator before BF16 output. Check 16,384 IDs and 32,768 BF16 outputs across the pair. There is no LSE output.
- Freeze the generated operands, maps and oracle before replay. Verify exact score bits, ordered IDs, support and gathers, then every active output against the BF16 fixture's FP32 reference with `atol=0.0015` and `rtol=0.015`. Check the exponential, reduction tree, MMA feedback and fused versus separately rounded updates independently. A prepared-input CPU sample alone cannot qualify the port.
- Allocate disjoint 32 MiB request arenas. Raw BF16 KV alone needs 15.75 MiB per request. Include index data, maps, padded scores, outputs and guards. Use the tiled Native Top-2048 selector. A row of IDs occupies 8 KiB. Reserve it outside live control and submission storage. Folded writes 32 KiB of IDs per request and Main reloads them. Charge all list moves, fences, layout copies and real KV reads. Check [storage and operand lifetimes](../openbpu4/sparse-attention.md#bf16-token-consumer) before enabling this case.

### Selecting fast cases

The [balance targets](#choosing-the-point) guided the context search at fixed work per active head. The selected cases trade proximity to the crossing for short replay time, coverage and margin under slower Main service. Keep the chosen lengths fixed across arms. The CSA case reuses a four-row RTL calibration point and retains the smallest complete V2 cohort. The BF16 case exercises a longer list and a different precision without a new scaled FP8 dot. Keep H=32 in directed regression. Kimi largely duplicates the BF16 consumer. A.X-K2 and Mistral need independent scaled K32 feedback and PV scaling checks. GLM also requires group expansion and arbitrary scales.

Local E12 record `20261214-openbpu4-quick-seven` retains the seven-model CPU screen, selection traces, host checks and cost estimates. These predictions guide regression choice. They are not V2 RTL measurements.

<a id="current-performance-workload"></a>

## Full Architecture Evaluation

Freeze the following point across all [four arms](#paired-replay). The sweet spot tests how closely a Folded scan overlaps the complete V2 consumer of another request. Its result cannot establish average speedup over contexts, models or arrival patterns.

| Parameter | Shared by all four runs |
| --- | --- |
| Layer | One fresh-index DeepSeek-V4-Flash CSA layer with fully prepared, resident history |
| Request shape | A and B each append R = 4 original suffix rows at final length L = 88 Ki = 90,112 original tokens |
| Indexer | 64 D128 heads, MXFP4, both ordered K64 stages, exact Top-512 and ordered logical IDs |
| Main Attention | All 64 D512 heads, 128 causal local visits followed by 512 selected compressed visits per head |
| Required work | Physical page translation and gather, QK, running online softmax across both pools, PV, correction, sink, BF16 output and FP32 LSE |

Use `V = min(L/4, floor(n/4))`. The four exclusive bounds are 22,527, 22,527, 22,527 and 22,528. Never rank padded lanes. Check all eight original rows, 4,096 selected IDs, 262,144 output elements and 512 LSE values per run. Preserve the [ranking rules](../workloads.md#ranking-and-output-format), [mixed precision](../openbpu4/sparse-attention.md#mixed-precision) and [ordered arithmetic](../openbpu4/v2/csa.md#ordered-arithmetic). In particular QK applies the footer to K, ordinary PV applies it to the masses, and rotary PV retains its BF16 sequence.

## Choosing the point

The full CSA length was selected using the CPU model of the optimized [V2 two-batch kernel](../openbpu4/v2/csa.md#work-and-launch-boundaries) with fixed inputs and seeds. Use the same balance targets to diagnose fast cases. The nearest-crossing rule and projection below apply only to full CSA. If later counters miss a target, report the miss with its cause. Do not pick a different length for a slower arm, drop heads or tune the point to observed speedup.

- Let `N_q` be Native score production plus exact selection through local list readiness, on the critical core of request q. Target `(N_A + N_B) / T_native >= 0.50`. The denominator is the complete two-request Native interval, including launch costs.
- Let `I_q` include the isolated Folded launch through the successful writer join. Let `C_q` include the isolated consumer launch, ID reload D, attention and completion. Target `0.8 <= I_B / C_A <= 1.25`. For full CSA minimize `abs(log(I_B / C_A))` among eligible neighbours of the crossing on the whole-Ki grid. Break a tie toward the smaller context. D is already inside C.
- For H = 64 the [group service](analysis.md) is 2,170 clocks for each 16-key group including drain. Use `G_c = ceil(max(V[2c], V[2c+1])/16)`. Price `I` from the maximum over cores of `2170 * G_c + merge clocks` plus exposed setup, input stalls and retirement. Use [actual score ranks and merge sizes](../../test/openbpu4_andante/folded.py). The full CSA shape has 1,408 groups per core. For an initial crossing extrapolate the mean critical merge cost linearly in log context from the two archived four-row lengths, then replace it with the CPU merge sequence at each neighbouring length. A product count alone misses selection and B retirement.
- Estimate C from the V2 K32 schedule with two resident M8 batches per cohort. There are four cohorts, ten tiles per cohort, 40 gathers and 80 batch computations per row. Increasing L changes index service and page locality. It leaves the 640 visits per head unchanged. Scale per-row work separately from per-launch work, vary only the gather term with locality and subtract hidden preparation and softmax once.
- Fit score and selection separately against original tokens using the archived two-helper Native tiled runs at 24 and 48 Ki. Check the histogram passes using the candidate inputs. Recheck against an ideal dot floor and a faster Native selector. Use isolated serial stages to estimate balance, then price contention in the joint launch. Neither the earlier head-count heuristic nor revision 1 BF16 timing enters this calculation.

For a reproducible estimate let x be L in Ki and use the isolated serial V2 projection at R=16, with `P32` the total paired consumer work and `g16`, `g32` the corresponding gather spans at 16 and 32 Ki. The projected per-request consumer time is

```text
C(x) = consumer launch overhead + (P32 + (g32 - g16) * log2(x/32)) / 8
```

The divisor converts the work for 32 original rows across two consumer launches into the work for four rows. Use the mean four-row residuals for launch overhead after removing the priced work. Round the overhead estimates to whole clocks. Treat the locality slope as an assumption. Check flat gather cost and slower V2 service at the same chosen length. For the Native share use the Native projection with its own gather term and local list.

The local E12 calibration record `20261214-openbpu4-sweet-spot` retains the input hashes, CPU checks, neighbour comparison, stage estimates, sensitivity and simulation budget. These are planning estimates. No V2 RTL timing or physical result is implied.

## Common build

Use [two cores](../../rtl/openbpu4/baseline/openbpu4_cluster_top.sv), eight lanes, eight warps per core, `DOT_P=2` and 128 KiB shared L2. Within a version use the same base core, Main binary, memory service, instrumentation and timing rules. The Andante build adds one [Folded engine](proposal.md) per core with its own [capability](supported_instructions.md#capability-and-instruction), storage and ports. In the Folded reference harness set `ENABLE_FOLD=1` for Andante and zero for Native. Keep the one-row revision 1 extension disabled. For full CSA use the complete V1 consumer and the same K32 path in both V2 arms. V1 may widen operands for K16 on the bounded fixture only after verifying both K32 feedback values for every ordinary PV reduction on the frozen inputs. Otherwise use [exact emulation](../openbpu4/sparse-attention.md#mixed-precision) and charge its cost. A match on this fixture establishes no general K16 equivalence.

Keep the RTL manifest, pipeline stages, port counts, memory latency, read-during-write semantics and backpressure identical across ASIC and FPGA for a given build. Requalify both targets after changes to capacity or service.

At the common reference clock use the same cold start and continuous 64 B AXI service. In the normal harness AR, AW and W are blocked at `t mod 5 = 0`, `t mod 7 = 1` and `t mod 3 = 2` respectively. Read responses become eligible after `3 + (7*RID mod 11)` ticks. B becomes eligible `5 + (11*BID mod 23)` ticks after pairing AW and W. Keep response ordering, arbitration and outstanding limits identical. At different achieved clocks preserve external latency and bandwidth in absolute time or label the comparison as common-clock only.

### CSA fixtures

Use the [Folded E12 harness at cb82ece](https://github.com/yuhin777/Andante/blob/cb82eced14d7f658d8d74329e48268a676628ce3/experiments/level3-rtl/e12-kernel-performance/folded/README.md) as a reference. **Full evaluation needs a larger fixture.** Its historical four-row image defaults to one M8 batch. Its full-head profile has different row and length limits.

For both CSA cases keep the four-row generator order. For request index j in {0,1}, keep 32-bit index seed `0x56b362ed ^ (0x97531caf*j)` and consumer seed `0x82c57b97 ^ (0x31415926*j)`. Freeze hashes of both input arenas, maps, expected ordered IDs and reference outputs before timing. Use disjoint descriptors and histories. Each page contains 64 entries. Map absolute local page p to `(5*p+3+j) & 7`. Folded exports 8 KiB of IDs per request and the consumer reloads them. Native keeps its local list.

For full CSA only, make the following changes.

1. Enable all eight M8 batches with the four-row generator. Map compressed page p to `p ^ (p >> 1) ^ (257*j)`.
2. Reserve two nonoverlapping 32 MiB arenas. Widen the host image, request stride, code constants, descriptor checks, address probes and timeout together. Reserve 512 physical compressed page slots at 37,376 B each for 352 live logical pages. The permutation can reach page 511. Allow 1,408 local map entries and eight physical local pages. Guard every region. Report allocation separately from transferred bytes.
3. A padded Native score row needs 90,112 B. Reserve a 128 KiB stride. The resident 12,288-key selector cannot cover this case. Start from the tiled exact histogram path, charge the padded score stores, every histogram and compaction read, spills and scratch, and retain the fastest qualified Native schedule. Count physical transactions in addition to useful payload.

## Paired replay

Once the fixture, correctness gates and RTL are ready, run **one finite pair per arm** for full evaluation. Fast diagnostics use the corresponding V2 schedules on their active heads.

| Arm | Request order | Main consumer |
| --- | --- | --- |
| V1 Native | Native A, then Native B | V1 |
| V1 Andante | Scan A, then consume A alongside scan B, then consume B | V1 |
| V2 Native | Native A, then Native B | V2 |
| V2 Andante | Scan A, then consume A alongside scan B, then consume B | V2 |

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

Archive the following evidence under the main checkout's local E12 run ID.

- Record per-core stage boundaries and the critical path for score, selection, export, reload, gather, QK, softmax, PV, output and joins. Include startup and last correction in phase utilization. Report useful dot positions, dynamic warp instructions, wait reasons, merges, retries and concurrent activity.
- Count RF, SMEM, TMEM, L2 and external transactions and bytes, including discarded work and copies. Distinguish logical visits, distinct pages and allocated capacity. Record the build, service parameters, inputs, binaries, counters, simulator cost and hashes. Use 64-bit ticks and totals.
- For full evaluation report Native over Andante within each version and V1 over V2 for like schedules. Separate predicted cycles, measured RTL cycles, achieved clocks, time, power and energy. Count all launches and charge any frequency loss. Keep idle-enabled, serialized, isolated and alternate Native schedules available to diagnose discrepancies without making them extra default performance runs.

## Short kernels for simulation

Keep [E10 correctness](../../experiments/level3-rtl/e10-verification/README.md) and [E11 timing](../../experiments/level3-rtl/e11-subsystem-timing/README.md) independent of the timing budget. Require the [verification gates](verification.md) on scores, both K64 boundaries, ties, ordered IDs, physical visits, intermediate rounding, every required head and any LSE. Retain odd and empty rows, group tails, capped history, Top-2,048, sink-only inputs, bank and memory stalls, publication faults and first legal reuse. Check H=32 and H=64, including all ties at V=1,024 and 1,025 with k=512. Contrast a terminal merge with a required nonfinal pause. Exercise refill around 64, 68 and 128 clocks per K line with concurrent TMA and blocked ID stores. Use a small multi-tile case such as R=8 to force a second submission per core and delayed writer retirement.

The [short generator](../../experiments/level3-rtl/e12-kernel-performance/short/README.md) used a constant final-row ratio of compressed candidates to active heads. Its 24 Ki / 8, 48 Ki / 16 and 192 Ki / 64 shapes were sizing examples. Archived four-row Folded runs at 24 and 48 Ki used **eight** Main heads at both lengths with paged mixed precision. They can calibrate scan service and launch overhead. For V2, two M8 batches exercise cohort reuse. Partial consumers cannot support completed-row performance claims.

The [revision 1 CSA harness](../../experiments/level3-rtl/e12-kernel-performance/csa/README.md#measure-latency-and-interior-intervals) used a one-row indexer and a 16-head BF16 batch at 48 Ki for [interval diagnostics](model.md#interior-interval-at-48-ki). Its timing model is specific to that implementation.

## Extended Evaluation

Defer complete non-CSA consumers, longer histories, context and sensitivity sweeps and sustained-throughput studies until the base architecture stabilizes. The [additional SM120 fixtures](../workloads.md#additional-sm120-fixtures) have their own protocol. Neither the dots3 diagnostic nor the A.X-K2 feasibility study expands the historical RTL matrix.

### Workload matrix

Retain the historical R=16 matrix at final lengths 8, 16 and 32 Ki as regression evidence and a **deferred extension**. It gives each core four Folded submissions, exercising repeated ownership, polling and startup amortization. The archived 15 combinations cover single-request **index-only** replay. Full two-request, 64-head Main replay covered CSA at those three lengths with Native, enabled-idle, serial and mixed schedules. Do not infer five full consumer implementations from the index coverage.

| Profile | D128 index heads | k | Exclusive bound V | Consumer when qualified |
| --- | ---: | ---: | --- | --- |
| GLM | 32 | 512 | `n//4` | Expand four-token groups and append the tail |
| DeepSeek CSA | 64 | 512 | `min(prepared_entries,n//4)` | Distinct local and compressed pools, sink and LSE |
| ERNIE | 64 | 2,048 | `max(0,n−128)` | Append the local window exactly once |
| Kimi | 32 | 2,048 | `n` | Share IDs across 96 attention heads |
| Mistral | 32 | 2,048 | `n` | Full-index layer with original latent KV precision |

The [CPU shape enumerator](../../test/openbpu4_andante/folded.py) retains this coverage. For a throughput claim demonstrate a plateau at matched active counts with warm-up, interior samples, residency and final drain recorded separately. Keep capacity-limited runs labeled.

## Physical evidence

**[E13 ASIC PPA](../../experiments/level3-rtl/e13-ppa/README.md)** uses only the [full evaluation](#full-architecture-evaluation) for four-arm activity and performance. Exclude Fast Iteration traces from this comparison. Use the [ASAP7 and Modified NeuroSim flow](https://github.com/yuhin777/Andante/blob/e89ae26357a822a410c1cf9952110e4e87002d2c/experiments/level3-rtl/e13-ppa/asap7/README.md) to compare matched logic and memory estimates with explicit PVT, clocks, activity coverage and macro assumptions. Count the [private arrays](analysis.md#private-storage), ports, copies, register stages, routing, clock trees, L2 changes and leakage. Avoid double counting replaced memories. Report area once per netlist, achieved timing, common-clock cycles, power, energy per completed row, throughput per area and throughput per watt. Separate off-chip energy and missing views. A previous activity window cannot qualify V2.

**[E14 FPGA](../../experiments/level3-rtl/e14-fpga/README.md)** checks the same functional RTL, storage contracts and protocol with technology-specific mapping. Verify the Native control and one engine before both engines. Check four Q slices at the same head address, candidate bank inference, mask read-before-overwrite and first reuse. Record post-route setup and hold, clock, resources, counters, errors and readback. Treat 50 MHz as a target. Directed board checks do not establish E12 performance or SRAM-CIM cost.

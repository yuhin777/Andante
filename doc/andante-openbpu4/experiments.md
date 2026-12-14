# OpenBPU4 RTL performance experiments

This page defines the **only current E12 performance workload** for OpenBPU4 and Andante-OpenBPU4, including the activity window for E13. It is a proposal pending confirmation. The [V2 specification](../openbpu4/v2/README.md) defines the target machine. The [workload contracts](../workloads.md) define correctness. [Andante-SM120](../andante-sm120/README.md), GPU alignment and board bring-up keep their own protocols.

## Current performance workload

The sweet spot is the context length where a Folded scan and the **complete** V2 consumer of another request take about the same time. Measure their actual overlap there. A result here describes that point only. It cannot establish average speedup over contexts, models or arrival patterns.

| Parameter | Shared by all four runs |
| --- | --- |
| Layer | One fresh-index DeepSeek-V4-Flash CSA layer with fully prepared, resident history |
| Request shape | Two independent requests A and B. Each appends R = 4 original suffix rows at final length L = 88 Ki = 90,112 original tokens |
| Indexer | 64 D128 heads, MXFP4, both ordered K64 stages, exact Top-512 and ordered logical IDs |
| Main Attention | All 64 D512 heads, 128 causal local visits followed by 512 selected compressed visits per head |
| Required work | Physical page translation and gather, QK, running online softmax across both pools, PV, correction, sink, BF16 output and FP32 LSE |

Ki means 1,024. For zero-based row r use `n = L − R + r + 1` and `V = min(L/4, floor(n/4))`. The four exclusive bounds are 22,527, 22,527, 22,527 and 22,528. Never rank padded lanes. Check all eight original rows, 4,096 selected IDs, 262,144 output elements and 512 LSE values per run. Preserve the [ranking rules](../workloads.md#ranking-and-output-format), [mixed precision](../openbpu4/sparse-attention.md#mixed-precision) and [ordered arithmetic](../openbpu4/v2/csa.md#ordered-arithmetic). In particular QK applies the footer to K, ordinary PV applies it to the masses, and rotary PV retains its BF16 sequence.

Four rows are the minimum to give **both cores one complete two-row Folded tile**. Core c scans rows `2c, 2c+1`. Native and the consumer own rows `c, c+2`. Two requests give exactly one mixed launch plus fill and drain. This exercises both writers, cross-core publication, full-length selection, both consumer rows per core and every head. It omits repeated tile submission on a busy engine and cannot provide an interior throughput sample. Keep those tests separate.

## Choosing the point

Use the optimized [V2 two-batch kernel](../openbpu4/v2/csa.md#work-and-launch-boundaries) to choose L before comparing the four arms. Fix everything else, including the seeds. After confirmation freeze this workload once. If later counters miss a target, report the miss with its cause. Do not pick a different length for a slower arm, drop heads or tune the point to observed speedup.

- Let `N_q` be Native score production plus exact selection through local list readiness, on the critical core of request q. Target `(N_A + N_B) / T_native >= 0.50`. The denominator is the complete two-request Native interval, including launch costs.
- Let `I_q` include the isolated Folded launch through the successful writer join. Let `C_q` include the isolated consumer launch, ID reload D, attention and completion. Target `0.8 <= I_B / C_A <= 1.25`. Minimize `abs(log(I_B / C_A))` among eligible neighbours of the crossing on the whole-Ki grid. Break a tie toward the smaller context. D is already inside C.
- For H = 64 the [group service](analysis.md) is 2,170 clocks for each 16-key group including drain. Use `G_c = ceil(max(V[2c], V[2c+1])/16)`. Price `I` from the maximum over cores of `2170 * G_c + merge clocks` plus exposed setup, input stalls and retirement. Use [actual score ranks and merge sizes](../../test/openbpu4_andante/folded.py). The chosen shape has 1,408 groups per core. For an initial crossing extrapolate the mean critical merge cost linearly in log context from the two archived four-row lengths, then replace it with the CPU merge sequence at each neighbouring length. A product count alone misses selection and B retirement.
- Estimate C from the V2 K32 schedule with two resident M8 batches per cohort. There are four cohorts, ten tiles per cohort, 40 gathers and 80 batch computations per row. Increasing L changes index service and page locality. It leaves the 640 visits per head unchanged. Scale per-row work separately from per-launch work, vary only the gather term with locality and subtract hidden preparation and softmax once.
- Fit score and selection separately against original tokens using the archived two-helper Native tiled runs at 24 and 48 Ki. Check the histogram passes using the candidate inputs. Recheck against an ideal dot floor and a faster Native selector. Use isolated serial stages to estimate balance, then price contention in the joint launch. Neither the earlier head-count heuristic nor revision 1 BF16 timing enters this calculation.

For a reproducible estimate let x be L in Ki and use the isolated serial V2 projection at R=16, with `P32` the total paired consumer work and `g16`, `g32` the corresponding gather spans at 16 and 32 Ki. The projected per-request consumer time is

```text
C(x) = consumer launch overhead + (P32 + (g32 - g16) * log2(x/32)) / 8
```

The divisor converts the work for 32 original rows across two consumer launches into the work for four rows. Use the mean four-row residuals for launch overhead after removing the priced work. Round the overhead estimates to whole clocks. Treat the locality slope as an assumption. Check flat gather cost and slower V2 service at the same chosen length. For the Native share use the Native projection with its own gather term and local list.

The local E12 calibration record `20261214-openbpu4-sweet-spot` retains the input hashes, CPU checks, neighbour comparison, stage estimates, sensitivity and simulation budget. These are planning estimates. No V2 RTL timing or physical result is implied.

## Common build

Use [two cores](../../rtl/openbpu4/baseline/openbpu4_cluster_top.sv), eight lanes, eight warps per core, `DOT_P=2` and 128 KiB shared L2. Within a version use the same base core, Main binary, memory service, instrumentation and timing rules. The Andante build adds one [Folded engine](proposal.md) per core with its own [capability](supported_instructions.md#capability-and-instruction), storage and ports. In the Folded reference harness set `ENABLE_FOLD=1` for Andante and zero for Native. Keep the one-row revision 1 extension disabled. Preserve V1's complete consumer and use V2's K32 path in both V2 arms.

Keep the RTL manifest, pipeline stages, port counts, memory latency, read-during-write semantics and backpressure identical across ASIC and FPGA for a given build. Requalify both targets after changes to capacity or service.

Use the [Folded E12 harness at cb82ece](https://github.com/yuhin777/Andante/blob/cb82eced14d7f658d8d74329e48268a676628ce3/experiments/level3-rtl/e12-kernel-performance/folded/README.md) as a reference. **It needs a larger fixture before this point can run.** Its historical four-row image defaults to one M8 batch. Its full-head profile has different row and length limits.

1. Retain the four-row generator order and use all eight M8 batches. For request index j in {0,1}, keep 32-bit index seed `0x56b362ed ^ (0x97531caf*j)` and consumer seed `0x82c57b97 ^ (0x31415926*j)`. Freeze hashes of both input arenas, maps, expected ordered IDs and reference outputs before timing. Use disjoint descriptors and histories. For logical page p use local `(5*p+3+j) & 7` and compressed `p ^ (p >> 1) ^ (257*j)`. Index the local table by absolute page number. Each page contains 64 entries.
2. Reserve two nonoverlapping 32 MiB arenas. Widen the host image, request stride, code constants, descriptor checks, address probes and timeout together. Reserve 512 physical compressed page slots at 37,376 B each for 352 live logical pages. The permutation can reach page 511. Allow 1,408 local map entries and eight physical local pages. Guard every region. Report allocation separately from transferred bytes.
3. A padded Native score row needs 90,112 B. Reserve a 128 KiB stride. The resident 12,288-key selector cannot cover this case. Start from the tiled exact histogram path, charge the padded score stores, every histogram and compaction read, spills and scratch, and retain the fastest qualified Native schedule. Folded exports 8 KiB of IDs per request and the consumer reloads them. Native keeps its local list. Count physical transactions in addition to useful payload.
4. At the common reference clock use the same cold start and continuous 64 B AXI service. In the normal harness AR, AW and W are blocked at `t mod 5 = 0`, `t mod 7 = 1` and `t mod 3 = 2` respectively. Read responses become eligible after `3 + (7*RID mod 11)` ticks. B becomes eligible `5 + (11*BID mod 23)` ticks after pairing AW and W. Keep response ordering, arbitration and outstanding limits identical. At different achieved clocks preserve external latency and bandwidth in absolute time or label the comparison as common-clock only.

## Paired replay

The current phase covers CPU calibration and specification only. Once the fixture, correctness gates and RTL are ready, budget **one finite pair per arm**.

| Arm | Request order | Main consumer |
| --- | --- | --- |
| V1 Native | Native A, then Native B | V1 |
| V1 Andante | Scan A, then consume A alongside scan B, then consume B | V1 |
| V2 Native | Native A, then Native B | V2 |
| V2 Andante | Scan A, then consume A alongside scan B, then consume B | V2 |

Start the clock at common configuration with prepared operands resident. Include every launch and its 32 KiB instruction preload. Join the entire A writer before reloading A. Join **both** jobs of the middle launch before consuming B. Stop after the last output, LSE, write responses, completion and status readback. Preserve a continuous clock and the same reset and cache policy across launches. Charge any extra preprocessing, format copies, scratch traffic, synchronization, retries and drain to the arm that needs them. Record any common preparation outside the interval and all additional storage. Do not give either arm a preselected list or a pretransposed cache.

### Performance checks

Let F be common configuration, U the Native launch and row overhead outside N and Main, and M the Native consumer without a Folded reload. With disjoint intervals use

```text
T_native = F + sum_q(U_q + N_q + M_q)
T_serial = F + I_A + C_A + I_B + C_B
T_mixed  = F + I_A + elapsed(consume A alongside scan B) + C_B
T_ideal  = F + I_A + max(C_A, I_B) + C_B
```

Use observed elapsed time for the middle interval. The ideal model assumes unchanged isolated service and complete overlap of the shorter stage. Report deviations, even if negative. Do not count concurrent intervals twice. Report pair makespan, time to A and B completion and completed original rows per finite interval. A replenished stream would have an ideal interval of `max(I,C)` per request under identical service. Neither that bound nor half the pair time measures steady state.

Archive the following evidence under the main checkout's local E12 run ID.

- Record per-core stage boundaries and the critical path for score, selection, export, reload, gather, QK, softmax, PV, output and joins. Include startup and last correction in phase utilization. Report useful dot positions, dynamic warp instructions, wait reasons, merges, retries and concurrent activity.
- Count RF, SMEM, TMEM, L2 and external transactions and bytes, including discarded work and copies. Distinguish logical visits, distinct pages and allocated capacity. Record the build, service parameters, inputs, binaries, counters, simulator cost and hashes. Use 64-bit ticks and totals.
- Report Native over Andante within each version and V1 over V2 for like schedules. Separate predicted cycles, measured RTL cycles, achieved clocks, time, power and energy. Count all launches and charge any frequency loss. Keep idle-enabled, serialized, isolated and alternate Native schedules available to diagnose discrepancies without making them extra default performance runs.

## Short kernels for simulation

Keep [E10 correctness](../../experiments/level3-rtl/e10-verification/README.md) and [E11 timing](../../experiments/level3-rtl/e11-subsystem-timing/README.md) independent of the timing budget. Require the [verification gates](verification.md) on scores, both K64 boundaries, ties, ordered IDs, physical visits, intermediate rounding, every head and LSE. Retain odd and empty rows, group tails, capped history, Top-2,048, sink-only inputs, bank and memory stalls, publication faults and first legal reuse. Check H=32 and H=64, including all ties at V=1,024 and 1,025 with k=512. Contrast a terminal merge with a required nonfinal pause. Exercise refill around 64, 68 and 128 clocks per K line with concurrent TMA and blocked ID stores. Use a small multi-tile case such as R=8 to force a second submission per core and delayed writer retirement.

The [short generator](../../experiments/level3-rtl/e12-kernel-performance/short/README.md) used a constant final-row ratio of compressed candidates to active heads. Its 24 Ki / 8, 48 Ki / 16 and 192 Ki / 64 shapes were sizing examples. Archived four-row Folded runs at 24 and 48 Ki used **eight** Main heads at both lengths with paged mixed precision. They can calibrate scan service and launch overhead. For V2, two M8 batches exercise cohort reuse. Partial consumers cannot support completed-row performance claims.

The [revision 1 CSA harness](../../experiments/level3-rtl/e12-kernel-performance/csa/README.md#measure-latency-and-interior-intervals) used a one-row indexer and a 16-head BF16 batch at 48 Ki for [interval diagnostics](model.md#interior-interval-at-48-ki). Its timing model is specific to that implementation.

## Workload matrix

Retain the historical R=16 matrix at final lengths 8, 16 and 32 Ki as regression evidence and a **deferred extension**. It gives each core four Folded submissions, exercising repeated ownership, polling and startup amortization. The archived 15 combinations cover single-request **index-only** replay. Full two-request, 64-head Main replay covered CSA at those three lengths with Native, enabled-idle, serial and mixed schedules. Do not infer five full consumer implementations from the index coverage.

| Profile | D128 index heads | k | Exclusive bound V | Consumer when qualified |
| --- | ---: | ---: | --- | --- |
| GLM | 32 | 512 | `n//4` | Expand four-token groups and append the tail |
| DeepSeek CSA | 64 | 512 | `min(prepared_entries,n//4)` | Distinct local and compressed pools, sink and LSE |
| ERNIE | 64 | 2,048 | `max(0,n−128)` | Append the local window exactly once |
| Kimi | 32 | 2,048 | `n` | Share IDs across 96 attention heads |
| Mistral | 32 | 2,048 | `n` | Full-index layer with original latent KV precision |

The [CPU shape enumerator](../../test/openbpu4_andante/folded.py) retains this coverage. Resume additional models, length sweeps, long-context stress, broad sensitivity and replenished throughput only after V2 stabilizes. For a throughput claim demonstrate a plateau at matched active counts with warm-up, interior samples, residency and final drain recorded separately. Keep capacity-limited runs labeled.

## Physical evidence

**[E13 ASIC PPA](../../experiments/level3-rtl/e13-ppa/README.md)** uses the same four arms and complete timed work when activity is available. Use the [ASAP7 and Modified NeuroSim flow](https://github.com/yuhin777/Andante/blob/e89ae26357a822a410c1cf9952110e4e87002d2c/experiments/level3-rtl/e13-ppa/asap7/README.md) to compare matched logic and memory estimates with explicit PVT, clocks, activity coverage and macro assumptions. Count the [private arrays](analysis.md#private-storage), ports, copies, register stages, routing, clock trees, L2 changes and leakage. Avoid double counting replaced memories. Report area once per netlist, achieved timing, common-clock cycles, power, energy per completed row, throughput per area and throughput per watt. Separate off-chip energy and missing views. A previous activity window cannot qualify V2.

**[E14 FPGA](../../experiments/level3-rtl/e14-fpga/README.md)** checks the same functional RTL, storage contracts and protocol with technology-specific mapping. Verify the Native control and one engine before both engines. Check four Q slices at the same head address, candidate bank inference, mask read-before-overwrite and first reuse. Record post-route setup and hold, clock, resources, counters, errors and readback. Treat 50 MHz as a target. Directed board checks do not establish E12 performance or SRAM-CIM cost.

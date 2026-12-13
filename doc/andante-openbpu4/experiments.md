# Andante-OpenBPU4 hardware experiments

Use one implementation for FPGA and ASIC. [Andante-SM120](../andante-sm120/README.md) is the simulation reference. Keep GPU tile widths, schedules, performance estimates and energy assumptions out of the hardware comparison. The [revision 1 image](README.md#what-runs-today) remains a separate regression.

## Common build

Freeze the [cluster](../../rtl/openbpu4/baseline/openbpu4_cluster_top.sv) at `NUM_CORES=2`, `DOT_P=2` and `L2_BYTES=131072` for both arms. Fix native units, L1D, TMA, SMEM, TMEM, memory service and instrumentation. The `ENABLE_FOLD=1` image has its [own capability](supported_instructions.md#capability-and-instruction) and one [two-row indexer](proposal.md) per core. Each engine has four 32-term Q slices, two pipelined K64 stages, one MUL/FMA and one ADD pipeline, and eight candidate banks. The current `ENABLE_IDX=1` switch selects the old CSA extension.

Share the source manifest, register stages, port counts, memory latencies, read-during-write rules, arithmetic, backpressure, program and tests across targets. Only memory implementations, technology mapping, constraints and board infrastructure may differ. A change to service or state capacity requires rechecking both targets. Report physical rounding separately.

## Short kernels for simulation

The [paired XRT driver](../../experiments/level3-rtl/e12-kernel-performance/folded/README.md) implements the two-request CSA diagnostic at 24 and 48 Ki. It also times the native single-warp comparison and isolated scan launches. The other profiles and longer throughput studies below remain a separate matrix.

Start E12 with [four-row kernels](../../experiments/level3-rtl/e12-kernel-performance/short/README.md). Give each core one two-row scan. Shorten the consumer by taking an eight-head batch while keeping **every index head, visible key, Top-k slot and per-head KV visit**. Compare the same active heads in both arms. Use the full-head matrix below for workload correctness and application comparisons.

- **First mixed launch.** Try CSA at 24 Ki original tokens with eight attention heads. Both cores scan 384 groups, giving `384 × 2,170 = 833,280` score clocks per core before setup, merges, memory stalls and export. Use 12 and 48 Ki at fixed heads to locate the crossover. Try 48 Ki with 16 heads and check 192 Ki with all 64 heads occasionally.
- **Other consumers.** Start BF16 ERNIE at 20 Ki and Kimi at 32 Ki. Keep 2,048 winners. Test Mistral and GLM after qualifying FP8. These are starting points for calibration. In particular, [exact CSA FP8 emulation](../openbpu4/sparse-attention.md#mixed-precision) may move the crossover.
- **Timing.** Seek a native index share of at least half and an offloaded scan within a factor of 1.25 of attention including ID reload. Freeze shapes using isolated stage times. Compare two native requests against both serialized execution and `scan A → (attend joined A + scan B) → attend joined B`. Charge fill, drain and joins. Only the middle launch can overlap. Use partial-head results for diagnosis, never for completed application rows/s.

The [RV64 scan kernel](../../experiments/level3-rtl/e12-kernel-performance/short/scan.S) targets the two-row instruction. Use [independent requests](../../experiments/level3-rtl/e12-kernel-performance/short/README.md#measure-independent-requests) to measure the pipeline. One request gives latency. Two give one mixed launch. Four give the first interior consumer-to-consumer interval. Eight give a 32-row check. Preserve a continuous time base across all launches. A mixed join completes the previous request's consumer and publishes the next request's IDs. Count each output once.

The [existing CSA harness](../../experiments/level3-rtl/e12-kernel-performance/csa/README.md#measure-latency-and-interior-intervals) uses one-row revision 1 hardware at 48 Ki with a 16-head BF16 batch. Run four rows for launch latency, eight for the [interior start interval](model.md#interior-interval-at-48-ki) and 32 to check the prediction. A two-wave launch includes only a terminal gap. Keep its ratio separate from the sustained-rate estimate.

## Workload matrix

Use **R=16 consecutive original suffix rows** at final contexts **L=8, 16 and 32 Ki tokens** for each profile. Count Ki as 1,024. Use one fresh-index layer and the [same prepared operands and consumer](../openbpu4/sparse-attention.md#jobs-and-causal-bounds) for both arms. For row j let `n = L − R + j + 1`. Use fully prepared CSA history by default.

| Profile | D128 index heads | k | Exclusive bound V | Required consumer behavior |
| --- | ---: | ---: | --- | --- |
| GLM | 32 | 512 | `n//4` | Expand four-token groups and append the tail |
| DeepSeek CSA | 64 | 512 | `min(prepared_entries,n//4)` | Keep local and compressed pools distinct, check sink and LSE |
| ERNIE | 64 | 2,048 | `max(0,n−128)` | Append the local window exactly once |
| Kimi | 32 | 2,048 | `n` | Share the row's IDs across 96 attention heads |
| Mistral | 32 | 2,048 | `n` | Use a full-index layer with its original latent KV precision |

Eight tiles give each core four submissions, including three opportunities to reuse its engine. Even at 8 Ki every row has more than k candidates. Reducing the suffix 64-fold and the context 16-fold cuts replay work while preserving the real dot, selection and consumer shapes. It changes the selected fraction, reuse and startup costs. Keep comparisons within each size. Never scale those results up to predict long-context speedup.

- **Bring-up.** Run one all-tie tile with R=2, H=32, k=512 and V=[1,024,1,024]. Expect a terminal merge, IDs 512..1,023 twice and no core-1 submission. Repeat at V=[1,025,1,025] to force a nonfinal pause at 1,024 and a final merge after the last key. Then use R=3 with unequal bounds across a block boundary, a zero bound and guards around the last row. Run a capped CSA case and an unaligned final context to vary group counts. These are directed tests.
- **Paired study.** Run all 15 combinations. The largest contiguous index history is `32768 × 68 = 2,228,224` B. Each offloaded request adds 32 or 128 KiB of ID storage. Preflight [all allocations](../openbpu4/sparse-attention.md#capacity-and-comparison), including KV and any overlapping requests.
- **Optional stress.** Exercise R=1,024 at 128/256/512 Ki separately. Full control-range checks can use synthetic descriptors. Label reduced runs, memory limits and any host streaming explicitly.

Generate the requested line counts and nominal score service including one drain per group with the [CPU reference](../../test/openbpu4_andante/folded.py). It enumerates shapes without running kernels.

```sh
python3.11 -B test/openbpu4_andante/folded.py
```

## Paired replay

1. [E10](../../experiments/level3-rtl/e10-verification/README.md) checks the [numerical and integration gates](verification.md). Require equality at both K64 boundaries, scores, selected IDs, physical visits, all heads and any LSE before reporting a matched speedup.
2. [E11](../../experiments/level3-rtl/e11-subsystem-timing/README.md) checks the [service formulas](analysis.md) against the common RTL. Trace Q writes, both K64 boundaries, crossing key lifetimes, tree hazards, unconditional rank acceptance, per-row pauses, B retirement and first legal reuse. Sweep 64, 68 and 128 clocks per K line with burst stalls, TMA contention and blocked ID stores. Use 64-bit ticks, deadlines and event totals through host readback.
3. [E12](../../experiments/level3-rtl/e12-kernel-performance/README.md) compares the native cluster with native code on the enabled idle cluster, serialized offload and overlapped offload. For the native control include both the [one-warp schedule](../openbpu4/sparse-attention.md#direct-score-windows) and a tuned producer with parallel reduction workers. Use the fastest qualified matched schedule for speedup. The [historical four-worker CSA replay](../../experiments/level3-rtl/e12-kernel-performance/csa/) has different packing, selection and consumer precision. Treat it as a sizing reference only. Serialized and overlapped offload use the same hardware. In overlap, consume already joined A while scanning independent B. Include fill and drain, charge all launches, conversion, writes, joins, reloads and consumer work. Preserve the native owner's local list on the baseline.
4. Separate index-only cycles and single-request latency from completed original rows/s. For steady throughput replenish independent requests at a matched active count where all schedules reach a plateau. Record active count, warm-up, sample interval and residency. If capacity or runtime prevents a plateau, label the result as a bounded replay.

### Performance checks

Report native index clocks N through local list readiness, offloaded clocks I through the successful writer join, the common attention cost A and exposed ID reload cost D. For balanced service, compare `N+A` with `I+A+D` for one request and with `max(I,A+D)` for ideal independent-request overlap. The latter is a ceiling under those service assumptions. Price contention, extra launches, warm-up, drain and skew on the actual critical path. A predicted cycle ratio s requires an enabled-to-native clock ratio above `1/s` to save wall time at the same cycle service.

Separate full-group score clocks, merge counts and sizes, read stalls and ID traffic. Check descending, all-tied and representative scores at each budget. A selector that rejects most post-seed scores and one that accepts all of them exercise different limits. A narrower arithmetic issue bound or a historical cycle ratio alone cannot demonstrate a gain.

## Physical evidence

**[E13 ASIC PPA](../../experiments/level3-rtl/e13-ppa/README.md).** Use the [ASAP7 and Modified NeuroSim flow](../../experiments/level3-rtl/e13-ppa/asap7/README.md) for a matched architecture study. Synthesize both complete digital netlists with the same standard cells, corner and constraints. Retain both K64 stages, both FP32 paths, integration and common L2. Price all synchronous storage with the parameterized model. Compare the [private arrays](analysis.md#private-storage) with packed storage, local selection, separated rank and ID, and gated segments. Attribute only the remaining difference to the conditional Q and rank circuits. Report logic synthesis, pre-layout timing, verified work, activity coverage, modeled energy and area separately. Keep off-chip energy separate. Check public silicon residuals, clock and wiring assumptions, and absolute external service. Model projections do not establish routed timing or macro characterization.

**[E14 FPGA](../../experiments/level3-rtl/e14-fpga/README.md).** Route the native U250 control first. Verify one engine in isolation, then integrate both engines with the same host protocol and counters. Map four 128 × 128-bit Q slices beside local product logic and check that all four address the same head on every issue. Each 640 × 51-bit candidate bank could use one 1K × 36 and one 1K × 18 memory, or 12 BRAM36 equivalents across eight banks per engine. This is a packing target for records alone. Check actual inference, mask read-before-overwrite, timing and placement. Record post-route setup and hold, clock, LUT/FF/DSP/BRAM/URAM, counters, errors and readback. Treat 50 MHz as a target. Board logic validates behavior and service. Custom SRAM-CIM cost requires separate characterization.

# FlashGPU-Sim review handoff — RTX 5090 baseline to RTX 5080 sparse attention

**Review target, 3 December 2026.** The pinned upstream simulator executes PTX with SASS-guided scheduling. Andante adds support for the sparse workload, retargets the machine to the RTX 5080, and calibrates particular timing mechanisms against that GPU. A second, opt-in patch models launch-time instruction transfers. The strongest result for that patch is the unchanged E4 first wave. Across two seeds its signed time error drops from +7.51%/+7.30% to +1.01%/+0.72%, and the simulated L2 path carries the measured cold-launch request count. Its full-grid timing and general replacement behavior remain open. The default model's end-to-end status is unchanged: the only completed six-kernel measurement is the frozen one, at 51.0%/51.3% over native, and the corrected full-grid time and output check remain unmeasured. [First-wave data][first] · [Full-grid default results][grid] · [Frozen six-kernel result][frozen]

## Reconstruct the exact model

| Layer | Artifact and identity | Role |
| --- | --- | --- |
| Upstream | [FlashGPU-Sim commit b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd][upstream], directory `configs/SM120_RTX5090/` | Reference sources, RTX 5090 configuration and original opcode hints. |
| Historical Andante integration | Andante commit `827901dde2bae2ab08bfc33113e50982316de6ac`, directory `model/` | Frozen sparse replay used for the earliest six-kernel results. Its shared-memory limit was 63 B/SM-cycle. |
| Current default | [Cumulative source patch][base] and [5080 preset directory][preset] | Apply the patch to the upstream pin. Copy the current configuration, opcode hints and interconnect file together. Leave `ANDANTE_GROUPS` and `ANDANTE_PRODUCER` unset for software E4. |
| Optional launch model | [Additional source patch][gccpatch], applied **after** the current default patch | Enable with `E4_GCC_LAUNCH=1` on that build. The unset selector preserves the default paths. [Implementation contract][gccmodel] · [Build script][gccbuild] |

The reviewed Andante worktree is `workspace/e4-sparse`, branch `experiments/e4-sparse`, with HEAD `b3724334f979828e60a55d6922a0cb133235b4a2`. It includes uncommitted source-patch and hint changes and an untracked launch-model experiment. A checkout of HEAD alone omits review inputs. Use the files from this working tree and verify their SHA-256 digests.

| Input | SHA-256 |
| --- | --- |
| `model/flashgpu-sm120.patch` | `6d9f75be83414d3e4706313cf231206ab6245bb986f2701e43f5d0083c8c19f0` |
| `model/rtx5080/gpgpusim.config` | `aea9fed8b9e34a76270bd3550fdea7a2b3aaae0e94b37cf447f2805a662d8cb7` |
| `model/rtx5080/sass_primary_hints.rules` | `093c34fa4cebccfdf0b921e196458d044584651ca1dacaaa16f9f8a5f28c82e9` |
| `model/rtx5080/config_ampere_islip.icnt` | `3796695c663983ca84dd3f1bc8cc0326a5330206afa09cb2d399777c6310d99c` |
| `launch-gcc.patch` | `a6b906b0aab62cdab98d5303578b259d803d2781de2acbcbb53391e36589a3db` |

## RTX 5090 to RTX 5080 preset

Of the 183 explicit upstream configuration keys, 174 keep their values, nine change and seven are added. The interconnect configuration file is byte-identical. The stock paper-control run at `283a26c6` uses a different upstream revision. Use `b3378cb` for source and preset attribution.

| Configuration field or group | Upstream 5090 → current 5080 | Reason |
| --- | --- | --- |
| Clusters, memory channels, L2 subpartitions per channel | 170 → 84, 16 → 8, 3 → 4 | Match the target topology. With one SM per cluster and 2 MiB per slice, this gives 84 SMs, 32 L2 slices and 64 MiB L2. |
| Clock domains (core, interconnect, L2, DRAM), MHz | 2580:2580:2317:14001 → 2857:2857:2317:14801 | Match the timing reference for the 5080 measurements. |
| Kernel launch latency, cycles | 5500 → 0 | Compare the modeled kernel execution interval against the device-side measurement. This setting matters most on short grids. |
| `memory_partition_indexing`, `non_power2_l2_channel_indexing`, `non_power2_l2_slice_mapping` | 0 → 2 (IPoly), 2 → 0, 1 → 0 | Use power-of-two channel and slice counts and the partition mapping selected by the E4 sweep. Treat the mapping as a calibration assumption. [Partition controls](../experiments/level2-sm120/e04-validation/final-calibration/) |
| Expected DRAM bandwidth, TB/s | 1.792 → 0.947264 | Validation target derived from eight channels at 14.801 GHz serving 32 bytes every four DRAM ticks. The service mechanism is inherited. |

The seven newly explicit keys are `smem_scalar_word_latency=23`, `smem_v4_word_latency=32`, `shmem_bytes_per_cycle=63`, `shmem_ldmatrix_bytes_per_cycle=128`, `shmem_scalar_load_bytes_per_cycle=64`, `ptx_opcode_latency_mxf4=25` and `ptx_opcode_initiation_mxf4=17`. Six of them are new to the upstream pin, while `shmem_bytes_per_cycle` already exists there as a parser option and is made explicit here. The default source changes below explain the corresponding mechanisms. The 16 TMA transaction slots, fixed DRAM latency of 500 cycles, per-slice L2 ports and SASS-guided scheduling framework already exist at the upstream pin.

To inspect the original preset and build both variants, run these commands from the Andante worktree on the experiment host. Set `SIM` to a disposable clean FlashGPU-Sim checkout at the pin and `GCC_OUT` to a new path.

```bash
git -C "$SIM" show HEAD:configs/SM120_RTX5090/gpgpusim.config | diff -u - model/rtx5080/gpgpusim.config
git apply --stat model/flashgpu-sm120.patch
bash model/build.sh "$SIM"
bash experiments/level2-sm120/e04-validation/query-calibration/attention/full-grid-current/cache/gcc-launch-model/build.sh "$SIM" "$GCC_OUT" model/flashgpu-sm120.patch
```

## Changes in the default source patch

The cumulative patch spans 35 files. The first four rows describe capabilities already present in the frozen CSA integration. The shared-memory and scheduler rows describe subsequent E4 calibration and extensions. The opcode hint file also adds x4 LDSM, BF16 K16 and E4M3 K32 spellings, accepts `UFMUL.FTZ` for `mul.ftz.f32`, and specifies six shared-load crossing rules and four scheduling or timing policies. These are hint-file rules, not configuration keys.

| Change from upstream | Why it was needed and what to inspect |
| --- | --- |
| **PTX decoding and functional execution.** Extended the lexer, parser, opcode table and execution handlers for forms in the CUDA 13.2 sparse kernels. Examples include packed BF16/E4M3 conversions, warp reductions (`redux_impl` filters predicate-false lower-numbered lanes out of `remaining`), integer modifiers, block-scale operands and the full-fraction L2 evict-first policy. | The native scorer, slot bridge and attention entry use these forms. Check signedness, rounding, active lanes (including divergent-predicate `redux.sync`, verified across 114 cases / 3,648 lane checks) and supported modifiers in `src/cuda-sim/`. The frozen validation records the generated IDs, counts, slots and numerical outputs, as well as compiler directives ignored by the loader. Warp reduction uses shuffle-class timing. [Executed instruction and output audit][frozen] |
| **Low-precision tensor operations.** Added the scaled MXFP4 K64 and E4M3 paths and shared E4M3 decoding with the WGMMA path. The 5080 K64 timing parameters are 25 cycles to result and 17 cycles between initiations. | The scorer and attention use low-precision operands. Inspect scale selection, fragment lane layout and edge values. The host accumulates the scaled dot product in double precision and rounds to FP32. Output tolerance and exact integer-ID checks have different meanings. [Integration patch][base] · [Model notes][model] |
| **TMA admission, completion and cache hints.** Linear global-to-CTA copies can have independent destinations per active lane. Preserve the unadmitted suffix of a warp when transaction slots fill, resume it when capacity returns, and charge shared landing before barrier release. Carry evict-first through memory requests and cache replacement. | Losing lanes changes both bytes owed to the barrier and data delivered. Skipping landing costs lets consumers issue early. Review predicated lanes, full transaction slots, and priority between evict-first lines and the usual replacement order. [TMA and cache hunks][base] |
| **Optional Andante index unit and producer.** Added the shared command layout, functional scoring/selection, per-SM timing unit, tile staging, score FIFO and result visibility/release logic. | These support the proposed architecture and resource-contention experiments. The software E4 timings below run the existing GPU kernels with the producer disabled. Audit the design path separately from RTX timing calibration. [Source patch][base] · [Operator experiments][operator] |
| **Shared-memory service and return latency.** Introduced a rotating, per-core byte arbiter. Matrix x4 and four-live-word `.v4` local loads can use 128 B/SM-cycle, scalar or 1-live-word `.v4` loads 64 (`ptx_word_load_elements`), and serial clients (including 2/3/0-live `.v4` loads, TMA landing and DSM ingress) share a 63 B aggregate allowance under the same physical ceiling. Eligible loads pay dispatch delay and byte service concurrently. Sparse shared vector loads probe bank conflicts across only live element addresses, and 0-live sink loads retire cleanly. Local scalar/v4/common return depths are 23/32/29. | Charging dispatch and byte service sequentially overpredicted x4 time. Native x4 throughput was 127.29 B/SM-cycle. Independent throughput probes and dependent pointer chains distinguish service rate from result latency. Check same-edge grants, live-element vector classification, sparse bank conflicts, 0-live completion, subcycles and stalled instructions retaining paid bytes. The optional 21-cycle halfword override stays disabled because it worsened both E4 query times. [Matrix service][matrix] · [Ordinary loads][shared] · [Latency][latency] |
| **SASS-guided instruction order.** Added native opcode spellings (including `QMMA`/`OMMA` tensor classification) and generalized passes using pre-fusion `source_line_counts` for shared-load crossing (`hoist_guided_shared_loads`), read-only global loads (`group_readonly_b16` / `group_readonly_loads`), shared softmax reduction (`group_shared_max_loads`), guarded global loads (`schedule_guarded_loads` supporting 1- and 2-instruction diamonds, arbitrary comparisons/Form A & B, and general tensor anchors), and discarded 32-bit shared atomics (`time_discarded_shared_max` / `time_discarded_shared_atomic`). | PTX dependencies and ordering alone hid overlap visible in the compiled device code. See the pass-by-pass evidence below. The scheduler uses pre-fusion source-line anchors, register hazards, property-based crossing, control-flow boundaries and stderr miss diagnostics. The fallback on ambiguous evidence is part of the contract. On ProArt the updated build passed 72 GoogleTests (62 scheduler/parser/decode + 10 `SmemService`) and E4 query-zero replays (seeds 713/714 at 188,107 and 188,299 cycles, byte-equal `bf16.bin`/`lse.bin`). [Opcode rules][hints] · [Scheduler controls][scheduler] |

### Four E4-specific timing corrections

The two-CTA figures below use query zero. The stages refer to the same production attention entry. Early absolute errors from a six-kernel trace use a different interval. In the frozen six-kernel replay attention accounted for about 90% of the absolute timing gap, which motivated investigating it first. [Original attribution][validation]

| Stage | Evidence, change and observed effect |
| --- | --- |
| Q staging | Native SASS issues independent read-only BF16 loads ahead of their first consumer. Move the eligible load and address computation while preserving global-load order and register dependencies. Query-zero errors fell from +33.5%/+33.6% to +13.1%/+12.9%. [Q-stage replay][qstage] · [Full-wave and GEMM check][qstagefull] |
| Discarded shared atomic maximum | When the matched instruction is `ATOMS.MAX.S32` writing `RZ`, count active writers to the busiest bank, including multiple writers to the same word. Charge shared service, apply the PTX callbacks and release the scoreboard at completion. Live or ambiguous destinations retain the original path. Both seeds saved 4,672 cycles and reached about +10.4%. [Atomic calibration][atomic] · [Ordering checks][atomicorder] |
| Softmax reduction | SASS loads eight independent shared partial maxima before consuming them. Allow the matched scalar loads to cross independent maxima in the same straight-line region. The two-CTA launch saved 1,779/1,678 cycles, reaching +9.41%/+9.46%. [Reduction validation][reduction] |
| QK index validity | Replace the eligible branch-around-load form with guarded operations and place the two index loads and sign tests among the BF16 MMAs, as in SASS. Check false-predicate destination preservation, branch target uniqueness and MMA operand hazards. Query-zero errors reached +6.50%/+6.55%. [Load scheduling evidence][validity] · [Masked cases][masked] |

The rotary-QK probe still showed roughly 2,900 excess **warp cycles** over ten tiles. Advancing one final producer by 37 cycles advanced its dependent barrier by 37, yet the one-wave grid finished 13 cycles later. The production model retains the existing rotary MMA latency. The physical slot layout also remains a possible contributor to memory timing. The evidence does not attribute the entire residual to sparsity. [Rotary controls][rotary] · [Final CTA intervention][tail]

## Optional launch-time GCC model

Cold E4 first waves remained slow even when a warm wave increment was close to hardware. The upstream global constant cache (GCC) preload shortcut served stream prefetches. A primary demand could still miss through unified L2. Letting every eligible demand use an immediate 16-cycle service improved timing but eliminated cold instruction traffic. Direct RTX 5080 counters gave a second observable: in an isolated cold profile, each of seven GCC instances sent 241 instruction requests toward L2, even on a two-CTA grid. A single-warp footprint control reproduced the request-count trend while executing a fixed eleven instructions. [Timing and footprint controls][gcccal]

The optional patch reads the exact kernel name and text size from the SASS-guide cubin, checked against the embedded E4 ELF (59,520 bytes). Seven modeled domains issue launch reads through the existing interconnect and L2. Each domain creates 241 logical requests, each represented by eight 32-byte sectors. Demands whose required sectors are pending join the transfer. Ready data use the local fill path. A speculative stream originating in a known entry stops at the function end. True demands and genuine in-function misses beyond the preload window still execute. Missing metadata takes the ordinary path. Kernel timing ends at CTA completion; host release can wait for the launch's remaining transfer and local fills to drain. [Implementation and trace fields][gccmodel] · [Metadata fallback][identity] · [Boundary and call tests][coverage]

The **cold request count is a calibration input**. The 13,496 sectors are a construction result rather than an independent one: seven domains × 241 requests × 8 sectors follows from the request plan, and the simulator records the same total at 2, 84 and 168 CTAs, so the count carries no information about grid scaling. It is also 0.7–1.0% below hardware: the native GCC-source counter reads 13,588 sectors at 2 CTAs and 13,636 at 168, because native requests average slightly more than eight sectors apiece (that counter also includes other GCC clients). Matching functional outputs and testing multiple grid sizes are the checks that discriminate. When three direct E4 launches are profiled together, native outbound counts are 1,687, zero and zero. Selecting only the third launch in a separate profile yields 1,687 again. The simulator retains loaded code across launches. The mapping of 12 consecutive SMs per domain, the interpretation of the eight extra requests as rereads, proportional PTX-to-native address mapping, injection bandwidth and 16-cycle service are assumptions. The 128 KiB per-domain study limit is a fallback threshold. Hardware showed partial eviction with competing images. [Launch histories][history] · [Latency sweep][gcccal]

## What the measurements establish

Signed error is `100 × (simulated time / native time − 1)`. Simulated time in microseconds is core cycles divided by 2,857. The first-wave table uses the same 21-activity swept hardware reference for both model versions. These measurements time the isolated **original attention kernel**.

| Case | Default | Optional GCC | Native reference |
| --- | ---: | ---: | ---: |
| 84 CTAs, rows 0–41, seed 713 | 190,496 cycles, +7.51% | 178,969 cycles, +1.01% | 62.017 µs |
| 84 CTAs, rows 0–41, seed 714 | 190,708 cycles, +7.30% | 179,018 cycles, +0.72% | 62.209 µs |
| 168 CTAs, seed 713 | +3.65% | +0.21% | 124.063 µs |
| 2,048 CTAs, seeds 713/714 | −0.77% / −0.68% | Unmeasured | 1,548.594 / 1,547.395 µs |

The default full-grid errors include cancellation between an overpredicted first wave and underpredicted later work. Earlier reports quote +6.31% for the default 84-CTA seed-713 run using a prior 62.717 µs hardware median. Both percentages use 190,496 simulated cycles. Comparing the optional first-wave times to the **first invocation in a fresh context** instead gives −0.41%/−0.73%. BF16/LSE byte equality across simulator treatments checks regression; comparisons against hardware use the archived numerical tolerance. [First-wave results][first] · [Grid holdouts][holdouts] · [Full-grid results and increments][grid]

## Suggested review order

1. Reconstruct both source trees from the pins and digests above. Inspect `git apply --stat` on each patch. Build the default using [model/build.sh][basebuild], then the optional tree using the [launch build script][gccbuild]. Confirm `ldd` resolves the replay's CUDA runtime to the intended checkout. The three preset files belong in each replay directory.
2. Audit **correctness before timing**: follow a masked index load, a discarded-result shared atomic and a partially admitted TMA instruction through value update, scoreboard release and barrier visibility. Reproduce the negative cases alongside the E4 cases.
3. Audit **traffic before elapsed cycles**: trace one cold instruction sector from issue through L2 to response, and one waiting warp through the fill port. Check retained, missing-symbol, concurrent-stream and oversized-image cases. The register-returning multi-lane callee control exposed a double-free in the original simulator; successful explicit-call coverage is limited to the documented void-return case. [Call controls][coverage]
4. For any proposed promotion, compare both seeds, short grids and full grids with a stated launch history. Native GCC-source L2 counters include other GCC clients; instruction egress, total GCC sectors, individual warp cycles and whole-kernel elapsed cycles have different denominators. The 2,048-CTA optional replay and validation on other architectures remain outstanding.

[upstream]: https://github.com/FlashGPU-Sim/FlashGPU-Sim/tree/b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd
[base]: flashgpu-sm120.patch
[preset]: rtx5080/
[hints]: rtx5080/sass_primary_hints.rules
[model]: README.md
[basebuild]: build.sh
[operator]: ../experiments/level2-sm120/e05-operator/
[frozen]: ../experiments/level2-sm120/e04-validation/results/held-out-sparse.md
[validation]: ../experiments/level2-sm120/e04-validation/README.md
[matrix]: ../experiments/level2-sm120/e04-validation/matrix-fix/
[shared]: ../experiments/level2-sm120/e04-validation/shared-load-fix/
[latency]: ../experiments/level2-sm120/e04-validation/query-calibration/latency/
[scheduler]: ../experiments/level2-sm120/e04-validation/schedule-check/
[qstage]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/q-stage-model/
[qstagefull]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/q-stage-model-check/
[atomic]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/atomic-model-check/
[atomicorder]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/atomic-model-controls/
[reduction]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/reduction-model-check/
[validity]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/validity-model-check/
[masked]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/validity-model-controls/
[rotary]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/rotary-model-check/
[tail]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/full-grid-current/critical-path/
[grid]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/full-grid-current/
[gcccal]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/full-grid-current/cache/gcc-calibration/
[gccpatch]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/full-grid-current/cache/gcc-launch-model/launch-gcc.patch
[gccmodel]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/full-grid-current/cache/gcc-launch-model/MODEL.md
[gccbuild]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/full-grid-current/cache/gcc-launch-model/build.sh
[first]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/full-grid-current/cache/gcc-launch-model/first-wave/timing.csv
[holdouts]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/full-grid-current/cache/gcc-launch-model/replay/bounds.csv
[identity]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/full-grid-current/cache/gcc-launch-model/footprint/
[coverage]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/full-grid-current/cache/gcc-launch-model/coverage/
[history]: ../experiments/level2-sm120/e04-validation/query-calibration/attention/full-grid-current/cache/gcc-launch-model/lifecycle/

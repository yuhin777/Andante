# Native and IDX CSA on the OpenBPU4 cluster

This directory reproduces **one-row revision 1** timing and BF16 controls. Its suite names and defaults apply only to those regressions. Use the [current E12 protocol](../../../../doc/andante-openbpu4/experiments.md#current-performance-workload) for the Folded and V2 comparison.

Run the same prepared DeepSeek CSA inputs on the [production RTL](../../../../rtl/openbpu4/baseline/) with and without the Indexer. A full row scores 64 MXFP4 index heads, selects 512 compressed Keys, gathers a separate 128-token local window and computes all 64 BF16 attention heads of width 512. The short runs execute 16 attention heads over the same complete lists. Index-only controls stop after exporting the ordered IDs. The [schedule and ownership rules](../../../../doc/andante-openbpu4/revision-1.md#44-executable-csa-schedule) describe the native producer and the [model](../../../../doc/andante-openbpu4/model.md#replay-calibrated-csa-model) defines the timing boundaries.

## Reproduce the RTL measurements

Use Python 3.10 or later, Verilator, GNU Make, a C++17 compiler and the RV64 bare-metal GCC and binutils tools. Point `VORTEX_SOURCE` at a Git repository containing the pinned v3.0 commit used by [prepare-fpu.sh](../../../../integration/openbpu4/baseline/prepare-fpu.sh). The simulated system uses the unmodified production cluster with assertions enabled. No host call implements a device operation.

Run from the repository root with a fresh temporary directory.

```sh
set -eu
src=experiments/level3-rtl/e12-kernel-performance/csa
tmp=$(mktemp -d)
build=$tmp/build
runs=$tmp/runs
mkdir -p "$build"
g++ -std=c++17 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror \
    "$src/fixture.cpp" -o "$build/fixture"
for n in 1 2 4
do
    for i in 0 1
    do
        "$src/sim.sh" "$build/c${n}i${i}" "$n" "$i"
    done
done
python3 "$src/matrix.py" "$build" "$runs" --jobs 4
python3 "$src/timing.py" "$runs" --json > "$tmp/timing.json"
```

`matrix.py --plan` lists the commands. Use `--suite edge`, `--suite index` or `--suite full` for one group. The default `all` runs 55 cases.

## Measure latency and interior intervals

Use only `c2i0` and `c2i1` for this experiment. The build loop above can use `for n in 2` and skip the default matrix. Keep the 48 Ki context, two cores, one 16-head BF16 batch and all three schedules fixed. Each suite requires a fresh directory. **B** is native, **S** is serialized IDX and **X** is lookahead IDX.

| Suite | Suffix rows | Runs | Question |
| --- | ---: | ---: | --- |
| `balance` | 4 | 3 | How long does the whole launch take, including fill and drain? |
| `interval` | 8 | 3 | What is the start-to-start gap between the middle two attention calls on each hart? |
| `interval-check` | 8 and 32 | 6 | How accurately do the eight-row gaps predict a longer launch on the same build? |

```sh
suite=interval
python3 "$src/matrix.py" "$build" "$tmp/$suite" --suite "$suite" --jobs 3
python3 "$src/interval.py" "$tmp/$suite"
python3 "$src/interval.py" "$tmp/$suite" --json > "$tmp/$suite.json"
```

Run `balance` for bring-up, `interval` for routine timing and `interval-check` periodically. The last suite generates both lengths together. The [report](interval.py) reads validated events, checks the build and input pairing and emits separate launch, sparse and interior ratios. A four-row run has only two rows per core. It has **no interior sample**. There is no 128-row extrapolation for these suites.

Use [the interval formula](../../../../doc/andante-openbpu4/model.md#interior-interval-at-48-ki) for the eight-to-32-row prediction. JSON retains per-hart edge gaps and every interior gap. The interval is clocks per pair of original rows, one per hart. Check `relative_error_32` for each schedule and for B/X, B/S and S/X. Report disagreements and raw observations even when the ratio looks accurate. The check varies the number of suffix rows on a deterministic synthetic stream. It cannot establish a throughput plateau, full-head performance or generalization to a different distribution.

The `stage_model` section reports mean row times, an ideal overlap estimate using peak dot issue and a second estimate using serialized scan service. Compare [matching timing windows](../../../../doc/andante-openbpu4/model.md#compare-like-timing-windows). Four rows yield only a finite launch comparison. Eight and 32 rows also have an interior interval comparison.

This replay uses revision 1's single-row selector and local phase. The [two-row proposal](../short/README.md#measure-independent-requests) times different requests at a cluster join.

## Other suites

Use `--suite calibration` with a fresh run directory to refresh the 28 cases needed for a hardware comparison and two edge checks. The suite includes all 20 two- and four-core production runs, the six one-core 128 Ki two- and three-query runs, and the native and IDX three-row edge controls. It checks the case set, 24 comparison rows and three holdouts. It omits the remaining index and short-input controls. Keep their older results separate when comparing revisions.

Use `--suite trimmed` for the 28-case two- and one-core co-scaled CSA sweep: the four edge and tie controls, the two-core `p2_d4` and `p2_d4_idx` Idle-IDX controls, the two-core index-only sweep over `H in {4096, 16384, 32768}` at `Q in {1, 4}`, and the 4× co-scaled `H = 32768 --attn-batches 1` two-core (`Q in {1, 4}`) and one-core holdout (`Q in {2, 3}`) runs. It requires only the `c1*` and `c2*` simulators and checks the case set, nine comparison rows, three `Q = 3` holdouts and exact zero-cycle Idle-IDX delta between `p2_d4` and `p2_d4_idx`. Use `--suite trimmed-4c` for the 18-case four-core co-scaled anchors, index-only sweep (`Q in {1, 8}`) and `p4_d4` / `p4_d4_idx` Idle-IDX control.

Each replay creates a fresh directory. The runner records source and image hashes, command arguments, configuration, diagnostics and validation status. Build and replay from the same clean revision. The matrix records the RTL file list and source hashes, packaged Vortex and binary hashes in `build.json`. A standalone pair has no matrix inventory and should retain its own build log and revision. It keeps per-hart score and gather traces and discards the two 66 MiB DDR images after success unless given `--keep-ddr`. Transfer completed runs, build logs, revisions, environment, timing summary and claim notes to the main checkout under `experiments/level3-rtl/e12-kernel-performance/results/<run-id>/`. Keep this generated directory out of Git.

For a single A/B pair with one active hart on a real two-core cluster, use a fresh output root.

```sh
python3 "$src/replay.py" "$build" "$tmp/pair/B" native 131072 --cores 2
python3 "$src/replay.py" "$build" "$tmp/pair/X" idx    131072 --cores 2
python3 "$src/timing.py" "$tmp/pair"
```

## Workload and variants

- The history is the number of original tokens including the last query. `--rows R` uses the final R consecutive positions of one sequence. Use one query or an equal number per hart, up to 128 total. The replay requires `floor((H-R+1)/4) >= 512` and `H <= 131072`. The two-wave cases have two rows on each physical core. The single-core 128 Ki set adds an independent three-row holdout for the fitted recurrence. A 128-row forecast remains distinct from an actual `--rows 128` run.
- The one-core P=4 build isolates scheduling. The production configurations have four cores with P=4 and a 256 KiB L2, or two cores with P=2 and a 128 KiB L2. Both arms use the same [native PE profile](../../../../doc/openbpu4/rtl_specs/simt/openbpu4_simt_fpu.md#physical-lanes-on-u250). The P=2 build executes a warp FMA in two batches and a divide in eight. P=4 uses one batch for either operation. For decode the other harts run an empty CTA to meet the launch count. No idle hart reads or writes tensors.
- `native` defaults to four direct workers, block overlap, candidate compaction and `ENABLE_IDX=0`. Change one factor with `--workers 1|2|4`, `--staged`, `--serial`, `--rescan` or `--enable-idx`. The staged alternative uses a reader warp and two scratch tiles. It still runs the new global radix selector. There was no complete executable CSA kernel in the analytical reference.
- `idx` runs one CTA per active hart. It alternates two lists, publishing the next job while the current consumer runs. `--serial` delays that submission until return. Single-query decode cannot hide a later scan.
- `--index-only` omits the common consumer. `--ties` sets all weights to zero. The matrix checks non-power-of-two live counts, score workspace reuse and a third submission that must recover the first destination with opposite barrier parity.
- `--attn-batches {1,2,3,4}` (default `4`) compiles [attention.S](attention.S) with `-DATTN_BATCHES` to execute `1..4` 16-head BF16 attention batches (`16..64` heads) while keeping the `65536`-byte per-row DDR buffer stride, full 64-head prepared DDR inputs, and `0xa5`-initialized trailing output/LSE checks in [fixture.cpp](fixture.cpp). [timing.py](timing.py) tracks `attn_batches` (defaulting older manifests without the field to `4`) so runs with different batch counts never mix in comparisons or holdouts.

## Data and oracle

[fixture.cpp](fixture.cpp) generates logical inputs using a xorshift32 stream initialized to `0x56b362ed`. Signed E2M1 magnitudes 0 through 3 and subgroup scale exponents 127 or 128 keep the K64 reductions exact in FP32. Signed nonintegral weights exercise the rounded odd product, fused even term, four ordered sums and final tree. These are finite synthetic arithmetic tests, with no claim of a model checkpoint's score distribution. The driver never supplies selected IDs, ranks or outputs to a measured kernel. The host sorts by descending score then descending ID and reorders the 512 winners by ascending ID.

[attention_ref.h](attention_ref.h) generates and traverses independent local and compressed page maps, packs Q, includes a sink with no V contribution, and models the native K16 alignment and truncation. QK reduces in dimension order. The stable exponential and FP32 denominator visit local tokens, compressed IDs and then the sink. Normalized probabilities round to BF16 before PV. The output rounds to BF16 after PV. The reference checks the FP32 base-two LSE bit pattern and separately reports error against dense double-precision attention. The optimized kernel is stackless. The linker reserves the architectural done PC between the producer and the consumer.

| Offset from logical DDR | Contents |
| --- | --- |
| `0`, `0x10000` | 128-byte descriptors and row-private Q, scales and weights |
| `0x200000`, `0x400000` | Shared index Keys and scales, padded to complete native panels |
| `0x500000`, `0x600000` | Per-hart score scratch and per-row validation ID copies |
| `0x1000000`, `0x3000000` | Compressed KV pool and eight resident local pages |
| `0x3080000..0x38fffff` | Page maps, positions, sink logits and query planes |
| `0x3900000`, `0x4100000` | Per-row BF16 outputs and LSE |

The AXI agent uses 64 B single-beat transfers. It withholds AR on tick mod 5 equal to 0, AW on tick mod 7 equal to 1 and W on tick mod 3 equal to 2. Read data becomes eligible after `3+(7*ID mod 11)` clocks. Choose the earliest queued eligible response and retain it under backpressure. Pair writes in order and return B after five clocks. Use the same reset, full 32 KiB IRAM preload and initial bus phase. This is a deterministic RTL service scenario. DDR hardware latency and clock frequency require independent evidence.

## Reading a run

[sim.cpp](sim.cpp) samples the [passive probes](tb_csa.sv) before each rising edge. The DDR oracle validates all live native score words or IDX pre-selector ranks, lists, 5,120 KV gather addresses, SMEM destinations and lengths per full row, 32,768 BF16 words and 64 LSE words (or `1,280*N` gathers, `8,192*N` active BF16 words, `16*N` active LSE words and untouched `0xa5` trailing words under `--attn-batches N`). The ID copy is common to both arms and visible in timing. `events.log` contains the following records.

| Prefix | Fields |
| --- | --- |
| `E` | Edge, hart, warp, PC symbol, then cumulative issue, FP launch, K64, K16, IDX K64, IDX busy, execute hazard, raw X-write conflict, MMA/window, MMA/FP and window/FP counts |
| `X` | Hart, job ordinal, then first edge, last edge and count for each of rank, read response, request, arrival, acknowledgement, grant, merge, tile close, Key response, admission and IDX dot |
| `H` | Per-hart counters in [HART order](timing.py), with first dot and last accepted output store |
| `O` | Hart, helper FP launches, launches coincident with a native K64 beat, with a live window, with both, and simultaneous IDX K64 and native K16 transfers |
| `TOTAL` | Launch clocks, AXI read and write bytes, L2 hits and misses |

An active resource can be stalled. A combinational X-write conflict can occur outside an executing instruction. Neither count represents exclusive lost cycles. Quantify exposed cost with paired controls and the start-to-start gaps. `timing.py` rejects incomplete runs, hash mismatches, inconsistent work counts and unordered publication. Its JSON preserves the original stage spans alongside the calibrated forecasts.

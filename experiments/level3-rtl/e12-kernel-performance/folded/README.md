# Two-request CSA replay on OpenBPU4

[Native schedule](../../../../doc/openbpu4/rtl-review.md) · [Two-row design](../../../../doc/andante-openbpu4/proposal.md) · [Launch ABI](../../../../doc/andante-openbpu4/supported_instructions.md) · [Qualification](../../../../doc/andante-openbpu4/verification.md)

This benchmark runs RV64 binaries on the production two-core XRT hierarchy under Verilator. Both configurations use P=2, the same corrected native units, 128 KiB L2 and the same AXI service. The optional Indexer has its own compute, SRAM, request port and ID writer. Revision 1 stays off throughout.

## Run

Use the [Linux and Vortex setup](../../../../integration/openbpu4/baseline/README.md) and run from the repository root. The driver requires Bash, GNU coreutils and xargs, Python 3, C++17, Verilator and a RISC-V bare-metal GCC with RV64IMAFD and Zicsr. Set `VORTEX_SOURCE` and put `riscv64-unknown-elf-*` on PATH. An alternative tool prefix can be supplied via `CROSS_COMPILE`. Use a new directory on a case-sensitive filesystem.

```bash
src=experiments/level3-rtl/e12-kernel-performance/folded
JOBS=10 "$src/run.sh" build/e12-pair all
test/openbpu4_andante/folded/probes.sh build/e12-pair/build
python3 "$src/report.py" build/e12-pair/out
```

Use `full` for the five end-to-end schedules or `index` for isolated scans. The default `all` runs both scopes. `JOBS` limits compilation parallelism and concurrent single-threaded simulations. Keep each directory separate. The driver refuses to append to an earlier replay. Archive the output under the main checkout's E12 results directory. The `out` directory contains the source and program hashes, tool versions, disassembly, code, PC markers, counters, simulation stderr, checker reports, raw sample hashes, compressed samples, `summary.csv` and `launches.json`. With `KEEP_RAW=0` the large DDR and dot streams are removed only after checking and hashing. Input images reproduce from their generator and hashes.

To vary the native producer use `WORKERS=1`, `2` or `4`. This counts helpers in addition to the producer. The separate single-warp program needs none. `OPT_PACK=0` disables overlap between packing and QK/PV operand consumption. `OPT_TOPK=0` selects the original tiled histogram. Defaults are two helpers, double-buffered packing and resident Top-k. Compare the fastest verified full native result at a given shape. Use the same worker setting in the idle comparison.

For a focused sweep reuse the same Verilated executable. The `index` checker still requires real low/high results, scores, IDs and untouched guards. Use `TIES=1` to stress exact cutoff ties or `SINK_ONLY=1` in a full run to exercise the underflow path. These special inputs are excluded from the timed pair.

```bash
dir=build/e12-pair
for w in 1 2 4; do
    for n in 24576 49152; do
        input="$dir/sweep-$w-$n"
        WORKERS=$w "$src/build.sh" "$input" "$n" --index-only
        "$dir/build/obj0/Vtb_folded" "$input" "$input/result" native index >"$input/events.log"
        "$input/fixture" index "$input/result" "$n" native
    done
done
SINK_ONLY=1 "$src/build.sh" "$dir/sink" 2304
"$dir/build/obj1/Vtb_folded" "$dir/sink" "$dir/sink/result" serial full
"$dir/sink/fixture" check "$dir/sink/result" 2304 serial
```

## Work and ownership

Each timed case executes two independent requests A and B with distinct seeds and disjoint 16 MiB arenas. Each has four suffix rows at L=24 or 48 Ki original tokens. Row r sees `(L-3+r)//4` compressed keys, 64 index heads of D128 and Top-512. All eight active D512 attention heads consume 128 local tokens followed by all 512 compressed winners. Physical page permutations differ between requests. This is a bounded two-request replay on prepared history. It excludes projection, host-side initial packing, PCIe, physical clock conversion and additional attention head batches.

| Mode | Hardware | Timed launches |
| --- | --- | --- |
| `single` | Native | One warp per core, native A then native B |
| `native` | Native | Producer with reduction workers, native A then native B |
| `idle` | Folded, R=0 | Same native programs, inputs and AXI timing as `native` |
| `serial` | Folded | Scan A, consume A, scan B, consume B |
| `mixed` | Folded | Scan A, consume A concurrently with scan B, consume B |

A native owner retains the list in local SMEM. Each folded scan writes all four ID rows to DDR. Each offloaded consumer uses TMA to reload those rows only after a successful join. In the mixed program warp 1 submits B while warp 0 reads A. The next launch waits for both exit paths and every accepted memory transaction. The two requests share a continuous cycle counter. Each launch programs the CTA count, programs scan rows on the offload path, starts the kernel, loads all 32 KiB of code through AXI, runs to drain and reads status, error and drain registers. The initial configuration and final checks are charged once where applicable.

The [test top](tb_folded.sv) exposes passive event wires. The [host](sim.cpp) drives XRT pins only. An AR accepted on tick t becomes eligible at `t + 3 + (7 × RID mod 11)`. AW and W queue separately. Apply byte strobes in FIFO order and make B eligible after `5 + (11 × BID mod 23)` clocks from the later handshake. Each channel holds its selected response until accepted. ARREADY, AWREADY and WREADY are low respectively for tick modulo 5 equal to 0, modulo 7 equal to 1, and modulo 3 equal to 2. This reproducible service includes contention and reordering. It does not predict physical DRAM latency.

## Numerical scope

[fixture.cpp](fixture.cpp) creates the prepared DDR image without expected scores, lists, KV addresses or results. Its independent checker regenerates the inputs, performs a scalar signed D128 reference, sorts scores with the larger ID winning a tie, and compares the entire post-run DDR including guards. Native passive monitors read the local IDs after the fence. Folded rank encoding is reversible for finite scores after zero canonicalization. Validate both K64 halves of every live dot and all folded ranks, including the causal last-group masks. The benchmark's index operands use integer E2M1 magnitudes through 3 and independent 1× or 2× block scales with signed nonintegral FP32 weights. The [score suite](../../../../test/openbpu4_andante/score/) covers general scale, cancellation, truncation, fault and underflow cases separately.

Each gathered KV has 448 E4M3 values with seven UE8M0 scales, 64 BF16 rotary values and a separate eight-byte footer. Each visit issues TMA for 384 data bytes and 128 rotary bytes, then uses scalar loads for the remaining 64 B and the footer. Check the actual TMA sources, destinations and extents as well as every scalar KV lane address. [consumer_ref.h](consumer_ref.h) verifies independent ordered QK, online softmax over ten 64-key tiles, eight persistent partial sums, quantized PV, sink and FP32 log2 LSE. All BF16 outputs and LSE must match the ordered reference bit for bit. Require dense FP64 absolute error at most `0.005 + 0.03 × abs(reference)`, an additional magnitude gate, relative RMS below 5% and LSE error below 1e-4. The separate sink-only case checks a zero numerator and sink-only LSE with zero token mass.

Native hardware executes K16. For the seven non-rotary chunks, round scaled weights to E4M3 before carrying them in BF16. The supplied raw E4M3 operands have integer magnitudes 8..120. Quantized weights are zero or integers with magnitudes 8..448. The absolute sum over 64 products is bounded by 3,440,640. The integer grid survives alignment and FP32 feedback for these inputs. The checker compares the emulated feedback with exact integer partial sums. The 64 rotary channels retain BF16 feedback. This qualification is specific to these ranges, the generated scale codes and the specified software exponential, logarithm and normalization. General FP8 K32 equivalence and bitwise equivalence to a GPU math library are outside its scope.

## Counters

- `TOTAL` gives common-clock cycles after reset through host readback. Wall seconds measure that Verilator execution including observation, before dumping and checking. Compilation, input generation, offline reference and compression are separate.
- `JOIN` records launch begin, hardware done and end of host readback, preload and data bus bytes, AR/AW/W backpressure and outstanding R/B cycles. It also records the accepted per-core TMA, L1D and folded requests, writes, hits, primary misses, coalescing, installs, fill grants and full-tracker occupancy. Multiple fill grants can share one install. `AXI` adds strobed write payload, R/B response stalls and per-core simultaneous useful D128 and K16 issue.
- `HART` records first and last writer activity, busy clocks, scheduled and live dots, exposed input waits, selection merge clocks, groups, score service and K16 issue while the engine is busy. The remaining event counters can overlap. `STATE` partitions measured core clocks into issue, execute retries, fetch and non-execute conditions in the [monitor's priority order](tb_folded.sv). A parked peer and a running warp may coexist. Attribute additive stalls using the partition.
- `PC` markers use actual issue ticks. For each launch use the core completing its final row last. The native index stage spans row entry to fenced list readiness. The attention stage spans list readiness or the start of ID reload through the row-done marker. Separate launch overhead and trailing stores account for the residual. In a mixed launch the writer end is local. Publication waits through the entire mixed join. Both timestamps are retained.
- Use the ratio of complete isolated `index` scope cycles for Indexer speedup. Use the fastest verified full native cycles divided by each full replay's cycles for end-to-end speedup. Overlap efficiency is `(serial total − mixed total) / min(serial attend A, serial scan B)`. Report the unclamped value, including launch savings and contention. Neither stage spans nor simultaneous cycles are substituted for total cycles.
- Tensor Core issue utilization is the sum of native K16 and K64 beats divided by `2 × total cycles`. Each beat drives a pair of dot lanes. The same denominator gives scheduled, useful and busy fractions for the two Indexers. Also report useful issue per busy clock. L2 bytes count 64 B per accepted lookup. DDR beat bytes include partially strobed stores and code. Account for useful payload separately.

## Sixteen-row matrix

Use the same XRT hierarchy for a second, distinct workload. The passive SMEM address covers the full 2,048-ID list. Build both simulator images from this checkout before running the matrix. The two positional directories are the simulator build and a new run directory.

```bash
src=experiments/level3-rtl/e12-kernel-performance/folded
for i in 0 1; do
    JOBS=8 "$src/sim.sh" build/e12-matrix "$i"
done
python3 -B "$src/matrix.py" build/e12-matrix build/matrix-index index --jobs 4
python3 -B "$src/matrix.py" build/e12-matrix build/matrix-csa csa64 --jobs 12
```

- `index` executes a **single 16-row request** per image for every [profile and length](../../../../doc/andante-openbpu4/experiments.md#workload-matrix). Use `--profiles GLM KIMI` or `--tokens 8192` to narrow a diagnostic. `--controls` adds a single-warp and an enabled-idle comparison. Without it, the ratio compares the producer with two helpers against one folded scan. A pure scan has no consumer to overlap. These are synthetic prepared vectors with profile-specific bounds, H and k. Kimi and Mistral use distinct seeds at the same index shape.
- `csa64` executes **two independent 16-row CSA requests** at each length. Compare native with two helpers, enabled idle, serialized and mixed launches. Use `--controls` for the single-warp comparison too. The local list is live across eight M8 calls per row. Each call addresses its own queries, sink, output and base-2 LSE. It gathers all 128 local and 512 compressed entries in order. The checker repeats the physical address checks, ordered reference and dense FP64 gates for every batch. `csa8` restricts this check to the first batch. Neither suite measures sustained throughput or the cost of preparing the history. The remaining four profiles only have index checks in this harness.
- The matrix uses separate addresses within each 16 MiB arena. It reserves 128 KiB for scores per row, 128 KiB total for IDs and up to 128 compressed KV pages per request. The host checks all untouched DDR bytes. The largest H32/H64 token histories need more storage than the four-row diagnostic and are never truncated to fit the old buffer. Each native warp processes the complete 64-key blocks covering the last bound. Top-k masks the unused slots in earlier rows. Top-512 uses the resident selector and Top-2048 uses the tiled selector with at most 3,072 compacted rank/ID pairs. The 8 KiB SMEM list for Top-2048 covers the saved row word, so the owner retains the row in an FPR through integer selection.
- The host reads `shape` from the generated matrix inputs for the row count, k and request count. A four-row image uses the original command line and has no such sidecar. Keep the XRT binaries, kernels and inputs from the same source revision. To inspect one build, use `MATRIX_PROFILE=ERNIE "$src/build.sh" build/ernie 32768 --index-only`. Do not export matrix settings into the original four-row run.
- `--plan` lists work without starting simulations. `--keep-dots` retains the large raw K64 traces as well as their hashes. The driver checks all dot words before compression or removal. `out/` contains the per-mode checks, compressed DDR images and other observations, launch logs, input and sample hashes, programs, compiler versions and reduction. For an archived matrix, repeat just the reduction with the following command from the repository root.

```bash
PYTHONPATH="$src" python3 -B - build/matrix-index/out <<'PY'
import json
from pathlib import Path
import report
import sys
out = Path(sys.argv[1])
report.report(out, json.loads((out/'cases.json').read_text()))
PY
```

A second audit reads the compressed native scoreboard, fenced SMEM IDs, folded ranks and committed DDR lists. It checks the emitted descriptors against the CPU contract, compares every live score across images, repeats exact selection, and checks the aggregate merge clocks per core. The reported logical visit hashes are CPU translations of real winning IDs. Only the CSA consumer tests observe physical KV reads.

```bash
python3 -B "$src/audit_matrix.py" build/matrix-index/out
python3 -B "$src/audit_matrix.py" build/matrix-csa/out
python3 -B -m unittest discover -s "$src" -p test_matrix.py
```

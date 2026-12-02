# Matched query and load replays on ProArt

The guarded scheduler reduced seed-713 query-zero attention from 239,994 to 235,786 kernel cycles (−1.75%). At the preset's 2,857 MHz this is **82.529 µs**, 33.06% above the existing 62.026 µs RTX 5080 kernel-activity median. The mixed TMA and ordinary-load interval improved from 28,900 to 20,372 SM cycles, 23.32% above hardware. The hardware reference uses the previously archived 21 attention activities and 12 measured mixed-probe samples. [Native query record](../../query-calibration/attention/README.md) · [Native mixed-probe record](../../query-calibration/tma/README.md)

## Two CTAs serving query zero

All settings replayed the same executable and verified the seed-713 capture manifest. Every run issued two CTAs and 10,733,550 thread instructions, completed 1,280 TMA reads and recorded 16,345 misses in 28,738 L2 accesses. Each checked 32,768 BF16 words. Six differed bitwise, with maximum absolute error 0.0000610351562 and relative RMS error 0.0000355676698. Each simulation used a fresh process. The table reports the kernel interval. Whole-simulator time includes two additional cycles.

| Runtime and guidance | Kernel cycles | Error vs native | Changed executed instructions¹ |
| --- | ---: | ---: | ---: |
| Current model at 290cce0 | 239,994 | +35.43% | 0 |
| Current, SASS guidance disabled | 243,447 | +37.38% | 840 |
| Current, matrix-load hint added | 239,379 | +35.08% | 552 |
| Current, BF16 and FP8 MMA hints added | 245,130 | +38.33% | 272 |
| Current, matrix-load and MMA hints added | 239,791 | +35.32% | 558 |
| Guarded scheduler, ordinary shared-load hints only² | 236,146 | +33.26% | 74 |
| Guarded scheduler, all added hints | 235,786 | +33.06% | 632 |
| Guarded scheduler, all hints, SASS guidance disabled | 243,447 | +37.38% | 840 |

¹ Each count compares final schedule indices against the current production run. The verifier joins PTX instructions by their original index, then counts changed positions on source lines that identify a single instruction and have a positive execution count. For the complete change, 633 positions differed, of which 632 meet the execution check. With guidance disabled, PTX reordering stays enabled. The baseline and guarded runs with guidance disabled emitted the same instruction sequence and produced identical cycle counts.

² The shared-only setting includes the arithmetic opcode hints used to validate candidate crossings. Its comparison with the current model isolates the shared-load scheduling change from the matrix-load and MMA hint additions.

A separate functional replay on seed 714 used the guarded runtime and full hints. It checked all 32,768 words, including 27 bitwise differences, with a maximum absolute error of 0.0000610351562 and relative RMS error of 0.000060440453. The timing comparison uses seed 713. [Cycles, counters and BF16 results](row.csv) · [Current runtime runs and hint ablations](row-controls.tar.gz) · [Guarded runtime runs](row-candidate.tar.gz)

## Four TMA producers and eight scalar-load readers

| 15-group SM-clock window | RTX 5080 | Current | Matrix-load and MMA hints only | Guarded scheduler, all hints |
| --- | ---: | ---: | ---: | ---: |
| Copy only | 15,187 | 15,051 | 15,051 | 15,051 |
| Load only | 16,770 | 29,632 | 29,632 | 20,973 |
| Concurrent | 16,520 | 28,900 | 28,900 | 20,372 |
| Serial | 32,098 | 43,898 | 43,898 | 35,173 |

Six uniquely mapped executed instructions changed schedule position in the complete probe. The load-only residual is +25.06%. The concurrent producer interval changed from 15,165 to 15,205 cycles, while the reader interval went from 28,880 to 20,352 cycles. All four modes passed their landing and reader checks. The verifier checks per-CTA transactions, the concurrent overlap and the serial barrier. [Measured windows](mixed.csv) · [Probe controls](probe-controls.tar.gz) · [Guarded probes](probe-candidate.tar.gz)

## Independent loads on one SM

Short runs used production guidance, 12 CTAs of 256 threads, and eight measured loads per loop. All 3,072 output lanes passed for every run. Each measured PTX site executed 3,072 times per loop. Scalar and vector schedules and cycle counts were identical at four and sixteen loops. Matrix x4 changed 43 executed instruction positions. Its four-loop interval increased from 17,402 to 17,538 cycles (+0.78%) and its sixteen-loop interval increased from 54,185 to 54,760 cycles (+1.06%). [Per-case schedule and work checks](tiny.csv)

The existing 128- and 256-loop independent throughput protocol disables both reordering options. On this path the guarded runtime reproduced all six current cycle counts. The resulting slopes were 63.8458 B/SM-cycle for scalar, 128.0417 for four-word vector and 128.0150 for matrix x4. [Long-run results](throughput.csv) · [Guarded long-run evidence](throughput.tar.gz) · [Existing throughput control](../../query-calibration/throughput/README.md)

## Reproduction

The retained ProArt working directory is `$HOME/work/e4-schedule-verify-20261202`. The current runtime is in `$HOME/work/e4-query-calibration-v4-32/sim`; the guarded runtime is in `$HOME/work/e4-ptx-order-20261202/final-sim`. Each archive includes executable and runtime hashes. From this directory, the following commands verify the retained evidence and compare it with the reported results.

```bash
for table in row mixed tiny throughput; do
    python3 verify.py "$table" | diff - "$table.csv" || exit 1
done
```

On ProArt, supply the archived attention binary, captured inputs, mixed executable and three bandwidth executables. Use separate output directories for each runtime and preset. The mixed runner expects `$work/mix`; its output name must end in `guide` to select production guidance. The CUDA 13.2 simulator toolkit includes ptxas and nvdisasm at `$HOME/.local/share/remote-rtx5080/envs/andante-csa-sim-b3378cb/toolkit`.

```bash
export CUDA_INSTALL_PATH=/usr/local/cuda-13.2
export PTXAS_CUDA_INSTALL_PATH="$HOME/.local/share/remote-rtx5080/envs/andante-csa-sim-b3378cb/toolkit"
bash run-row.sh "$sim" "$preset" "$attention_row" "$capture" on "$row_result"
bash ../../query-calibration/tma/run.sh sim "$work" "$sim" "$preset" mixed-guide
bash run-tiny.sh "$sim" "$preset" "$bins" "$tiny_result"
bash ../../query-calibration/throughput/run.sh "$sim" "$preset" "$bins" "$throughput_result"
```

Use `off` in the row command for the paired guide-disabled control. The row and tiny runners record binary, runtime, configuration and hints identities. The collection script packages each run's schedule, dynamic instruction counts and output checks under the supplied label. [Collection script](collect.py) · [Verifier](verify.py)

# Shared-load scheduling in query zero

In the two hottest PTX label regions of the seed-713 two-CTA attention replay, the production kernel has more instructions between a shared load and its first dependent use than the original simulator at all 202 verified straight-line sites. With the combined scheduling change, 137 distances move closer to production, 61 keep their original spacing, and four move one instruction farther away. Eight word-load-to-reciprocal pairs reach the production spacing. At every load and consumer in the table, Nsight Compute measured 160 warp executions and 5,120 predicate-true lane executions. The simulator recorded 5,120 lane events at each load. These counts establish that both implementations exercised the sites. [Per-site instructions, positions and execution counts](load-uses.csv) · [Native per-PC counts](../hardware/source.csv.gz)

| PTX region | Load and first consumer | Sites | Original PTX median | Revised PTX median | SASS median | Sites closer |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BB0_93 | Byte load → shift | 7 | 1 | 1 | 36 | 0 |
| BB0_93 | Halfword load → FP8 unpack | 55 | 5 | 6 | 22 | 53 |
| BB0_123 | Word load → reciprocal | 28 | 1 | 2 | 8 | 28 |
| BB0_123 | Word load → byte permute | 112 | 4 | 6.5 | 27.5 | 56 |

Distance is the difference in instruction positions in each representation. Adjacent instructions have distance one. The PTX positions follow the simulator scheduler dump, including its reordering. The SASS positions follow the production cubin. A longer spacing provides more opportunities to overlap shared-memory latency. Instruction fusion, warp eligibility and issue throughput affect how much time the warp actually saves.

For example, the scheduled PTX loads a word into `%r1564` at slot 2268 (line 8040) and first reads it in `prmt.b32` at slot 2276 (line 8065). Three other ordinary word loads fall between them. On the GPU, `LDS R181, [R128+UR7]` at PC `0x76a0` feeds `PRMT R176, R181, R136, R176` at `0x7a50`. Those 58 intervening instructions include 21 other word loads and four matrix loads. The combined schedule retains the eight-slot spacing for this pair. At another word load, line 8382, the distance to its permute doubles from four to eight slots, against 48 on the GPU. The four shorter distances occur at word loads on lines 10224, 10227, 10230 and 10233. A shorter example appears at PTX lines 7893–7902. The original simulator schedules a load, its reciprocal, a second load and its reciprocal. Both the revised schedule and the production PCs `0x7470` through `0x74a0` issue the two loads before either reciprocal.

The scalar hoist alone reverses 89 instruction pairs relative to the revised tensor schedule with the hoist disabled. Across the entire kernel, 39 distinct word loads cross 75 byte-permute and 14 reciprocal instructions in total. At each reversal the corresponding production LDS precedes the uniquely matched register instruction. The open interval between the native PCs contains only arithmetic, shared-memory or tensor instructions. None of the 89 intervals crosses a SASS label or control-flow or synchronization instruction. [All crossed pairs and native PCs](crossings.csv)

## Scope and verification

Region boundaries are the labels in the simulator's `guide.input.ptx`. BB0_93 contributed 3,801,600 lane events and BB0_123 contributed 3,194,880, together 64.40% of the run's 10,864,324 per-line events. This denominator is the sum of the simulator's line-statistics `count` column. It includes events recorded by the per-lane instruction executor. Execution time uses a separate kernel-cycle counter. [Baseline simulation](../../query-calibration/attention/results/v4-32/simulation.log.gz)

The source-line-annotated guide and production cubins have byte-identical 59,520-byte kernel text sections (SHA-256 `202a9fef3b1a8df6465a35e798b6cb854f93abefcde51fd6f3ffe0bcf2124456`). Their disassemblies agree at all 3,720 PC offsets. The comparison joins each scheduled PTX load and first consuming instruction to their specific SASS opcodes through the guide's line tags, checks that the consumer reads the physical destination register of the load, and verifies both PC offsets and instruction operands against the hardware profile. [Original kernel image identities](../../query-calibration/attention/results/kernel-images.sha256)

The scan covers all 231 executed scalar ordinary shared loads in these regions. It omits a linear distance for 28 word-load-to-FFMA pairs that cross a SASS branch. For a halfword load at PTX line 6356, the conservative four-register tensor-operand check overlaps the loaded register, so the first-use distance is also omitted. The CSV retains all 29 pairs, including their PC counters. Aggregate PC counters cannot reconstruct a warp-by-warp timeline through a branch or assign a duration to a scheduling gap.

## Reproduction

Run the following from this directory with the preserved ProArt inputs, or supply the output directory from the scalar-23/vector-32 query replay, its production cubin, the hardware per-PC CSV and the revised replay directory. Python reads the kernel text directly from the ELF sections and accepts a plain or gzipped hardware CSV. Running the check on ProArt reproduced the archived CSV byte for byte.

```bash
run_root="$HOME/work/e4-query-calibration-20261202-attn"
python3 analyze.py "$run_root/v4-32-713" \
    "$run_root/embedded/native-713/attention_row.4.sm_120a.cubin" \
    ../hardware/source.csv.gz "$HOME/work/e4-ptx-order-20261202/final-full-query" | diff - load-uses.csv

revised="$HOME/work/e4-ptx-order-20261202"
python3 verify_crossings.py "$revised/final-combined-query" "$revised/final-full-query" \
    "$run_root/v4-32-713/sass_ptxline/module-b90XqW/guide.sass" | diff - crossings.csv
```

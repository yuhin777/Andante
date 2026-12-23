# Full Folded boundary stimulus

Use the [historical isolated engine](../README.md) at `140585b` for this stimulus. Use [cluster replay](../cluster/README.md) for shared FP4. Generate paired gate-replay inputs from the matching functional RTL. The projection contains one controller for hart zero of two and the full engine. The host supplies descriptor and cache-client service. The router, SMEM arbitration, shared L2 and DRAM lie outside this boundary.

Run from the repository root with Verilator, a C++17 compiler and Python 3. Provide a fresh output directory outside the source tree and the same [Vortex FPU](../../../../../openbpu4/tools/prepare-fpu.sh) snapshot as the mapped pair.

```sh
trace=experiments/level3-rtl/e13-ppa/replay/trace
"$trace/run.sh" "$FPU" "$OUT"
```

The default cases use the [engine fixture and reference](../../../../../openbpu4/test/folded/engine/engine.cpp). Both exercise two H64 rows and Top-512. The fixture uses E2M1 values of either sign with unit magnitude, power-of-two scales and signed FP32 weights. The independent CPU reference computes exact dots for this subset. It checks every emitted rank and all offered write lines, including IDs under stalls, tie ordering and padding.

* `tiny` uses bounds 33 and 29. An extra group interval on the final reply for the second K block forces a wait.
* `merge` uses bounds 1048 and 1050 for intermediate and final selection with radix split and compaction.

Pass the local E7 `results` directory as a third argument to include `csa`, `dots3` and `full-csa`. The [paired input loader](../../../../../openbpu4/test/folded/score/quad_inputs.py) requires the frozen D32 manifest in `20261215-v2-cim-d32/workload` and the referenced E6 archives. It verifies the full operand digest before extracting request zero, rows zero and one and the first 66 K groups for the two short cases. These are bounded synthetic E6 prefixes with the same bounds, addresses, line service and Top-512 budget as `merge`. The [arithmetic oracle](../../../../../openbpu4/test/folded/score/quad_vectors.py) independently recomputes every included rank using both K64 boundaries and ordered FP32 accumulation. Rank words must also match the archived stream. A full sort selects winners under the local bounds. Do not interpret either prefix as a complete application run or as checkpoint activations.

For `full-csa` keep both full causal row limits from the same request and all required K groups, including the masked tail. The rank reader requires equal original limits in this case. This is a complete two-row Indexer transaction. The local descriptor, hart count, memory aperture, write retirement and cache service are still the fixture's. It does not execute the other hart or the Main kernel.

## Sampling and accounting

Each `.hex` row contains hexadecimal input, expected output and compare mask. Concatenate each direction in declaration order, most significant field first, skipping the clock. Settle at low clock, check `(outputs & mask) == expected`, then apply the rising edge. Unqualified payloads are masked only for comparison. Replay their internal transitions. Each `.events` row is a decimal bit vector of passive RTL events. Each `.json` file records port widths, event names in MSB-first order, hashes, counts and half-open sample ranges.

Each case starts with one reset and four idle samples. The controller stalls the descriptor request for two edges. The response arrives one edge after acceptance. Read acceptance is disabled at sample indices divisible by seven. Read responses arrive eight cycles after acceptance except for the directed `tiny` stall. Each line write stalls for two cycles and retires 24 cycles after acceptance. Inputs hold their last data when invalid. These are imposed diagnostic service conditions and cannot establish whole-system performance.

Use `[begin,end)` for the probe through final write retirement. The last eight samples are idle. `start` is the engine submission index. Charge transitions into the selected samples and dwell for the selected samples, never joining unrelated streams. Phase counts partition this interval. Reads and writes can overlap the scoring phases. `merge_begins` marks contiguous merge intervals, which may service two consecutive rows.

The passive event fields count RTL predicates. Candidate reads expand each split to eight lanes and each other read to one. Mask reads and writes are paired one edge apart. Each live D128 consumes four query words and one metadata word. Each group consumes three K lines for each of 16 slots and fills 17 K lines. Compare these predicted counts to the mapped bank enables before adding SRAM costs.

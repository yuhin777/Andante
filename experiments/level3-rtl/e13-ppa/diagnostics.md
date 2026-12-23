# ASIC engineering checks and archived recipes

Use the [E7 driver](../e7-asic/README.md) for the complete cluster comparison.

The two-core [cluster profile](../../../openbpu4/asic/README.md) binds 111 Native SRAMs and 143 Andante SRAMs. Both include one 512 × 196-bit Tag bank. Each Andante core adds four Q banks, one metadata bank, two K slots, eight 640 × 51-bit Top-K banks and one shared mask store. The scorer contains the shared K64 datapath. Charge it once in the whole-cluster map, including cycles spent on native MMA. Submodule estimates overlap the cluster totals.

Choose the boundary for the claim before replaying any activity.

- Use [cluster replay](replay/cluster/README.md) for matched Native and
  Andante mappings. Keep Index-only and complete attention windows separate.
  Use the documented transfer proof when reusing activity after timing repair.
- Use [Folded Indexer replay](replay/README.md) for the historical C12 and independent Quad comparison
  through selection and write retirement. This comparison excludes Native
  software and shared cluster resources.

Prepare new jobs with the [ASIC flow](../../../openbpu4/asic/README.md).
For a 3333 ps cluster screen, include targeted closure after the two
regular buffering passes. Retain both graphs and their own timing evidence.
Keep campaigns, sampling decisions and run records here. Use the exact
tagged scripts and local artifacts below when replaying a historical graph.

Follow the [physical accounting rules](../../../doc/openbpu4/folded/experiments.md#physical-evidence).
Bind both edges of the activity window to the same work, active heads and
absolute memory service in each pair. Record the
mapped design identity, clock and units, PVT, load and timing assumptions,
activity coverage, and the ownership of each memory, clock and monitor cost.
Report ASAP7 logic and storage estimates separately. A complete two-request
window with all Indexer heads and 16 CSA Main heads supports an energy
estimate for that workload. Keep it separate from Index-only activity and
[full-head throughput](../e14-fpga/stream/README.md). Timing alone cannot
qualify a netlist for power.

Distinguish the Folded scheduling and hardware benefit from the cost of the
compute macro. Compare conventional arithmetic, optimized nearby arithmetic
and the integrated macro at equal capacity, precision and throughput. Give
the nearby implementation the same retained key and exact reductions. Count
drivers, captures, control and wires once. A change in array shape or
placement needs its own comparison. The production RTL infers ordinary
memory and does not require a custom bitcell.

## Reproduce historical experiments

Read each recipe at its matching tag. Paths below are relative to
`experiments/level3-rtl/e13-ppa/` unless marked as repository paths.

| Tag and revision | Entry points and scope |
| --- | --- |
| `openbpu4/v1-physical` (`e89ae26`) | `asap7/README.md`, `neurosim/README.md` and `service/README.md` describe the earlier folded pair. `FOLDED.md` covers SKY130. |
| `openbpu4/c12` (`4557017`) | `v2/README.md` covers block and cluster screens. See `v2/barrier-screen.md`, `v2/tracker_screen.md`, `v2/smem_screen.md`, `v2/root_repair.md`, `v2/c12_point.md` and `v2/power_c12/README.md` for controls, timing and activity diagnostics. |
| `openbpu4/d32-macro` (`75dc167`) | `v2/cim_d32/README.md` indexes operand reconstruction, arithmetic, reuse, read-port, decoder, column, glitch and layout experiments. Start the standalone scorer comparison in `v2/cim_d32/macro/README.md`. Its extraction requires the pre-integration C12 scorer. |
| `openbpu4/fold-quad` (`e55c734`) | Repository path `test/openbpu4_andante/score/quad.py` checks the first integrated four-product implementation. Use the [current regression](../../../doc/openbpu4/folded/verification.md#retained-key-d32-regression) for a new checkout. |

Fetch the selected tag and inspect the complete source in a fresh directory.
Run this example from the repository root.

```sh
tag=openbpu4/d32-macro
git fetch origin "refs/tags/$tag:refs/tags/$tag"
git rev-parse "$tag^{commit}"
archive=$(mktemp -d)
git archive "$tag" | tar -xf - -C "$archive"
cd "$archive/experiments/level3-rtl/e13-ppa/v2/cim_d32"
cat README.md
```

For recipes that read Git history, use a separate checkout at the same tag.
The tags contain source only. Supply the matching archives under the original E12 and E13 IDs,
prepared Vortex FPU, technology files and tool versions listed in each recipe.
Keep original inputs intact and use a fresh results directory. Preserve the
[run record](../../run-record.md) and all measurements in the main checkout's
local `experiments/level3-rtl/e13-ppa/results/<run-id>/` directory.

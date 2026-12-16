# U250 automatic placement

This experiment starts at the [production kernel package](../../../../openbpu4/fpga/README.md).
Use Linux, GNU coreutils, Python 3, Vivado and Vitis 2023.2 and the
`xilinx_u250_gen3x16_xdma_4_1_202210_1` platform. Run `test.sh` for
offline CLI, digest, clock and DFX checks. The test substitutes tools
and does not synthesize a design.

From the repository root, source the vendor environments and select
a new local scratch directory on the implementation machine.

```bash
work=$(mktemp -d)
export OB4_BUILD="$work/package"
for fold in 0 1; do
    ENABLE_FOLD=$fold openbpu4/fpga/u250/build.sh --package-only
done
run="$PWD/experiments/level3-rtl/e14-fpga/autoplace/run.sh"
"$run" link "$work/native" native 40 "$OB4_BUILD/u250_ip/openbpu4_xrt.xo"
"$run" link "$work/andante" andante 40 "$OB4_BUILD/folded/u250_ip/openbpu4_xrt.xo"
"$run" implement "$work/native" spread
"$run" compare "$work/native" spread
"$run" implement "$work/andante" balance
"$run" compare "$work/andante" balance
```

The paired example uses the Native G and Andante K recipes. Reuse
the matching XO for each additional link. Use separate link directories
for 25 MHz. Each arm can reuse its own optimized DCP for another recipe.
Pass the same recipe to both `implement` and `compare` for that arm.
Preserve the entire link directory. Each invocation requires a new output
directory for the requested stage. The generated clock and board
assumptions are specific to this platform.

| Recipe | Placer | Router |
| --- | --- | --- |
| `spread` | `AltSpreadLogic_high` | `AlternateCLBRouting` |
| `balance` | `SSI_BalanceSLRs` | `MoreGlobalIterations` |

Both recipes release `DONT_PARTITION` on the CU, clear kernel SLR
assignments through the hierarchy and retain the PCIe register slices.
The platform RP remains hard and routing stays contained. The scripts
replay only the matching child Pblock flags from the platform hook when
an optimized checkpoint reload has reset those flags. They preserve
HDPR-5 at Error and introduce no timing exceptions. The two recipes
change multiple variables. Compare the resulting implementations as
a whole. The spread run at 40 MHz uses eight implementation threads,
the other cases four. Record host CPU affinity and tool builds separately.

## Evidence to check

1. Check the source revision, arm, XO, `config` and all digest files.
   Inspect `checkpoint.tsv` for both cores and the expected Folded
   engines. Confirm the wizard input, divider, actual CU paths and
   reset domain alongside the control, PCIe and platform clocks.
   Verify the DDR bank in the final link.
2. Keep `hints.tsv`, `pipeline.tsv`, `restore.tsv` and the pin inventories.
   The optimized and placed checkpoints must agree on the automatic
   ranges. The router can consume the ranges. A routed design still
   requires a complete name match, unchanged locked nodes and DFX
   verification against the locked platform. Inspect the actual
   `verify/comparison.rpt` verdict.
3. Check every routable net, route errors, endpoint counts and all
   setup, hold, pulse-width and bus skew slacks. Inspect both core
   path samples in `clocks.tsv` and the Folded Query RAM reports.
   Compare any I/O coverage differences with the platform. Audit DRC,
   bitstream checks and clock crossings, including IP and static logic.
   The scripts save timing failures for analysis. Successful report
   collection alone grants no deployment approval.
4. After review, back up the original link tree. Use Vitis
   [`--reuse_impl`](https://docs.amd.com/r/2023.2-English/ug1393-vitis-application-acceleration/v-General-Options)
   in that same link directory with the same link arguments and the
   absolute path of the verified `routed.dcp`. Check the imported DCP
   digest, target, image UUID, interface UUID, clock topology, kernel
   arguments and DDR connectivity. A fixed wizard clock may differ
   from the scalable clocks displayed by XRT.
5. Follow the [board procedure](../../../../openbpu4/fpga/README.md#run-on-a-reserved-board)
   after verifying availability. Keep host, input and output digests,
   device cycles, command logs and reconfiguration records. Distinguish
   device cycles, host elapsed time and external memory service.

Store the complete record in the local E14 results archive. Preserve
failed checkpoints and their original exit status alongside any separate
readback. Do not reuse a partially routed image.

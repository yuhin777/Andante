# Eight-lane M3 replay

Run from the repository root. The build needs a native C++17
compiler and the RV64 bare-metal toolchain (`CROSS_COMPILE` defaults to
`riscv64-unknown-elf-`).

```sh
msa=integration/openbpu4/baseline/msa
out=$(mktemp -d)
bash "$msa/build.sh" "$out" shared
# Launch the baseline with code.bin, ddr.bin, and expected_ctas_per_core=2.
python3 "$msa/check.py" "$out" "$out/readback.bin" --cores 2
```

For the diagnostic arm append `idx` to the build command and use a separate
output directory. Launch it only with `ENABLE_IDX=1`. On U250 first check
bit 31 of AXI4-Lite register `0x064`. Both arms use the same checker.

Use `distinct` in place of `shared` for the isolation run. Within each arm,
both modes use the same 32 KiB I-RAM image. The 16 MiB DDR image starts at physical address
`0x100000000`. A word at offset `0x20000` selects the input-pool stride
(`0` or `0x40000`). Distinct pools swap the two MXFP4 cases on odd harts
and add twice the hart ID to the BF16 values. Each core launches two one-warp
CTAs, then reaches `0x80004000`.

The native kernel copies Q once per CTA and scores three blocks. Each tile uses two
K64 products. The next pair of keys can arrive while the current pair computes,
and the warp reads the previous result while the next tile computes.

The diagnostic kernel copies only the BF16 query. It publishes a 128-byte
descriptor at `0x0800ff80`, fences SMEM and submits operation 24 to slot 2.
Rejection records an error and skips the wait and gathers. After a successful
wait the kernel validates both IDs, padding, three maxima and the zero tail
at `0x0800e000`. It records the returned scores and gathers both returned IDs.
Each arm uses four BF16 QK and eight BF16 PV products per selected block.
Diagnostic stacks occupy SMEM offsets `[0x8000,0xc000)`. The build sums all
static kernel frames to check the 2 KiB budget per lane.

The host builds `oracle.bin` and the FP64 `ideal.bin` sidecar from the
[logical tensor reference](../../../vortex/msa/fixture.hpp) before execution.
Only `ddr.bin` and `code.bin` go to the device.
The checker requires exact [E14](../../../../experiments/level3-rtl/e14-fpga/README.md)
records for every launched core and unchanged bytes elsewhere, including the
unused workspaces. It reports the maximum absolute error against the dense
reference across all outputs and enforces a 0.125 limit on the unshifted
fixture (all shared harts and distinct hart 0). Check release counts, faults,
drain, write strobes and hardware counters in the cluster harness separately.

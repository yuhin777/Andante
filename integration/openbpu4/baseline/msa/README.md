# Eight-lane M3 replay

Run on the RTX 5080 from the repository root. The build needs a native C++17
compiler and the RV64 bare-metal toolchain (`CROSS_COMPILE` defaults to
`riscv64-unknown-elf-`).

```sh
msa=integration/openbpu4/baseline/msa
out=$(mktemp -d)
bash "$msa/build.sh" "$out" shared
# Launch the baseline with code.bin, ddr.bin, and expected_ctas_per_core=2.
python3 "$msa/check.py" "$out" "$out/readback.bin" --cores 2
```

Use `distinct` in place of `shared` for the isolation run. Both modes use the
same 32 KiB I-RAM image. The 16 MiB DDR image starts at physical address
`0x100000000`. A word at offset `0x20000` selects the input-pool stride
(`0` or `0x40000`). Distinct pools swap the two MXFP4 cases on odd harts
and add twice the hart ID to the BF16 values. Each core launches two one-warp
CTAs, then reaches `0x80004000`.

The kernel copies Q once per CTA and scores three blocks. Each tile uses two
K64 products. The next pair of keys can arrive while the current pair computes,
and the warp reads the previous result while the next tile computes. The
winner and local block each use four BF16 QK and eight BF16 PV products.
Weights and private lane stacks stay in SMEM.

The host builds `oracle.bin` from the [logical tensor reference](../../../vortex/msa/fixture.hpp)
before any device execution. Only `ddr.bin` and `code.bin` go to the device.
The checker requires exact [E14](../../../../experiments/level3-rtl/e14-fpga/README.md)
records for every launched core and unchanged bytes elsewhere, including the
unused workspaces. Check release counts, faults, drain and hardware counters
in the cluster harness separately.

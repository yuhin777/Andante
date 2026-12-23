# OpenBPU4 hardware

Use [files.f](files.f) from the checkout root and supply the generated Vortex FPU first. The [build guide](../README.md) describes all profiles. Run these checks with Verilator and the [pinned dependencies](../tools/README.md).

```sh
export OB4_BUILD="$(mktemp -d)"
openbpu4/tools/prepare-fpu.sh
openbpu4/test/folded/system/run.sh hierarchy
```

The hierarchy check elaborates both XRT variants. It checks the shared
K16, K32 and K64 datapaths, Direct Fetch, Vector and SIMT arithmetic.
Only Andante may instantiate the per-core Folded engines. Instance counts
check elaboration before synthesis or technology mapping.

Both two-core images use the [single-port Tag pipeline](../../doc/openbpu4/rtl_specs/cache/openbpu4_l2_cache.md). The Andante XRT hierarchy contains four shared K64 lanes, eight D32 banks and two shared heap pipelines across the two cores. Native instantiates four original FP4 dots. Check the [ASIC binding](../asic/README.md) separately for macro count and port shape.

- [core](core/) contains the SIMT datapath, memory hierarchy, command and barrier logic, cluster and XRT wrapper.
- [tensor](tensor/) contains K32, Direct Fetch and Vector hardware. [folded](folded/) contains the per-core Indexer selected by `ENABLE_FOLD`. Its [query banks](folded/openbpu4_cim_d32.sv) feed both K64 lanes.
- [streaming](streaming/) supplies the [four-tag reader, shared heap and ordered ID writer](../../doc/openbpu4/streaming.md). The legacy reader, candidate banks and merge selector in `folded/` are selected only with `OB4_FROZEN_C2`.
- [allegro](allegro/) supplies shared arithmetic and memory components. [vortex_blackwell](vortex_blackwell/) is a separately tested Vortex interface for the component suite. Its wrapper is outside the processor manifest.

The standalone component file lists in those two directories resolve paths from `openbpu4/`. See [component validation](../test/components.md). Platform-specific memory binding and packaging belong in [ASIC](../asic/README.md) and [FPGA](../fpga/README.md).

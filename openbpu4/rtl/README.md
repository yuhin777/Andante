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

- [core](core/) contains the SIMT datapath, memory hierarchy, command and barrier logic, cluster and XRT wrapper.
- [tensor](tensor/) contains K32, Direct Fetch and Vector hardware. [folded](folded/) contains the per-core Indexer selected by `ENABLE_FOLD`. Its [Scoring SRAM-CIM Banks](folded/openbpu4_cim_d32.sv) and [Top-K SRAM-CIM Banks](folded/openbpu4_cim_topk_bank.sv) implement the two [digital near-memory datapaths](../../doc/openbpu4/folded/proposal.md).
- [allegro](allegro/) supplies shared arithmetic and memory components. [vortex_blackwell](vortex_blackwell/) is a separately tested Vortex interface for the component suite. Its wrapper is outside the processor manifest.

The standalone component file lists in those two directories resolve paths from `openbpu4/`. See [component validation](../test/components.md). Platform-specific memory binding and packaging belong in [ASIC](../asic/README.md) and [FPGA](../fpga/README.md).

# OpenBPU4 dependencies

Run [prepare-fpu.sh](prepare-fpu.sh) from the checkout root with Git, Bash,
patch, Python 3.11 and Verilator. On first use it clones Vortex v3.0 into
`build/vortex`. To work offline, point `VORTEX_SOURCE` at a Git checkout
containing commit `7fe19369587c087f902c3e2bc2add612aa910a95`. Preparation
reads that commit with `git archive` and applies the [arithmetic patch](vortex-fpu.patch)
inside a temporary export.

The default output is `build/openbpu4/VortexFPU.sv` and its license.
Set the same absolute `OB4_BUILD` directory in the consuming tool. Refresh
after changing Verilator or the pinned inputs.

```sh
export OB4_BUILD="$(mktemp -d)"
openbpu4/tools/prepare-fpu.sh
openbpu4/test/folded/system/run.sh hierarchy
```

The separate [Vortex RV32 smoke kit](vortex/README.md) exercises the Vortex Blackwell integration. Run that kit from `openbpu4/` with a disposable Vortex working copy. It patches the external checkout in place. The OpenBPU4 RV64 build only needs the FPU preparation step.

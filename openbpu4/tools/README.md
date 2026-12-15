# OpenBPU4 dependencies

Run [prepare-fpu.sh](prepare-fpu.sh) from the checkout root with Git, Bash, patch and Python 3.11. It reads a pinned Vortex commit from `VORTEX_SOURCE` or a local clone, applies [the arithmetic patch](vortex-fpu.patch) in a temporary export and writes `VortexFPU.sv` to `OB4_BUILD`. Set the same absolute build directory in the consuming tool. Use a fresh directory after changing the pin or patch.

The separate [Vortex RV32 smoke kit](vortex/README.md) exercises the Vortex Blackwell integration. Run that kit from `openbpu4/` with a disposable Vortex working copy. It patches the external checkout in place. The OpenBPU4 RV64 build only needs the FPU preparation step.

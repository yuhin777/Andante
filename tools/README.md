# Repository tools

Run `python3.11 -B tools/check-layout.py` from a clean source checkout to check local documentation paths and section anchors, HDL manifests, platform boundaries and literal user-home paths in engineering sources. The check uses only the Python standard library.

[FlashGPU-Sim](flashgpu-sim/README.md) is a separate validation and calibration toolchain. It has its own runtime and build procedure. The [SM120 performance model](../sm120/README.md) runs independently. The pinned Vortex arithmetic adapter belongs to [OpenBPU4](../openbpu4/tools/README.md).

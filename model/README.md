# SM120 architecture model

This directory is the home for the shared Level 2 model. Keep the FlashGPU-Sim revision pin, integration patches or source changes, and reusable RTX 5080 hardware configuration here. Andante extensions belong here as well, including K64 FP4 resource reallocation, scoring, TopK, and asynchronous queue and memory behavior.

The Level 2 experiments consume a specific revision of this model. For example, the default TopK service rate belongs with the modeled unit. The values swept in a sensitivity study, its launch commands, and the resulting curve belong in E8. [Level 2 experiments](../experiments/level2-sm120/)

E4 supplies the measurements and validation record for each calibrated baseline. A run record identifies the model revision and any experiment-specific parameter overrides so another experiment can reproduce the same configuration. [E4 validation](../experiments/level2-sm120/e04-validation/README.md) · [Run record](../experiments/run-record.md)

## Frozen sparse-attention replay baseline

The E4 functional trial uses FlashGPU-Sim `b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd` with the archived CSA integration. One patch combines the original index bridge, attention, low-precision MMA, indexer, PTX scheduling, producer and shared-transfer-width changes. The baseline runs the FlashInfer software attention kernel with the optional Andante producer disabled. [Simulator source](https://github.com/FlashGPU-Sim/FlashGPU-Sim/tree/b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd) · [Integration patch](flashgpu-sm120.patch)

The archived preset models 84 SMs, eight memory channels, 64 MiB L2 and 16 active TMA transactions per SM. It charges the full vector or matrix width for shared transfers and uses a shared service budget of 63 B per SM core cycle. Its four clock domains run at 2,857/2,857/2,317/14,801 MHz for core/interconnect/L2/DRAM. Kernel launch latency is zero. The MXFP4 K64 tensor instruction uses a 25-cycle result latency and a 17-cycle initiation interval. The host implementation evaluates the scaled dot products in double precision and rounds the resulting accumulator to FP32. Execution uses PTX with SASS-guided reordering. The checked-in preset includes the interconnect configuration and the scheduler's opcode hints. These values came from the archived model and were frozen before the E4 trial. [Preset](rtx5080/gpgpusim.config) · [Opcode hints](rtx5080/sass_primary_hints.rules)

On Linux use CUDA 13.2 with `nvcc`, `cuobjdump` and `nvdisasm`, GCC/G++ 13, Make, flex, bison, m4, makedepend, zlib and GL/X11 development headers. From the Andante repository root, point `sim` at a fresh destination. If build tools and headers are installed under a private `dpkg-deb` extraction, export `DEPS_PREFIX` with its root. On ProArt the augmented toolkit resides at `$HOME/.local/share/remote-rtx5080/envs/andante-csa-sim-b3378cb/toolkit` and the corresponding package extraction at its sibling `deps`.

```bash
git clone https://github.com/FlashGPU-Sim/FlashGPU-Sim.git "$sim"
git -C "$sim" checkout --detach b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd
export CUDA_INSTALL_PATH=/usr/local/cuda-13.2
bash model/build.sh "$sim"
```

Each replay needs its own directory containing all three files from `model/rtx5080/`. Source `setup_environment` from the simulator checkout in a Bash shell before starting the application and verify `ldd` resolves `libcudart` into that checkout. Leave `ANDANTE_GROUPS` and `ANDANTE_PRODUCER` unset for the software baseline. [E4 validation and replay commands](../experiments/level2-sm120/e04-validation/README.md)

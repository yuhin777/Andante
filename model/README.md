# SM120 architecture model

This directory is the home for the shared Level 2 model. Keep the FlashGPU-Sim revision pin, integration patches or source changes, and reusable RTX 5080 hardware configuration here. Andante extensions belong here as well, including K64 FP4 resource reallocation, scoring, TopK, and asynchronous queue and memory behavior.

The Level 2 experiments consume a specific revision of this model. For example, the default TopK service rate belongs with the modeled unit. The values swept in a sensitivity study, its launch commands, and the resulting curve belong in E8. [Level 2 experiments](../experiments/level2-sm120/)

E4 supplies the measurements and validation record for each calibrated baseline. A run record identifies the model revision and any experiment-specific parameter overrides so another experiment can reproduce the same configuration. [E4 validation](../experiments/level2-sm120/e04-validation/README.md) · [Run record](../experiments/run-record.md)

## RTX 5080 sparse-attention model

The model uses FlashGPU-Sim `b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd` with the CSA integration for the index bridge, attention, low-precision MMA, indexer, PTX scheduling, optional producer and shared-memory transfers. The software attention kernel runs with the Andante producer disabled. [Simulator source](https://github.com/FlashGPU-Sim/FlashGPU-Sim/tree/b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd) · [Integration patch](flashgpu-sm120.patch)

The preset models 84 SMs, eight memory channels, 64 MiB L2 and 16 active TMA transactions per SM. Its core/interconnect/L2/DRAM clocks are 2,857/2,857/2,317/14,801 MHz. Kernel launch latency is zero. The MXFP4 K64 tensor instruction uses a 25-cycle result latency and a 17-cycle initiation interval. The host implementation evaluates the scaled dot products in double precision and rounds the accumulator to FP32. Execution uses PTX with SASS-guided reordering. [Preset](rtx5080/gpgpusim.config) · [Opcode hints](rtx5080/sass_primary_hints.rules)

### Shared-memory service

The physical RTX 5080 sustained 127.29 B/SM-cycle on a stream of independent full-warp `ldmatrix.sync.aligned.m8n8.x4.shared.b16` instructions. The preset rounds this measurement to 128 B/SM-cycle, equivalent to four 128 B grants for a full 512 B load. This calibration measures throughput. It does not establish dependent-load latency or the hardware policy for concurrent TMA and matrix traffic. [Paired hardware and simulator measurements](../experiments/level2-sm120/e04-validation/matrix-load/README.md)

At each SM core edge the arbiter samples a local x4 matrix load in the LSU dispatch register alongside outstanding requests from other clients. A load promoted from the LDSM queue is eligible starting at the next edge. Grants advance the byte count during the existing dispatch delay. The instruction can leave once both its dispatch delay and remaining bytes reach zero and the output stage accepts it. A stalled output retains the paid transfer.

`-gpgpu_shmem_ldmatrix_bytes_per_cycle 128` sets the physical aggregate budget. The existing rotating arbiter accounts for every granted byte. `-gpgpu_shmem_bytes_per_cycle 63` caps aggregate service for ordinary LSU operations, TMA landing, DSM ingress and the optional index unit. With the preset, if a TMA landing receives 63 B, the matrix load can receive at most 65 B on that edge. The x1 and x2 forms, matrix stores and other local transfers use the ordinary LSU path. Setting the matrix option to zero or omitting it restores the serial dispatch and grant timing of the frozen model.

### Frozen E4 replay

Andante revision `827901dde2bae2ab08bfc33113e50982316de6ac` contains the historical integration and 63 B/SM-cycle preset used for the original E4 tables. Extract the matching patch, build script and all preset files together to reproduce that runtime.

```bash
mkdir -p "$frozen"
git archive 827901dde2bae2ab08bfc33113e50982316de6ac model | tar -x -C "$frozen"
```

### Build and replay

On Linux use CUDA 13.2 with `nvcc`, `cuobjdump` and `nvdisasm`, GCC/G++ 13, Make, flex, bison, m4, makedepend, zlib and GL/X11 development headers. From the Andante repository root, point `sim` at a fresh destination. When upgrading from the frozen patch, build in a new simulator checkout so that existing experiments can keep using their archived runtime. If build tools and headers are installed under a private `dpkg-deb` extraction, export `DEPS_PREFIX` with its root. On ProArt the augmented toolkit resides at `$HOME/.local/share/remote-rtx5080/envs/andante-csa-sim-b3378cb/toolkit` and the corresponding package extraction at its sibling `deps`.

```bash
git clone https://github.com/FlashGPU-Sim/FlashGPU-Sim.git "$sim"
git -C "$sim" checkout --detach b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd
export CUDA_INSTALL_PATH=/usr/local/cuda-13.2
bash model/build.sh "$sim"
```

For the frozen build, invoke `bash "$frozen/model/build.sh" "$sim"` and use the preset files from `$frozen/model/rtx5080/`. Each replay needs its own directory containing all three files from the selected preset. Source `setup_environment` from the simulator checkout in a Bash shell before starting the application and verify `ldd` resolves `libcudart` into that checkout. Leave `ANDANTE_GROUPS` and `ANDANTE_PRODUCER` unset for the software baseline. [E4 validation and replay commands](../experiments/level2-sm120/e04-validation/README.md)

### Shared-memory regression checks

All nine `SmemService` Google Tests passed with GCC 13.3 on ProArt. They include the four-grant 512 B transfer, the two aggregate caps under contention, progress for competing clients and repeated ordinary LSU requests within one core cycle. From the repository root, set `gtest` to the GoogleTest source directory containing `include/gtest` and `src/gtest-all.cc`, then run the focused suite.

```bash
scratch=$(mktemp -d)
g++ -std=c++17 -O2 -pthread -I"$gtest" -I"$gtest/include" \
    "$sim/tests/src/unit/smem_service_test.cc" \
    "$gtest/src/gtest-all.cc" "$gtest/src/gtest_main.cc" -o "$scratch/smem_service_test"
"$scratch/smem_service_test"
```

For a configuration with two LSU subcycles per core cycle and eight LDSM queue entries, the 4- and 16-iteration x4 probes completed in 17,344 and 54,461 core cycles. Both runs checked every component on all 3,072 lanes. Their differential throughput was 127.13 B/SM-cycle. This configuration exercises LSU retries and queue admission outside the primary RTX 5080 preset. Set `bw2` to the SM120a probe executable. [Probe build instructions](../experiments/level2-sm120/e04-validation/matrix-load/native/) · [One-SM runner](../experiments/level2-sm120/e04-validation/matrix-fix/run-bandwidth.sh)

```bash
cp -R model/rtx5080 "$scratch/ports2"
cat >> "$scratch/ports2/gpgpusim.config" <<'CFG'
-gpgpu_mem_unit_ports 2
-gpgpu_mio_ldsm_queue_depth 8
CFG
for loops in 4 16; do
    bash experiments/level2-sm120/e04-validation/matrix-fix/run-bandwidth.sh \
        "$sim" "$scratch/ports2" "$bw2" 128 "$loops" "$scratch/result-$loops"
done
```

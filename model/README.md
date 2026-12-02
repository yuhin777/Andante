# SM120 architecture model

This directory is the home for the shared Level 2 model. Keep the FlashGPU-Sim revision pin, integration patches or source changes, and reusable RTX 5080 hardware configuration here. Andante extensions belong here as well, including K64 FP4 resource reallocation, scoring, TopK, and asynchronous queue and memory behavior.

The Level 2 experiments consume a specific revision of this model. For example, the default TopK service rate belongs with the modeled unit. The values swept in a sensitivity study, its launch commands, and the resulting curve belong in E8. [Level 2 experiments](../experiments/level2-sm120/)

E4 supplies the measurements and validation record for each calibrated baseline. A run record identifies the model revision and any experiment-specific parameter overrides so another experiment can reproduce the same configuration. [E4 validation](../experiments/level2-sm120/e04-validation/README.md) · [Run record](../experiments/run-record.md)

## RTX 5080 sparse-attention model

The model uses FlashGPU-Sim `b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd` with the CSA integration for the index bridge, attention, low-precision MMA, indexer, PTX scheduling, optional producer and shared-memory transfers. The software attention kernel runs with the Andante producer disabled. [Simulator source](https://github.com/FlashGPU-Sim/FlashGPU-Sim/tree/b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd) · [Integration patch](flashgpu-sm120.patch)

The preset models 84 SMs, eight memory channels, 64 MiB L2 and 16 active TMA transactions per SM. Its core/interconnect/L2/DRAM clocks are 2,857/2,857/2,317/14,801 MHz. Kernel launch latency is zero. The MXFP4 K64 tensor instruction uses a 25-cycle result latency and a 17-cycle initiation interval. The host implementation evaluates the scaled dot products in double precision and rounds the accumulator to FP32. Execution uses PTX with SASS-guided reordering. [Preset](rtx5080/gpgpusim.config) · [Opcode hints](rtx5080/sass_primary_hints.rules)

### SASS-guided instruction order

The RTX 5080 preset recognizes the production spelling of the x4 matrix load, BF16 K16 MMA and E4M3 K32 MMA. These map to `LDSM.16.M88.4`, `HMMA.16816.F32.BF16` and `QMMA.16832.F32.E4M3.E4M3` in the CUDA 13.2 SM120a attention cubin. The rule file retains the upstream CUDA 12.8 metadata for its original mappings. [Opcode hints](rtx5080/sass_primary_hints.rules) · [Production instruction comparison](../experiments/level2-sm120/e04-validation/schedule-check/hotloop/)

The optional `[shared_load_crossing]` rules let a scalar shared load issue before adjacent independent register arithmetic when its matched SASS instruction appears first. Both PTX lines must map unambiguously to the configured native opcodes in the same straight-line region. A native label, synchronization or unrecognized instruction separates regions. The pass checks register aliases, load addresses, destinations and predicates. It preserves the order and number of all PTX memory accesses, including volatile reads. A missing or ambiguous match keeps the load on its original side of that instruction. Omitting the rule section disables this step.

On ProArt all 27 focused scheduler tests passed, including address and result hazards, volatile load order, PTX synchronization, ambiguous native mappings, and native branch and target boundaries. [Query replays and scheduler controls](../experiments/level2-sm120/e04-validation/schedule-check/)

### Shared-memory service

The preset models a single 128 B/SM-cycle physical budget. An independent full-warp stream of `ldmatrix.sync.aligned.m8n8.x4.shared.b16` sustained 127.29 B/SM-cycle on the RTX 5080. The ordinary-load calibration uses separate streams of scalar and four-element 32-bit PTX shared loads. These throughput probes measure independent instructions. Dependent-load latency and concurrent TMA arbitration require separate measurements. [Matrix measurements](../experiments/level2-sm120/e04-validation/matrix-load/README.md) · [Ordinary-load measurements](../experiments/level2-sm120/e04-validation/shared-load-fix/)

| Request on the RTX 5080 preset | Maximum grant per SM core edge | When byte service starts |
| --- | ---: | --- |
| Local ordinary PTX `ld` with one 32-bit word per lane | 64 B | During dispatch |
| Local ordinary PTX `ld` with four 32-bit words per lane, or local `ldmatrix.x4` | 128 B | During dispatch |
| Other LSU operations using the local byte service, TMA landing, DSM ingress and the optional index unit | 63 B in aggregate | LSU requests after dispatch, other clients on their existing request paths |

At each core edge the rotating arbiter samples the LSU dispatch register and outstanding client requests. A head promoted during an LSU subcycle becomes eligible at the next core edge. The grant reduces that instruction's remaining bytes while its existing dispatch delay counts down. Bank conflicts can keep the instruction in dispatch after all bytes are paid. Downstream backpressure retains the paid transfer. Active lanes and live vector components determine the returned payload. A broadcast charges its returned payload while the existing bank calculation handles repeated addresses.

`-gpgpu_shmem_ldmatrix_bytes_per_cycle 128` sets the physical ceiling. `-gpgpu_shmem_scalar_load_bytes_per_cycle 64` enables overlap for the two ordinary forms and sets the scalar ceiling. The four-element form can use the entire physical grant. Signed, unsigned, bit and floating-point 32-bit elements use the same service. Other element counts and widths retain their prior timing pending calibration. `-gpgpu_shmem_bytes_per_cycle 63` sets the aggregate serial-client cap. For example, a TMA grant of 63 B leaves up to 65 B for a vector or matrix load, or 64 B for a scalar load.

Omitting the scalar option or setting it to zero restores the matrix-only behavior. Omitting the physical option or setting it to zero restores serial byte service for every local load. The historical E4 runtime and preset can also be extracted together as described below.

### Load result latency

After dispatch and byte service, a local scalar 32-bit PTX load enters the shared return pipeline at depth 23 (`-gpgpu_smem_scalar_word_latency`). A local four-element 32-bit PTX load enters at depth 32 (`-gpgpu_smem_v4_word_latency`). The common depth is 29 for other shared-load forms, including matrix loads. The optional `-gpgpu_smem_unsigned_halfword_latency 21` matches the measured 28-cycle dependent-chain slope for scalar local `b16` and `u16` loads. The preset leaves this override disabled because it increased both query-zero replay times. A zero override inherits the common depth. The per-warp dependent-load interval also includes issue and writeback. The calibration uses a single warp chasing addresses through shared memory. [Latency measurement](../experiments/level2-sm120/e04-validation/query-calibration/latency/)

The memory decoder uses IPoly across 32 subpartitions. A fixed-work GEMM stride sweep on RTX 5080 supported this choice over consecutive mapping. The physical address hash remains unknown. [Stride measurements](../experiments/level2-sm120/e04-validation/partition-stride/) · [Halfword latency and E4 validation](../experiments/level2-sm120/e04-validation/final-calibration/)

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

All 10 `SmemService` Google Tests passed with GCC 13.3 on ProArt. The suite covers the four-grant 512 B transfer, both aggregate caps under contention, progress for competing clients, repeated LSU requests within one core cycle and simultaneous scalar and TMA grants. From the repository root, set `gtest` to the GoogleTest source directory containing `include/gtest` and `src/gtest-all.cc`, then run the focused suite.

```bash
scratch=$(mktemp -d)
g++ -std=c++17 -O2 -pthread -I"$gtest" -I"$gtest/include" \
    "$sim/tests/src/unit/smem_service_test.cc" \
    "$gtest/src/gtest-all.cc" "$gtest/src/gtest_main.cc" -o "$scratch/smem_service_test"
"$scratch/smem_service_test"
```

A secondary configuration uses two LSU subcycles per core cycle and eight LDSM queue entries. The 4→16 loop check tests the grant limit across LSU subcycles. Each launch checked the outputs of all 3,072 lanes.

| Instruction and timing mode | 4-loop core cycles | 16-loop core cycles | Payload B/SM-cycle |
| --- | ---: | ---: | ---: |
| Scalar 32-bit, current preset | 9,703 | 28,206 | 63.75 |
| Four 32-bit words, current preset | 16,827 | 54,067 | 126.71 |
| Matrix x4, matrix-only control | 17,344 | 54,461 | 127.13 |

Set `bw_dir` to the directory containing the SM120a probe executables `bw0`, `bw1` and `bw2`. [Probe source](../experiments/level2-sm120/e04-validation/matrix-load/attention_bandwidth.cu) · [Ordinary-load replay](../experiments/level2-sm120/e04-validation/shared-load-fix/) · [Matrix-only replay](../experiments/level2-sm120/e04-validation/matrix-fix/run-bandwidth.sh)

```bash
cp -R model/rtx5080 "$scratch/ports2"
cat >> "$scratch/ports2/gpgpusim.config" <<'CFG'
-gpgpu_mem_unit_ports 2
-gpgpu_mio_ldsm_queue_depth 8
CFG
for loops in 4 16; do
    for form in 0 1 2; do
        mode=preset-loads
        if [[ $form == 2 ]]; then mode=matrix-only; fi
        bash experiments/level2-sm120/e04-validation/matrix-fix/run-bandwidth.sh \
            "$sim" "$scratch/ports2" "$bw_dir/bw$form" 128 "$loops" \
            "$scratch/result-$form-$loops" "$mode"
    done
done
```

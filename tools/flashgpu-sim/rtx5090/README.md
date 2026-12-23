# RTX 5090 instruction validation and calibration

Use this toolchain for independent instruction and calibration probes. The
[SRAM-CIM throughput model](../../../sm120/) runs directly on a CPU.

## Concurrent key reads

Build `rtx5090-indexer` to add the [optional series](indexer.series) and
[direct-fill generator](indexer/) after the ordinary `rtx5090` timing patches.
Use the [instruction replay driver](../../../experiments/level2-sm120/e04-validation/rtx5090/indexer/) for the disabled control,
isolated scan and concurrent attention cases. The ordinary publication build
and all three staged profiles retain their original patch selections and clocks.

## CSA software instruction probes

Use `bash tools/flashgpu-sim/build.sh rtx5090-csa "$BUILD"` in a fresh directory for the
[internal CSA instruction probes](../../../experiments/level2-sm120/e04-validation/rtx5090/csa/).
The target adds [CSA instruction support](csa.series) after the release
patches and [MXF4NVF4 recognition](csa-timing.series) after the timing patches.
It keeps the published `rtx5090` and `release-forward` patch sequences unchanged.
The sparse profile and memory configuration are shared across the two timing builds.

## Build the publication runtime

From a clean Andante checkout on Linux, use GCC 13, CUDA 13.2 (including `nvdisasm`), GNU Make, flex, bison, m4, zlib development headers, Git, curl, and Python 3. Set `BUILD` to a new directory with an existing parent. The build stages every clock profile against one runtime.

```bash
export BUILD="$PWD/flashgpu-release"
bash tools/flashgpu-sim/build.sh rtx5090 "$BUILD"
export SIM="$BUILD/simulator"
(cd "$SIM" && sha256sum -c "$BUILD/runtime.sha256" "$BUILD/runtime-tools.sha256")
```

The build fetches bytes 5,965,221,737–5,970,697,941 (inclusive) of the official ZIP. This range contains the complete simulator subtree and the ZIP64 central directory. The extractor verifies the range against SHA-256 `8c21a605ec5c4ca2f1e61ab864383c16c18ce8d82cb66983b9cb0efb6f0f7bc1` before unpacking. For an offline build, set `FLASHGPU_ARTIFACT` to the full `FlashGPU-sim-AE.zip` and run the same command. The archive has 5,970,697,942 bytes and publisher MD5 `41900aa0018aea795150406ed977dd2c`. [Zenodo record 21537301](https://zenodo.org/records/21537301) · [Pinned extractor](release-source.py)

The build applies the [ordered compatibility patches](release.series) and writes the source identities before compilation. `artifact.txt` identifies the ZIP range. `patches.sha256`, `sources.sha256`, and `runtime.sha256` identify the patch sequence, patched model sources and configs, and locally built library. The publication Makefiles include build-directory and debug information in the ELF. Compare source and preset identities across build locations and hash the exact library loaded for every replay. Use `JOBS` to set build parallelism, `CUDA_INSTALL_PATH` for the toolkit root, and optionally `DEPS_PREFIX` for extracted Ubuntu packages.

| Directory under `BUILD` | Workload | Core / interconnect / L2 / DRAM clocks (MHz) |
| --- | --- | --- |
| `paper-e3` | Published E3 GEMM captures | 2580 / 2580 / 2580 / 14001 |
| `paper-e5` | Published FlashGPU-Sim E5 prefill and decode captures | 1800 / 1800 / 1800 / 14001 |
| `sparse-5090` | Andante sparse-attention profile | 2895 / 2895 / 2317 / 13801 |

The board entry applies the [functional series](release.series) and the [common timing series](timing.series) from [patches/](patches/), and activates the scalar shared-word service rule in all three clock profiles. Build the functional-only baseline with `bash tools/flashgpu-sim/build.sh release-forward "$BUILD"` in a fresh directory. It verifies the library through `runtime.sha256`. Keep the library and its native instruction schedule helper together. Run `sha256sum -c "$BUILD/runtime-tools.sha256"` from the simulator directory to verify the helper. All three profiles retain the release's 5,500-cycle launch latency. To stage another copy after the build, run `bash tools/flashgpu-sim/rtx5090/stage.sh paper-e3 NEW_DIRECTORY "$SIM"` with the desired profile. [Replay instructions and acceptance gates](../../../experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint/release-forward.md)

## Instruction and shared-memory timing

An SM120 conversion can read a half directly from a 32-bit register. The assembler folds a split followed by a conversion only when both temporary halves belong to a closed scope and the conversion is their sole consumer. Other uses keep their original instructions. For scalar shared-word loads, the assembler can reuse an earlier live address with the same register terms and encode a word-aligned displacement. It removes an address calculation only after checking its other uses. Two loaded or converted halfwords that feed a full-word store or tensor operand can use one packed register move when their extension and shift temporaries are private.

For a scalar 32-bit shared load, each bank serves one distinct word per cycle. The model returns 16 lane words per cycle, including a broadcast. Additional conflict waves increase dependency latency. The simulator accounts for bank conflicts separately from time spent on the data port. The profile activates this rule for a 32-lane warp and 32 shared-memory banks.

The supported block-scaled MXFP4 K64 instruction uses a result latency of 25 cycles and an initiation interval of 16 cycles. The loader recovers compiler issue constraints from the executable's native function when it can verify its PTX correspondence. For a cubin without line data, the installed helper attempts a source-annotated reassembly and requires identical function text. An unavailable map leaves native issue gaps unknown. The decoded instruction retains its calibrated service parameters. The same verifier maps the supported dense E4M3 K32 instruction. It preserves native instruction order within the register-only sequences that it can prove. A warp can have one mapped tensor request waiting for a physical grant. The tensor unit checks the compiler’s minimum predecessor gap on the successful grant and records it for that warp. A new CTA starts with fresh warp state.

Dense E4M3 K32 uses a 16-cycle shared dispatch interval and a 32-cycle recovery interval between K32 admissions on the same physical unit. This permits overlap with K64 from another warp. Dense BF16 K16 uses the ordinary tensor pipeline with a 32-cycle initiation interval. Both dense instructions use a 32-cycle result-latency assumption. Independent recovery, dependency and cross-warp tests exercise these model choices. [Timing probes](../../../experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint/timing/) · [Joint replay protocol](../../../experiments/level2-sm120/e04-validation/rtx5090/rtx5090-joint/release-forward.md)

## Integrated RTX 5090 preset

The checked-in preset reproduces the configuration used for the historical integrated simulator control. Its `nominal` and `matpool` profiles require the integrated runtime with Andante's SASS-guided scheduling and shared-memory options. Use the `paper-e3`, `paper-e5` and `sparse-5090` directories produced by the publication build for joint replay. [Integrated runtime source and build instructions][integrated] · [Upstream RTX 5090 preset][upstream]

### Device parameters

| Quantity | Hardware specification or operating condition | Simulator setting |
| --- | --- | --- |
| SMs and compute capability | 170 SMs, compute capability 12.0 | 170 one-SM simulator clusters. Each SM has four schedulers, four tensor units, 65,536 registers and room for 48 resident warps. |
| L2 | 96 MiB | 16 memory channels × 3 cache slices × 256 sets × 64 ways × 128 B = 100,663,296 B. The upstream preset uses a separate IPoly hash across 16 channels and a balanced three-slice mapping within a channel. Slice organization and hashing are model assumptions. |
| DRAM interface | 512 bits, 28 Gbit/s per pin, 1,792 GB/s peak | In simple DRAM mode each of 16 controllers can service one 32 B atom every four DRAM ticks. At 14,001 MHz the aggregate ceiling is 1,792.128 GB/s. The expected-bandwidth option records the nominal 1.792 TB/s target. |
| Clocks | Clock policy can vary between a locked reference run and an unlocked board. | The fixed upstream operating point is 2,580 MHz core and interconnect, 2,317 MHz L2 and 14,001 MHz DRAM. For timings at another operating point, record all four clock settings alongside the results. |
| Device memory | 32 GB GDDR7 on the board | The pinned CUDA runtime reports a constant 2 GiB in `cudaDeviceProp.totalGlobalMem`. Workloads that choose a code path from this property can diverge from hardware. |

Hardware capacities and peak rates come from NVIDIA's GB202 specifications. The upstream preset documents the cache and service assumptions. [NVIDIA RTX Blackwell architecture, Table 1][nvidia] · [Upstream model notes][upstream] · [CUDA runtime device properties][runtime]

### Timing scope

The integrated control uses zero-cycle kernel launch latency to model kernel execution. Comparisons that include host launch overhead need a separately measured launch interval.

The integrated preset uses seven timing assumptions for the RTX 5090. These set scalar and vector shared-load pipeline depths to 23 and 32 cycles, shared bandwidth limits to 63, 64 and 128 B/SM-cycle by access class, and MXFP4 K64 result latency and initiation interval to 25 and 17 cycles. [Integrated preset](gpgpusim.config)

### Staging an integrated run

Select the operating point that matches the hardware measurement. The `nominal` profile uses the upstream clock tuple. The `matpool` profile changes the four clock domains to 2,895/2,895/2,317/13,801 MHz. Both stage the checked-in opcode rules and interconnect companion. The active network uses the simulator's built-in crossbar. [Clock selection](../../../experiments/level2-sm120/e04-validation/rtx5090/rtx5090-clock/) · [Calibration protocol](../../../experiments/level2-sm120/e04-validation/rtx5090/rtx5090-calibration/)

From the repository root, stage either profile in a new directory.

```bash
bash tools/flashgpu-sim/rtx5090/stage.sh nominal "$BUILD/nominal"
bash tools/flashgpu-sim/rtx5090/stage.sh matpool "$BUILD/matpool"
```

[upstream]: https://github.com/FlashGPU-Sim/FlashGPU-Sim/tree/b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd/configs/SM120_RTX5090
[integrated]: https://github.com/yuhin777/Andante/blob/34be0b5854ea9bbf6e7a96da67d9b93f0d2f6ef3/model/README.md#build-and-replay
[nvidia]: https://images.nvidia.cn/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=14
[runtime]: https://github.com/FlashGPU-Sim/FlashGPU-Sim/blob/b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd/libcuda/cuda_runtime_api.cc#L224-L235

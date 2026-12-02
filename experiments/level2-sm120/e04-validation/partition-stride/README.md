# TMA GEMM row-stride control on the RTX 5080

The RTX 5080 took 2.0% fewer median SM cycles when the input leading dimension changed from 1,024 to 1,088 FP16 elements. Direct partition indexing predicted a 79.3% decrease. IPoly predicted a 1.9% decrease, while underpredicting absolute cycles by 28.7–29.5% across the three strides. This control distinguishes the two simulator settings for this access pattern. It leaves the physical GPU address function unresolved.

| Input row stride (FP16) | Native median SM cycles (min–max) | Direct cycles | IPoly cycles |
| ---: | ---: | ---: | ---: |
| 1,024 | 43,884 (43,485–44,213) | 145,449 | 31,244 |
| 1,056 | 43,242 (42,798–43,316) | 31,705 | 30,494 |
| 1,088 | 42,986 (42,774–44,416) | 30,136 | 30,650 |

Each launch computes the same archived 3,072 × 16 × 1,024 GEMM with 48 CTAs of 128 threads. A single rebuilt kernel takes the byte stride of both input matrices in a spare 64-bit argument. Their logical dimensions, TMA tile extents, reduction length, contents, scratch size and 49,152 output elements stay fixed. Each input uses the same allocation size and copy volume at every stride. The harness initializes the output buffer to all-one bits before each launch. The padded strides were selected before measuring their timing. [Harness and PTX changes](row-stride.patch)

Each native sample uses a fresh process under Nsight Compute 2026.2.1 with application replay, one profiled launch, and clock and cache control set to `none`. The three repeat orders were 1,024/1,056/1,088, 1,088/1,024/1,056 and 1,056/1,088/1,024. All nine hardware outputs matched the captured FP16 reference bit for bit. Every simulator run passed the archived per-element tolerance (relative error ≤0.001 or absolute error ≤0.01), with some bit differences from the reference. [Native samples](native.csv) · [Simulation counters](simulation.csv)

The six simulations each issued 396,480 L2 accesses and 200,708 DRAM reads. Direct mapping at stride 1,024 injected only 2.72 request packets per cycle. The two padded direct cases injected 12.50 and 13.15, and IPoly sustained 12.69–13.00 at all three strides. The direct-mapped request network accumulated 6.10 million input downstream-full ticks at stride 1,024, compared with 0.49 million at 1,056 and 0.09 million at 1,088. These counters locate the modeled slowdown in request delivery. They count stalls accumulated across inputs.

## Reproduction

Start with a working copy of the archived FlashGPU `m3072_n16_k1024` capture containing `launchers/` and `data/`. Its original kernel PTX SHA-256 is `38576b8e207a2020db0f555b7266b361b5a837731fe3f9a707d9282c17688094`. Apply the patch in the capture root and use CUDA 13.2 to assemble both images for the same kernel.

```bash
patch -p1 < "$evidence/row-stride.patch"
cd launchers
base=kernel_tma_gemm_launch1_kernel
ptxas -arch=sm_120a -lineinfo "$base.ptx" -o "$base.cubin"
fatbinary --create="$base.fatbin" --image3=kind=elf,sm=120a,file="$base.cubin" --image3=kind=ptx,sm=120a,file="$base.ptx"
nvcc -arch=sm_120a -cudart shared kernel_tma_gemm_launch1_harness.cu -lcuda -o harness
```

Launch `harness 1024`, `harness 1056` and `harness 1088` against the native CUDA driver. For profiling, the run requested `sm__cycles_elapsed.avg,sm__cycles_elapsed.avg.per_second,gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum` with `--replay-mode application --clock-control none --cache-control none --launch-count 1 --page raw --csv --print-units base`. The exported native evidence uses the elapsed-cycle, frequency and duration fields.

Repeat the launches with the archived 5080 simulator driver and one fresh simulator directory per setting. Change only `-gpgpu_memory_partition_indexing` between `0` (direct) and `2` (IPoly). The measured direct configuration SHA-256 was `21668f3133575dcd6c7720ab26086dcf580708c75804f95e95bf206767fcc86c`. The simulator driver SHA-256 was `b241f9577497aeab2ac584ccbc683aa17b86db4354c467a0bdd292c5892d1cc5`. The native and simulator runs loaded the same rebuilt fatbin with SHA-256 `af31699fc5532a8749032541551b42e3d6fd2c1e9807d0de959a6c0951567fd7`. The raw logs and exact invocations are on ProArt in `~/work/e3-padded-stride-fJpZfUyn`. [Model build](../../../../model/README.md)

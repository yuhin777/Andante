# MatPool RTX 5090 E4 measurement kit

Upload `matpool-e4-5090.tar.gz` to the instance or its mounted storage. In the directory containing the archive, run:

```bash
tar -xzf matpool-e4-5090.tar.gz
bash matpool-e4-5090/run.sh
```

The runner uses one desktop NVIDIA GeForce RTX 5090 (170 SMs, compute capability 12.0). It verifies the packaged files and records the GPU UUID, driver, clocks, profiler versions, raw measurements and validation results. Run on an otherwise idle, dedicated GPU. If multiple GPUs are visible, set `CUDA_VISIBLE_DEVICES` before starting to select one. The runner resolves CUDA's logical device zero to its UUID.

## Instance environment

Use an x86-64 Linux image with glibc 2.34 or newer (Ubuntu 22.04 or 24.04), Python 3, Bash, a compatible NVIDIA driver, CUDA 13 shared runtime, NVIDIA Nsight Systems (`nsys`) and NVIDIA Nsight Compute (`ncu`). CUDA 13.2 is the build environment. The kit includes the compiled kernels, inputs and expected outputs. The measurement needs no compiler, PyTorch, FlashInfer installation, simulator, or internet downloads.

If the profilers are installed outside the standard directories, pass their executable paths as `NSYS` and `NCU`. If the image uses NVIDIA's Ubuntu apt repository, its CUDA 13.2 packages for the runtime and profilers are `cuda-cudart-13-2`, `cuda-nsight-systems-13-2` and `cuda-nsight-compute-13-2`. The host administrator controls access to GPU performance counters. To verify the device and run a single NCU counter probe first, run `bash matpool-e4-5090/run.sh --check`. [NVIDIA counter permissions](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-nsightcompute)

## What runs

- Two paper GEMM controls replay the original FP16 inputs and kernel images for 1760 × 16 × 1760 and 3072 × 16 × 1024. The runner validates the full outputs and collects one full NCU profile and three selected-metric repeats per shape. The full profile is used for comparison to the published RTX 5090 cycle counts. [Paper artifact](https://zenodo.org/records/21537301)
- Two FlashInfer sparse attention cases use seeds 713 and 714. Each replays query zero with the two original 384-thread CTAs, original kernel arguments and complete KV pools. Each run checks all 32,768 BF16 outputs for finite values and tolerance and reports bitwise differences. The reference wall time is the median of 21 Nsight Systems kernel-node activities. A checked 192 MiB L2 sweep precedes each attention launch. A separate NCU pass collects elapsed SM cycles. The GPU runs only these small cases.
- Integrated-model predictions for the 5090 are fixed in `baselines.json`. E4 uses kernel cycles and a 2,580 MHz model clock. GEMM uses whole-simulator cycles to match the paper protocol. Relative error retains its sign. Measurements made on the rental at other clocks can have different time and cycle errors. The integrated binary and unmodified paper binary have separate GEMM baselines.

## Results

Each run creates its own directory inside `matpool-e4-5090/results/`. The final console line identifies the downloadable archive in that directory. Retrieve the `.tar.gz` before releasing the instance, especially when working on its temporary disk.

A completed measurement contains `STATUS` with `PASS`, `summary.md`, `e4/summary.csv`, `gemm/summary.csv`, profiler reports, capture validation logs and clock samples. PASS indicates that collection and output validation succeeded. The two signed E4 timing errors in the summary quantify model accuracy. A measurement-stage failure records `PARTIAL`; inspect `gemm.log` and `e4.log` and the corresponding seed or shape directories. A rerun writes to a new directory.

The separate `--smoke-5080` mode requires an RTX 5080 and labels the report as a rehearsal. Use the default command above on the rented RTX 5090.

# GEMM benchmark

Times dense GEMM through cuBLAS on one GPU, and a sustained device-to-device
copy. This is the source for the measurements the GEMM validation compares
against. It records no result of its own; measured numbers stay out of the
repository.

## What it builds

`make` compiles both programs with `-gencode arch=compute_120,code=sm_120`.
Each source contains an empty `arch_marker` kernel that is never launched, so
`cuobjdump --list-elf` on the binary shows an `sm_120` cubin. Without it the
binary would contain only cuBLAS calls and no code this build produced, and
the target architecture could not be checked.

## What it times

`bench_gemm` runs the problem list from the frozen validation protocol: TF32
through `cublasSgemm` with `CUBLAS_TF32_TENSOR_OP_MATH`, and FP16 through
`cublasGemmEx` with `CUDA_R_16F` inputs and `CUBLAS_COMPUTE_32F`. Each point
is 5 warmup runs and the median of 20, timed with CUDA events.

`bench_copy` copies 1 GiB device to device and reports the median of 10.

## Clock

`cudaDeviceProp.clockRate` is the static clock and is not the clock the
kernels run at. `run_bench.sh` samples `nvidia-smi --query-gpu=clocks.sm`
every 200 ms for the whole timing window and prints the minimum, median and
maximum of those samples. Report that median, not `clockRate`.

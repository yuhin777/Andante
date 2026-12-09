# Build the GEMM and copy benchmarks for sm_120 explicitly. The default nvcc
# target list does not include sm_120, and a binary built without it cannot be
# trusted to run the architecture under test.
NVCC ?= nvcc
ARCH ?= -gencode arch=compute_120,code=sm_120

.PHONY: all clean
all: bench_gemm bench_copy

bench_gemm: bench_gemm.cu
	$(NVCC) -O3 $(ARCH) bench_gemm.cu -lcublas -o bench_gemm

bench_copy: bench_copy.cu
	$(NVCC) -O3 $(ARCH) bench_copy.cu -o bench_copy

clean:
	rm -f bench_gemm bench_copy

// Query the CUDA driver's residency limit for the cubin measured by the benchmark.
#include <cuda.h>
#include <cstdio>
#include <cstdlib>

void check(CUresult result) {
    if (result != CUDA_SUCCESS) {
        const char *message = nullptr;
        cuGetErrorString(result, &message);
        std::fprintf(stderr, "CUDA driver error: %s\n", message ? message : "unknown");
        std::exit(1);
    }
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    CUdevice device;
    CUcontext context;
    CUmodule module;
    CUfunction kernel;
    check(cuInit(0));
    check(cuDeviceGet(&device, 0));
    check(cuDevicePrimaryCtxRetain(&context, device));
    check(cuCtxSetCurrent(context));
    check(cuModuleLoad(&module, argv[1]));
    check(cuModuleGetFunction(&kernel, module, "_Z9bandwidthPjj"));

    int registers, smem, blocks;
    check(cuFuncGetAttribute(&registers, CU_FUNC_ATTRIBUTE_NUM_REGS, kernel));
    check(cuFuncGetAttribute(&smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernel));
    check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 256, 0));
    std::printf("threads_per_cta=256 dynamic_smem_bytes=0 registers_per_thread=%d "
                "static_smem_bytes=%d max_resident_ctas_per_sm=%d\n", registers, smem, blocks);
    check(cuModuleUnload(module));
    check(cuDevicePrimaryCtxRelease(device));
}

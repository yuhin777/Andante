// Build with -DACCESS=0/1/2 for scalar, vector, and matrix shared loads.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifndef ACCESS
#error Select ACCESS 0, 1, or 2
#endif
constexpr unsigned group = 8, components = ACCESS == 0 ? 1 : 4;
constexpr unsigned threads = 256, ctas_per_sm = 12;
constexpr unsigned words = group * 32 * 4;

__global__ void bandwidth(uint32_t *out, unsigned loops) {
    __shared__ __align__(128) uint32_t tile[words];
    unsigned lane = threadIdx.x & 31;
#pragma unroll
    for (unsigned i = 0; i < words / threads; ++i) {
        unsigned index = i*threads+threadIdx.x;
        tile[index] = index + 1;
    }
    __syncthreads();
    const unsigned base = __cvta_generic_to_shared(tile);
    uint32_t accum[group][components] = {};
#pragma unroll 1
    for(unsigned i=0;i<loops;++i) {
#pragma unroll
        for (unsigned k=0;k<group;++k) {
            // Non-overlapping tiles. Each scalar, vector or 8x8 matrix row
            // group covers its naturally aligned contiguous bank words.
            unsigned addr = base + 4 * (128*k + components*lane);
            uint32_t v[components];
#if ACCESS == 0
            asm volatile("ld.volatile.shared.b32 %0,[%1];":"=r"(v[0]):"r"(addr):"memory");
#elif ACCESS == 1
            asm volatile("ld.volatile.shared.v4.b32 {%0,%1,%2,%3},[%4];"
                :"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(addr):"memory");
#elif ACCESS == 2
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                :"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(addr):"memory");
#endif
#pragma unroll
            for (unsigned c=0;c<components;++c) accum[k][c] += v[c];
        }
    }
    uint32_t checksum = 0;
#pragma unroll
    for (unsigned k=0;k<group;++k)
#pragma unroll
        for (unsigned c=0;c<components;++c) checksum += accum[k][c];
    out[blockIdx.x*blockDim.x + threadIdx.x] = checksum;
}
void ok(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error)); std::exit(2);
    }
}
int main(int argc, char **argv) {
    if(argc != 3) return 2;
    bool native = std::atoi(argv[1]) != 0;
    unsigned loops = std::strtoul(argv[2],nullptr,10);
    int sms=1;
    if(native) ok(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
    unsigned blocks=sms*ctas_per_sm;
    size_t n=size_t(blocks)*threads;
    uint32_t *result;
    ok(cudaMalloc(&result,n*sizeof(uint32_t)));
    std::printf("access=%d sms=%d blocks=%u threads=%u loops=%u payload_bytes=%llu\n",
        ACCESS,sms,blocks,threads,loops,(unsigned long long)n*loops*group*components*4);
    auto launch = [&] { bandwidth<<<blocks,threads>>>(result,loops); ok(cudaGetLastError()); };
    if(native) {
        cudaEvent_t start, stop; ok(cudaEventCreate(&start)); ok(cudaEventCreate(&stop));
        auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(2500);
        do {launch();ok(cudaDeviceSynchronize());} while(std::chrono::steady_clock::now()<until);
        std::vector<float> durations;
        for (unsigned i=0;i<13;++i) {
            ok(cudaEventRecord(start)); launch(); ok(cudaEventRecord(stop)); ok(cudaEventSynchronize(stop));
            float ms; ok(cudaEventElapsedTime(&ms,start,stop));
            if(i>=3) durations.push_back(ms);
        }
        std::sort(durations.begin(),durations.end());
        std::printf("event_ms"); for (float ms:durations) std::printf(" %.8f",ms);
        std::printf("\nmedian_ms %.8f\n",(durations[4]+durations[5])*.5f);
        ok(cudaEventDestroy(start)); ok(cudaEventDestroy(stop));
    } else { launch(); ok(cudaDeviceSynchronize()); }
    std::vector<uint32_t> output(n);
    ok(cudaMemcpy(output.data(),result,n*sizeof(uint32_t),cudaMemcpyDeviceToHost));
    for(size_t i=0;i<n;++i) {
        unsigned expected=0, lane=i%32;
        for(unsigned k=0;k<group;++k) for(unsigned c=0;c<components;++c) {
            unsigned offset = ACCESS == 2 ? 32*c+lane : components*lane+c;
            expected += (1 + 128*k + offset)*loops;
        }
        if(expected!=output[i]) {
            std::fprintf(stderr,"element %zu got %u expected %u\n",i,output[i],expected);return 1;
        }
    }
    std::printf("PASS %zu output lanes and all %u packed components\n",n,components);
    ok(cudaFree(result));
}

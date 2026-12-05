// A single PTX conversion rounds two f32 numbers into a saturated packed E4M3 pair.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
float value(unsigned magnitude) {
    if (magnitude < 8) return std::ldexp(float(magnitude), -9);
    return std::ldexp(float(8 + magnitude % 8), int(magnitude / 8) - 10);
}

unsigned expected(float input) {
    if (std::isnan(input)) return 0x7f;
    unsigned sign = std::signbit(input) ? 0x80 : 0;
    double magnitude = std::fabs(double(input));
    if (magnitude >= value(126)) return sign | 126;
    unsigned best = 0;
    for (unsigned code = 1; code <= 126; ++code) {
        double previous = std::fabs(magnitude - value(best));
        double next = std::fabs(magnitude - value(code));
        if (next < previous || (next == previous && code % 2 == 0)) best = code;
    }
    return sign | best;
}

__global__ void pack(const float2* pairs, uint16_t* result, unsigned count) {
    unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= count) return;
    float2 pair = pairs[i];
    uint16_t word;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
                 : "=h"(word) : "f"(pair.x), "f"(pair.y));
    result[i] = word;
}

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(2);
    }
}
}  // namespace

int main() {
    std::vector<float> values;
    for (int sign : {1, -1}) {
        for (unsigned i = 0; i < 126; ++i) {
            float lo = value(i), hi = value(i + 1);
            float mid = (lo + hi) / 2;
            for (float v : {lo, std::nextafter(mid, lo), mid, std::nextafter(mid, hi)})
                values.push_back(std::copysign(v, float(sign)));
        }
        for (float v : {value(126), std::nextafter(value(126), 1000.0f), 1.0e30f,
                        std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
            values.push_back(std::copysign(v, float(sign)));
    }
    std::vector<float2> pairs;
    for (unsigned i = 0; i < values.size(); ++i)
        pairs.push_back(make_float2(values[i], values[values.size() - 1 - i]));
    std::vector<uint16_t> output(pairs.size());
    float2* device_in;
    uint16_t* device_out;
    size_t input_bytes = pairs.size() * sizeof(float2), output_bytes = output.size() * sizeof(uint16_t);
    check(cudaMalloc(&device_in, input_bytes), "allocate inputs");
    check(cudaMalloc(&device_out, output_bytes), "allocate outputs");
    check(cudaMemcpy(device_in, pairs.data(), input_bytes, cudaMemcpyHostToDevice), "upload");
    check(cudaMemset(device_out, 0x55, output_bytes), "initialize outputs");
    pack<<<(pairs.size() + 127) / 128, 128>>>(device_in, device_out, pairs.size());
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "execute");
    check(cudaMemcpy(output.data(), device_out, output_bytes, cudaMemcpyDeviceToHost), "read");
    unsigned mismatches = 0;
    std::puts("first,second,expected,received");
    for (unsigned i = 0; i < pairs.size(); ++i) {
        uint16_t wanted = (expected(pairs[i].x) << 8) | expected(pairs[i].y);
        std::printf("%a,%a,%04x,%04x\n", pairs[i].x, pairs[i].y, unsigned(wanted), unsigned(output[i]));
        mismatches += output[i] != wanted;
    }
    check(cudaFree(device_in), "free inputs");
    check(cudaFree(device_out), "free outputs");
    std::printf("pairs=%zu mismatches=%u\n", pairs.size(), mismatches);
    return mismatches != 0;
}

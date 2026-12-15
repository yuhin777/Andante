// One warp per RTL input pair. Replicate position 0 across rows 0..7,
// position 1 across rows 8..15 and the common B vector across all columns.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
void check(bool ok, const char* message) {
    if (ok) return;
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}
#include "../../../experiments/level3-rtl/e12-kernel-performance/v2/k32_ref.h"

constexpr unsigned lanes = 32, registers = 4;
constexpr unsigned public_pairs = 36945, csa_pairs = 8*8*10*7*4*2;
struct Input {
    uint32_t a[16], b[8], c[2];
};
struct Expected {
    uint32_t d[2];
};
struct Result {
    uint32_t d[lanes][registers];
};

__global__ void native_k32(const Input* input, Result* output) {
    const Input& v = input[blockIdx.x];
    const unsigned lane = threadIdx.x;
    const unsigned j = lane % 4;
    // A registers alternate row halves before moving to k+16. Each
    // register packs k=4*j..4*j+3 low byte first. B only advances in K.
    const float c0 = __uint_as_float(v.c[0]);
    const float c1 = __uint_as_float(v.c[1]);
    float d[registers];
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%11,%11};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(v.a[j]), "r"(v.a[j+8]), "r"(v.a[j+4]), "r"(v.a[j+12]),
                   "r"(v.b[j]), "r"(v.b[j+4]), "f"(c0), "f"(c1));
    for (unsigned r = 0; r < registers; ++r)
        output[blockIdx.x].d[lane][r] = __float_as_uint(d[r]);
}

// Each %h field of tb_k32 is printed most significant nibble first.
// Decode its rightmost word into register 0 without floating conversion.
template <size_t N>
bool words(std::istringstream& line, uint32_t (&out)[N]) {
    std::string field;
    if (!(line >> field) || field.size() != 8*N) return false;
    for (size_t w = 0; w < N; ++w) {
        uint32_t value = 0;
        for (size_t i = 0; i < 8; ++i) {
            const char c = field[8*(N-1-w)+i];
            if ('0' <= c && c <= '9') value = value*16 + c-'0';
            else if ('a' <= c && c <= 'f') value = value*16 + c-'a'+10;
            else if ('A' <= c && c <= 'F') value = value*16 + c-'A'+10;
            else return false;
        }
        out[w] = value;
    }
    return true;
}

bool read_inputs(const char* file, std::vector<Input>& inputs, std::vector<Expected>& expected) {
    const unsigned pairs = unsigned(inputs.size());
    std::ifstream in(file);
    if (!in) {
        std::fprintf(stderr, "Cannot open %s\n", file);
        return false;
    }
    std::string line, extra;
    for (unsigned i = 0; i < pairs; ++i) {
        if (!std::getline(in, line)) {
            std::fprintf(stderr, "Expected %u pairs in %s, got %u\n", pairs, file, i);
            return false;
        }
        std::istringstream fields(line);
        auto& v = inputs[i];
        if (!words(fields, v.a) || !words(fields, v.b) || !words(fields, v.c) ||
            !words(fields, expected[i].d) || (fields >> extra)) {
            std::fprintf(stderr, "Malformed K32 transaction at %s line %u\n", file, i+1);
            return false;
        }
        for (unsigned p = 0; p < 2; ++p) {
            const auto a = reinterpret_cast<const uint8_t*>(v.a+8*p);
            const auto b = reinterpret_cast<const uint8_t*>(v.b);
            if (k32_bits(a,b,v.c[p]) != expected[i].d[p]) {
                std::fprintf(stderr, "Host oracle mismatch at pair %u lane %u\n", i,p);
                return false;
            }
        }
    }
    if ((in >> extra) || !in.eof()) {
        std::fprintf(stderr, "Extra or unreadable data after %u pairs in %s\n", pairs, file);
        return false;
    }
    return true;
}

int compare(const std::vector<Expected>& expected, const std::vector<Result>& results) {
    const unsigned pairs = unsigned(expected.size());
    unsigned pair_errors = 0, position_errors = 0, errors = 0, nan_positions = 0;
    for (unsigned i = 0; i < pairs; ++i) {
        bool bad[2]{};
        for (unsigned p = 0; p < 2; ++p)
            nan_positions += (expected[i].d[p] & 0x7fffffffu) > 0x7f800000u;
        for (unsigned lane = 0; lane < lanes; ++lane) {
            for (unsigned r = 0; r < registers; ++r) {
                const unsigned p = r/2;
                const uint32_t got = results[i].d[lane][r];
                const uint32_t want = expected[i].d[p];
                if (got == want) continue;
                if (!bad[p] && pair_errors < 10)
                    std::fprintf(stderr, "pair=%u position=%u lane=%u reg=%u got=%08x expected=%08x\n",
                                 i, p, lane, r, got, want);
                bad[p] = true;
                ++errors;
            }
        }
        pair_errors += bad[0] || bad[1];
        position_errors += bad[0] + bad[1];
    }
    std::printf("K32 SM120 %s pairs=%u positions=%u nan_positions=%u fragment_words=%u "
                "pair_errors=%u position_errors=%u errors=%u\n",
                errors ? "FAIL" : "PASS", pairs, 2*pairs, nan_positions,
                pairs*lanes*registers, pair_errors, position_errors, errors);
    return errors != 0;
}
}  // namespace

#define CUDA_CHECK(call) do { \
    const cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::fprintf(stderr, "%s failed with %s\n", #call, cudaGetErrorString(status)); \
        return 2; \
    } \
} while (false)

int main(int argc, char** argv) {
    const bool csa = argc == 3 && std::string(argv[2]) == "--csa88";
    if (argc != 2 && !csa) {
        std::fprintf(stderr, "Usage: native_k32 K32_VECTORS.txt [--csa88]\n");
        return 2;
    }
    check_k32();
    const unsigned pairs = csa ? csa_pairs : public_pairs;
    std::vector<Input> inputs(pairs);
    std::vector<Expected> expected(pairs);
    if (!read_inputs(argv[1], inputs, expected)) return 2;

    std::printf("C++ oracle verified %u positions\n", 2*pairs);
    int device;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("GPU=%s compute_capability=%d.%d input=%s\n", prop.name, prop.major, prop.minor, argv[1]);
    if (prop.major != 12 || prop.minor != 0 || prop.warpSize != lanes) {
        std::fprintf(stderr, "Expected an SM120 device with 32-thread warps\n");
        return 2;
    }
    Input* in;
    Result* out;
    std::vector<Result> results(pairs);
    CUDA_CHECK(cudaMalloc(&in, sizeof(Input)*pairs));
    CUDA_CHECK(cudaMalloc(&out, sizeof(Result)*pairs));
    CUDA_CHECK(cudaMemcpy(in, inputs.data(), sizeof(Input)*pairs, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(out, 0xff, sizeof(Result)*pairs));
    native_k32<<<pairs, lanes>>>(in, out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(results.data(), out, sizeof(Result)*pairs, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(in));
    return compare(expected, results);
}

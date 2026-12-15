// Host-only negative tests for the passive Native SMEM score observer.
#define HISTORY 24576
#define HEAD_BATCHES 2
#include "../../../experiments/level3-rtl/e12-kernel-performance/v2/layout.h"
#include "../../../experiments/level3-rtl/e12-kernel-performance/v2/local_scores.h"
#include <cassert>
#include <iostream>

namespace {
constexpr unsigned first = LOCAL_SCORE_OFFSET/128;
constexpr unsigned lines = INDEX_KEYS(HISTORY)/32;
struct Window {
    std::array<uint32_t, 9> addr;
    std::array<uint32_t, 32> data;
    std::array<uint32_t, 4> mask;
    const uint32_t* words(const std::string& name, unsigned width) const {
        if (width == 288 && name.find("write_addr") != std::string::npos) return addr.data();
        if (width == 1024 && name.find("write_data") != std::string::npos) return data.data();
        if (width == 128 && name.find("write_byte_mask") != std::string::npos) return mask.data();
        throw std::runtime_error("wrong probe binding");
    }
    void drive(unsigned row, unsigned value) {
        addr.fill(0);
        mask.fill(~0u);
        for (unsigned b = 0; b < 32; ++b) {
            for (unsigned j = 0; j < 9; ++j)
                if ((row >> j) & 1) addr[(9*b+j)/32] |= 1u << ((9*b+j)%32);
            data[b] = value+b;
        }
    }
};
template<class Test> void reject(Test test) {
    try { test(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("accepted invalid score stream");
}
}

int main() {
    Window bus;
    LocalScores capture;
    capture.bind(bus, 1);
    reject([&]{ capture.publish(); });
    reject([&]{ capture.result(); });
    for (unsigned row = 0; row < 4; ++row) {
        capture.begin();
        reject([&]{ capture.begin(); });
        bus.drive(first-1, 0);
        capture.observe(~0u);
        bus.drive(first+lines, 0);
        capture.observe(~0u);
        bus.drive(first, 0);
        bus.mask.back() >>= 1;
        reject([&]{ capture.observe(1u << 31); });
        for (unsigned n = lines; n-- > 0;) {
            bus.drive(first+n, (lines*row+n)*32);
            capture.observe(0x55555555);
            if (n == 0) reject([&]{ capture.publish(); });
            capture.observe(0xaaaaaaaa);
            reject([&]{ capture.observe(1); });
        }
        capture.publish();
        capture.observe(~0u); // In-place rank conversion is outside this window.
        if (row < 3) reject([&]{ capture.result(); });
    }
    auto& values = capture.result();
    assert(values.size() == 4*lines*32);
    for (unsigned i = 0; i < values.size(); ++i) assert(values[i] == i);
    std::cout << "PASS Native local observer packing, extent, order and invalid streams\n";
}

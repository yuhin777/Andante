#pragma once
#ifdef LOCAL_SCORE_OFFSET
#include <array>
#include <bitset>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

// Observe the existing pre-edge fabric probes. Each helper writes disjoint
// whole words, possibly out of order. No simulator internals or extra cycles.
class LocalScores {
    static constexpr unsigned words = INDEX_KEYS(HISTORY);
    static_assert(LOCAL_SCORE_OFFSET % 128 == 0 && LOCAL_SCORE_OFFSET >= 0x3200);
    static_assert(LOCAL_SCORE_OFFSET + words*4 <= 0xc000);
    static constexpr unsigned first = LOCAL_SCORE_OFFSET/4;
    const uint32_t *addr, *data, *mask;
    bool active = false;
    std::bitset<words> seen;
    std::vector<uint32_t> values;
public:
    template<class Window>
    void bind(const Window& window, unsigned c) {
        const auto prefix = "dut.kernel.cluster.gen_core[" + std::to_string(c) +
                            "].core.u_async_subsystem_top.u_smem_fabric.write_";
        addr = window.words(prefix+"addr", 288);
        data = window.words(prefix+"data", 1024);
        mask = window.words(prefix+"byte_mask", 128);
    }
    void begin() {
        if (active) throw std::runtime_error("Unpublished Native scores");
        active = true;
        seen.reset();
        values.resize(values.size()+words);
    }
    void observe(uint32_t enabled) {
        if (!active) return;
        for (; enabled; enabled &= enabled-1) {
            const unsigned b = __builtin_ctz(enabled), offset = (9*b)%32;
            const auto* p = addr+(9*b)/32;
            uint32_t row = p[0] >> offset;
            if (offset > 23) row |= p[1] << (32-offset);
            const unsigned i = (row & 511)*32 + b - first;
            if (i >= words) continue;
            if (((mask[b/8] >> (4*(b%8))) & 15) != 15 || seen[i])
                throw std::runtime_error("Partial or repeated Native score write");
            seen.set(i);
            values[values.size()-words+i] = data[b];
        }
    }
    void publish() {
        if (!active || !seen.all()) throw std::runtime_error("Incomplete Native scores");
        active = false;
    }
    const std::vector<uint32_t>& result() const {
        if (active || values.size() != REQUEST_COUNT*(SUFFIX_ROWS/2)*words)
            throw std::runtime_error("Wrong number of Native rows");
        return values;
    }
};
#endif

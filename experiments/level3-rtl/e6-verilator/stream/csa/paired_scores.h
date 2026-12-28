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
    static constexpr unsigned stride=0x6000/4, keys=INDEX_KEYS(HISTORY), words=2*keys;
    static_assert(HISTORY==24576 || HISTORY==18432);
    const uint32_t *addr, *data, *mask;
    bool active = false;
    std::array<unsigned,256> deposits{};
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
        deposits.fill(0);
        seen.reset();
        values.resize(values.size()+words);
    }
    void observe(uint32_t enabled) {
        if (!active) return;
        // TMA owns a whole 128 B line, fsw never writes more than 8 words.
        const bool dma = enabled == 0xffffffffu;
        for (; enabled; enabled &= enabled-1) {
            const unsigned b = __builtin_ctz(enabled), offset = (9*b)%32;
            const auto* p = addr+(9*b)/32;
            uint32_t row = p[0] >> offset;
            if (offset > 23) row |= p[1] << (32-offset);
            const unsigned physical = (row & 511)*32 + b;
            if (physical >= stride+keys) continue;
            if (physical >= keys && physical < stride)
                throw std::runtime_error("Unexpected write between score planes");
            const unsigned i = physical < stride ? physical : physical-stride+keys;
            if (((mask[b/8] >> (4*(b%8))) & 15) != 15 || seen[i])
                throw std::runtime_error("Partial or repeated Native score write");
            if (dma) {
                if (physical < 0xbc00/4 || ++deposits[physical-0xbc00/4] > 47)
                    throw std::runtime_error("Unexpected DMA into score space");
                continue;
            }
            if (physical>=0xbc00/4 && deposits[physical-0xbc00/4]!=47)
                throw std::runtime_error("Early overlap");
            seen.set(i);
            values[values.size()-words+i] = data[b];
        }
    }
    void publish() {
        if (!active || !seen.all()) throw std::runtime_error("Incomplete Native scores");
        active = false;
    }
    const std::vector<uint32_t>& result() const {
        if (active || values.size() != REQUEST_COUNT*words)
            throw std::runtime_error("Wrong number of Native rows");
        return values;
    }
};
#endif

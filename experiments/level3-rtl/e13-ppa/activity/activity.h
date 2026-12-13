// Sample settled RTL state before successive active clock edges. Count
// transitions inside each window only. Pairs never span a skipped cycle.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

class Activity {
    struct Bus {
        std::string name;
        const uint8_t *base;
        unsigned width;
        unsigned bytes;
        unsigned count;
        size_t index;
    };
    std::vector<Bus> nets;
    std::vector<uint64_t> previous, changes, highs;
    uint64_t pairs = 0, windows = 0, start = 0, bits = 0;
    uint32_t seed = 0xcc53624b;
    void add(const char *name, const void *data, unsigned width, unsigned bytes, unsigned count) {
        if (!width || !count || bytes * 8 < width) throw std::logic_error("RTL bus size");
        nets.push_back({name, static_cast<const uint8_t*>(data), width, bytes, count, bits});
        bits += uint64_t(width) * count;
    }
    void next(uint64_t base) {
        seed = seed * 1664525u + 1013904223u;
        start = base + ((seed >> 8) % (4096 - 8));
    }
public:
    explicit Activity(const Vtb_folded& d);
    void sample(uint64_t tick) {
        if (tick < start) return;
        bool first = tick == start;
        if (first) ++windows;
        else ++pairs;
        size_t p = 0;
        for (const auto& bus : nets) {
            const auto* a = bus.base;
            size_t i = bus.index;
            for (unsigned item = 0; item < bus.count; ++item, a += bus.bytes, i += bus.width) {
                for (unsigned off = 0; off < bus.width; off += 64, ++p) {
                    uint64_t word = 0;
                    auto size = std::min(8u, bus.bytes - off/8);
                    std::memcpy(&word, a + off/8, size);
                    if (bus.width-off < 64) word &= (UINT64_C(1) << (bus.width-off))-1;
                    if (!first) {
                        for (auto diff = previous[p] ^ word; diff; diff &= diff-1)
                            ++changes[i + off + __builtin_ctzll(diff)];
                        for (auto value = word; value; value &= value-1)
                            ++highs[i + off + __builtin_ctzll(value)];
                    }
                    previous[p] = word;
                }
            }
        }
        if (tick == start + 8) next((tick / 4096 + 1) * 4096);
    }
    void finish(const std::string& path, uint64_t ticks) const {
        if (!pairs || !bits) throw std::logic_error("empty sample");
        std::ofstream out(path);
        out << ticks << ' ' << windows << ' ' << pairs << ' ' << bits << '\n';
        for (const auto& bus : nets) {
            for (unsigned item = 0; item < bus.count; ++item) {
                out << bus.name;
                if (bus.count > 1) out << '[' << item << ']';
                out << ' ' << bus.width;
                for (unsigned off = 0; off < bus.width; ++off) {
                    size_t i = bus.index + item * bus.width + off;
                    out << ' ' << changes[i] << ' ' << highs[i];
                }
                out << '\n';
            }
        }
        out.close();
        if (!out) throw std::runtime_error("writing activity");
    }
};

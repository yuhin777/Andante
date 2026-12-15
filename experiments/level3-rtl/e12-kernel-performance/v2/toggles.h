#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// Count synchronous bit transitions and dwell times without writing a
// waveform. Include invalid bus data, held responses and disabled cycles.
class ToggleWindow {
    struct Bit {
        uint64_t transitions = 0, ones = 0, last = 0;
    };
    struct Bus {
        const char* path;
        unsigned width;
        const uint32_t* words;
        std::vector<uint32_t> prev;
        std::vector<Bit> bits;
    };
    std::vector<Bus> buses;
    uint64_t samples = 0;
    void add(const char* name, unsigned width, const uint32_t* words) {
        buses.push_back({name, width, words, std::vector<uint32_t>((width+31)/32),
                         std::vector<Bit>(width)});
    }
public:
    void bind(Vtb_v2& d) {
#include "tap_bind.inc"
    }
    const uint32_t* words(const std::string& name, unsigned width) const {
        for (const auto& bus : buses)
            if (bus.path == name && bus.width == width) return bus.words;
        throw std::runtime_error("Missing activity probe " + name);
    }
    void sample(uint64_t tick) {
        if (tick != samples++) throw std::runtime_error("Activity sample gap");
        for (auto& bus : buses) {
            for (unsigned i = 0; i < bus.prev.size(); ++i) {
                uint32_t now = bus.words[i];
                if (32*(i+1) > bus.width) now &= (1u << (bus.width%32))-1;
                const uint32_t old = bus.prev[i];
                if (now == old) continue;
                bus.prev[i] = now;
                if (!tick) continue;
                for (auto diff = old^now; diff; diff &= diff-1) {
                    const unsigned b = __builtin_ctz(diff);
                    auto& bit = bus.bits[32*i+b];
                    ++bit.transitions;
                    if ((old >> b) & 1) bit.ones += tick-bit.last;
                    bit.last = tick;
                }
            }
        }
    }
    void finish(const std::filesystem::path& file, uint64_t end) const {
        if (samples != end || !end) throw std::runtime_error("Incomplete activity interval");
        std::ofstream out(file);
        out << "path\tpacked_bit\tsamples\tones\ttransitions\tfirst\tlast\n";
        for (const auto& bus : buses) {
            for (unsigned i = 0; i < bus.width; ++i) {
                const auto& bit = bus.bits[i];
                unsigned last = (bus.prev[i/32] >> (i%32)) & 1;
                uint64_t ones = bit.ones + (last ? samples-bit.last : 0);
                if (ones > samples || bit.transitions >= samples)
                    throw std::runtime_error("Bad dwell count");
                out << bus.path << '\t' << i << '\t' << samples << '\t' << ones << '\t'
                    << bit.transitions << '\t' << (last ^ (bit.transitions & 1)) << '\t' << last << '\n';
            }
        }
        out.close();
        if (!out) throw std::runtime_error("Activity write failure");
    }
};

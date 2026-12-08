#pragma once
// Trace-level model for Andante sparse-5090. Times at the API are core cycles.
// Each request covers one complete aligned 32-byte sector. A Forward is a
// first-touch sector miss, including lazy store allocation. Count actual DRAM
// sectors with dram_reads() and dram_writes(). No final dirty flush is implied.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace sim {
enum class Outcome { Hit, Merge, Forward, Retry };
struct Answer { uint64_t ready; Outcome outcome; };

class Cache {
    using U = uint64_t;
    static constexpr unsigned parts = 128, sets = 256, ways = 24, entries = 192;
    static constexpr unsigned core = 2895, l2 = 2317, dram = 13801;
    static constexpr U unit = 65536; // fractional core cycles for the channel service clock
    static constexpr U ceildiv(U x, U d) { return (x + d - 1) / d; }
    static constexpr U ticks(U cycles) { return ceildiv(cycles * l2, core); }
    static constexpr U cycles(U t) { return ceildiv(t * core, l2); }
    struct Line {
        // Zero means absent. A nonzero timestamp becomes readable at that tick.
        U fill[4]{};
        uint8_t slot[4]{};
        uint8_t dirty = 0;
        U unlocked() const {
            return std::max(std::max(fill[0], fill[1]), std::max(fill[2], fill[3]));
        }
    };
    struct Set {
        // MRU first. The low five spare bits of each line address select the
        // payload slot. Reordering tags never moves in-flight sector state.
        U tags[ways]{};
        Line lines[ways];
        unsigned count = 0;
        void promote(unsigned pos, U tag) {
            if (pos) std::memmove(tags + 1, tags, pos * sizeof(U));
            tags[0] = tag;
        }
    };
    struct Mshr { U release = 0; unsigned readers = 0; };
    // One outstanding-read response can drain per L2 tick. Reserve the first
    // free slot at or after fill, allowing earlier fills to use intervening
    // holes. A tagged ring grows only on unusually long bursts.
    struct Calendar {
        struct Word { U epoch = 0, bits = 0; };
        std::vector<Word> words = std::vector<Word>(64);
        U reserve(U start, U now) {
            for (U n = start >> 6;; ++n) {
                while (n - (now >> 6) >= words.size()) {
                    std::vector<Word> larger(words.size() * 2);
                    for (auto w : words)
                        if (w.bits) larger[w.epoch & (larger.size() - 1)] = w;
                    words.swap(larger);
                }
                auto &w = words[n & (words.size() - 1)];
                if (w.epoch != n) w = Word{n, 0};
                U free = ~w.bits & (~U(0) << (start & 63));
                if (free) {
                    unsigned bit = __builtin_ctzll(free);
                    w.bits |= U(1) << bit;
                    return n * 64 + bit;
                }
                start = 0;
            }
        }
    };
    struct Bank {
        U lookup = 0, fill = 0;
        Calendar drain;
        Mshr mshr[entries];
        unsigned cursor = 0;
    };
    std::unique_ptr<Set[]> cache{new Set[parts * sets]};
    std::unique_ptr<Bank[]> banks{new Bank[parts]};
    U channels[16]{}, reads = 0, writes = 0, rop, memory, service;

    Answer retry(U now, U tick) const {
        // Earliest issue whose ROP arrival can use the requested lookup tick.
        U first = (tick - 2) * core / l2 + 1;
        return {std::max(now + 1, first > rop ? first - rop : 0), Outcome::Retry};
    }
    U transfer(unsigned ch, U lookup, unsigned sectors) {
        // FCFS reservation per channel. Efficiency represents bank scheduling,
        // row locality and read/write switch costs. No per-command FR-FCFS.
        U &tail = channels[ch];
        U arrival = ceildiv((lookup + 1) * (core * unit), l2) + memory;
        tail = std::max(tail, arrival) + sectors * service;
        return ceildiv(tail * l2, core * unit);
    }

public:
    explicit Cache(double dram_efficiency = 0.8, double latency_scale = 1.0) {
        if (!(dram_efficiency > 0 && dram_efficiency <= 1) ||
            !(latency_scale > 0 && std::isfinite(latency_scale)))
            throw std::invalid_argument("Invalid memory model parameters");
        rop = std::llround(260 * latency_scale);
        // Fixed DRAM transport delay in core cycles plus CAS in DRAM ticks.
        memory = std::llround((254.0 + 24.0 * core / dram) * unit * latency_scale);
        // 16 channels x 32 B x 13.801 GHz / 4 = 1766.528 GB/s.
        service = std::llround(4.0 * core * unit / (dram * dram_efficiency));
    }
    U dram_reads() const { return reads; }
    U dram_writes() const { return writes; }

    // FlashGPU-Sim release addrdec.cc, hashing.cc and gpu-cache.cc. CHIP
    // mask 0xf00, low three bank bits 0x30080. The original byte address
    // remains the tag even when packed partition addresses coincide.
    static unsigned partition(U addr) {
        unsigned a = unsigned(addr >> 8);
        unsigned seed = ((a & 15) << 3) | ((addr >> 7) & 1) | ((a >> 7) & 6);
        unsigned fold = (a >> 6) ^ (a >> 7) ^ (a >> 8) ^ (a >> 9) ^
                        (a >> 10) ^ (a >> 11) ^ (a >> 12);
        return (seed ^ fold ^ a ^ (a >> 3) ^ (a << 3)) & 127;
    }
    static unsigned set_index(U addr) {
        // Drop the seven offset bits and the seven partition bits.
        U line = ((addr >> 12) & 15) | ((addr >> 14) & ~U(15));
        unsigned a = unsigned(line >> 8);
        unsigned fold = a ^ (a >> 2) ^ (a >> 3) ^ (a >> 4) ^ (a >> 7) ^
                        (a >> 10) ^ (a >> 12) ^ (a >> 13) ^ (a >> 15) ^
                        (a >> 17) ^ (a >> 18) ^ (a >> 19) ^ (a << 4);
        return (unsigned(line) ^ fold) & 255;
    }
    Answer access(U cycle, U address, bool write = false) {
        assert(!(address & 31));
        unsigned p = partition(address), s = (address >> 5) & 3;
        Bank &b = banks[p];
        // The first L2 edge after ROP admission transfers the queued request.
        U arrival = ticks(cycle + rop) + 1;
        U t = std::max(arrival, b.lookup);
        if (t >= arrival + 64) return retry(cycle, t - 63);
        Set &set = cache[p * sets + set_index(address)];
        U tag = address & ~U(127);
        unsigned pos = 0;
        while (pos < set.count && (set.tags[pos] & ~U(127)) != tag) ++pos;
        bool fresh = pos == set.count;
        unsigned way = fresh ? pos : set.tags[pos] & 31;
        if (fresh && pos == ways) {
            U earliest = ~U(0);
            do {
                way = set.tags[--pos] & 31;
                U available = set.lines[way].unlocked();
                earliest = std::min(earliest, available);
                if (available <= t) break;
            } while (pos);
            if (earliest > t) return retry(cycle, earliest);
        }
        Line &line = set.lines[way];
        U fill = fresh ? 0 : line.fill[s];
        Outcome outcome = fill == 0 ? Outcome::Forward :
                          fill > t ? Outcome::Merge : Outcome::Hit;
        unsigned id = b.cursor;
        if (!write && !fill) {
            if (b.mshr[id].release > t) {
                U earliest = b.mshr[id].release;
                for (id = 0; id < entries && b.mshr[id].release > t; ++id)
                    earliest = std::min(earliest, b.mshr[id].release);
                if (id == entries) return retry(cycle, earliest);
            }
        } else if (!write && fill > t && b.mshr[line.slot[s]].readers == 96) {
            return retry(cycle, fill);
        }

        // Every backpressure check precedes all state changes.
        b.lookup = t + 1;
        if (fresh) {
            if (set.count < ways) ++set.count;
            if (line.dirty) {
                unsigned n = __builtin_popcount(unsigned(line.dirty));
                transfer(p >> 3, t, n);
                writes += n;
            }
            line = Line{};
        }
        set.promote(pos, tag | way);
        if (write) {
            // Write back on eviction. An aligned full-sector overwrite makes
            // new data immediately readable, even if an older read is pending.
            line.dirty |= uint8_t(1u << s);
            line.fill[s] = t;
            return {cycles(t + 1), outcome};
        }
        if (outcome == Outcome::Hit) return {cycles(t + 1), outcome};
        if (!fill) {
            ++reads;
            fill = std::max(b.fill, transfer(p >> 3, t, 1));
            b.fill = fill + 1;
            line.fill[s] = fill;
            line.slot[s] = uint8_t(id);
            b.cursor = id + 1 == entries ? 0 : id + 1;
            b.mshr[id] = Mshr{};
        }
        Mshr &m = b.mshr[line.slot[s]];
        ++m.readers;
        m.release = b.drain.reserve(std::max(fill, m.release) + 1, t);
        return {cycles(m.release + 1), outcome};
    }
};
} // namespace sim

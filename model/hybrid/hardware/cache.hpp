#pragma once
// Trace-level model for Andante L2/DRAM hierarchy. Times at the API are core cycles.
// Each request covers one complete aligned 32-byte sector. A Forward is a
// first-touch sector miss, including lazy store allocation. Count actual DRAM
// sectors with dram_reads() and dram_writes(). No final dirty flush is implied.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace sim {
enum class Outcome { Hit, Merge, Forward, Retry };
struct Answer { uint64_t ready; Outcome outcome; };

struct CacheConfig {
    unsigned parts = 128, sets = 256, ways = 24, entries = 192, merge_limit = 96,
             lookup_queue = 64, dram_channels = 16;
    unsigned core_mhz = 2895, l2_mhz = 2317, dram_mhz = 13801;
    double rop_cycles = 260.0, dram_base_cycles = 254.0, dram_cas_ticks = 24.0,
           dram_ticks_per_burst = 4.0;
    double dram_efficiency = 0.8, latency_scale = 1.0;
    bool use_rtx5090_hash = false;
};

class Cache {
    using U = uint64_t;
    static constexpr U unit = 65536; // fractional core cycles for the channel service clock
    static constexpr U ceildiv(U x, U d) { return (x + d - 1) / d; }
    static bool is_pow2(unsigned n) { return n != 0 && (n & (n - 1)) == 0; }
    static CacheConfig validated(const CacheConfig &c) {
        if (!is_pow2(c.parts) || !is_pow2(c.sets) ||
            c.ways == 0 || c.ways > 31 || c.entries == 0 || c.entries > 255 ||
            c.merge_limit == 0 || c.lookup_queue == 0 || c.dram_channels == 0 ||
            c.core_mhz == 0 || c.l2_mhz == 0 || c.dram_mhz == 0 ||
            !(std::isfinite(c.rop_cycles) && c.rop_cycles >= 0) ||
            !(std::isfinite(c.dram_base_cycles) && c.dram_base_cycles >= 0) ||
            !(std::isfinite(c.dram_cas_ticks) && c.dram_cas_ticks >= 0) ||
            !(std::isfinite(c.dram_ticks_per_burst) && c.dram_ticks_per_burst > 0) ||
            !(std::isfinite(c.dram_efficiency) && c.dram_efficiency > 0 && c.dram_efficiency <= 1) ||
            !(std::isfinite(c.latency_scale) && c.latency_scale > 0 && c.latency_scale <= 10000.0))
            throw std::invalid_argument("Invalid cache configuration");
        return c;
    }
    static CacheConfig default_config(double dram_efficiency, double latency_scale) {
        CacheConfig c;
        c.dram_efficiency = dram_efficiency;
        c.latency_scale = latency_scale;
        c.use_rtx5090_hash = true;
        return c;
    }

    U ticks(U cycles) const { return ceildiv(cycles * cfg.l2_mhz, cfg.core_mhz); }
    U cycles(U t) const { return ceildiv(t * cfg.core_mhz, cfg.l2_mhz); }
    unsigned channel_of(unsigned p) const {
        return static_cast<unsigned>((U(p) * cfg.dram_channels) / cfg.parts);
    }

    struct Line {
        // Zero means absent. A nonzero timestamp becomes readable at that tick.
        // pending_until keeps the line pinned against eviction until a DRAM fill completes.
        U fill[4]{};
        U pending_until[4]{};
        uint8_t slot[4]{};
        uint8_t dirty = 0;
        U unlocked() const {
            U ready = 0;
            for (unsigned i = 0; i < 4; ++i)
                ready = std::max(ready, std::max(fill[i], pending_until[i]));
            return ready;
        }
    };
    struct Set {
        // MRU first. The low five spare bits of each line address select the
        // payload slot. Reordering tags never moves in-flight sector state.
        std::vector<U> tags;
        std::vector<Line> lines;
        unsigned count = 0;
        explicit Set(unsigned ways = 0) : tags(ways, 0), lines(ways) {}
        void promote(unsigned pos, U tag) {
            if (pos) std::memmove(tags.data() + 1, tags.data(), pos * sizeof(U));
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
        std::vector<Mshr> mshr;
        unsigned cursor = 0;
        explicit Bank(unsigned entries = 0) : mshr(entries) {}
    };

    CacheConfig cfg;
    bool use_rtx5090_hash;
    unsigned part_bits;
    std::vector<Set> cache;
    std::vector<Bank> banks;
    std::vector<U> channels;
    U reads = 0, writes = 0, rop = 0, memory = 0, service = 0;

    Answer retry(U now, U tick) const {
        // Earliest issue whose ROP arrival can use the requested lookup tick.
        U first = tick >= 2 ? (tick - 2) * cfg.core_mhz / cfg.l2_mhz + 1 : 0;
        return {std::max(now + 1, first > rop ? first - rop : 0), Outcome::Retry};
    }
    U transfer(unsigned ch, U lookup, unsigned sectors) {
        // FCFS reservation per channel. Efficiency represents bank scheduling,
        // row locality and read/write switch costs. No per-command FR-FCFS.
        U &tail = channels[ch];
        U arrival = ceildiv((lookup + 1) * (U(cfg.core_mhz) * unit), cfg.l2_mhz) + memory;
        tail = std::max(tail, arrival) + sectors * service;
        return ceildiv(tail * cfg.l2_mhz, U(cfg.core_mhz) * unit);
    }

public:
    explicit Cache(const CacheConfig &config)
        : cfg(validated(config)),
          use_rtx5090_hash(config.use_rtx5090_hash),
          part_bits(static_cast<unsigned>(__builtin_ctz(cfg.parts))),
          cache(std::size_t(cfg.parts) * cfg.sets, Set(cfg.ways)),
          banks(cfg.parts, Bank(cfg.entries)),
          channels(cfg.dram_channels, 0) {
        rop = static_cast<U>(std::llround(cfg.rop_cycles * cfg.latency_scale));
        // Fixed DRAM transport delay in core cycles plus CAS in DRAM ticks.
        memory = static_cast<U>(std::llround(
            (cfg.dram_base_cycles + cfg.dram_cas_ticks * double(cfg.core_mhz) / double(cfg.dram_mhz))
            * unit * cfg.latency_scale));
        // Default: 16 channels x 32 B x 13.801 GHz / 4 = 1766.528 GB/s.
        service = static_cast<U>(std::llround(
            cfg.dram_ticks_per_burst * double(cfg.core_mhz) * unit
            / (double(cfg.dram_mhz) * cfg.dram_efficiency)));
    }
    explicit Cache(double dram_efficiency = 0.8, double latency_scale = 1.0)
        : Cache(default_config(dram_efficiency, latency_scale)) {}

    const CacheConfig &config() const { return cfg; }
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
    unsigned partition_of(U addr) const {
        if (use_rtx5090_hash) return partition(addr);
        return static_cast<unsigned>((addr >> 7) & U(cfg.parts - 1));
    }
    unsigned set_of(U addr) const {
        if (use_rtx5090_hash) return set_index(addr);
        return static_cast<unsigned>((addr >> (7 + part_bits)) & U(cfg.sets - 1));
    }
    Answer access(U cycle, U address, bool write = false) {
        assert(!(address & 31));
        unsigned p = partition_of(address), s = (address >> 5) & 3;
        Bank &b = banks[p];
        // The first L2 edge after ROP admission transfers the queued request.
        U arrival = ticks(cycle + rop) + 1;
        U t = std::max(arrival, b.lookup);
        if (t >= arrival + cfg.lookup_queue) return retry(cycle, t - (cfg.lookup_queue - 1));
        Set &set = cache[std::size_t(p) * cfg.sets + set_of(address)];
        U tag = address & ~U(127);
        unsigned pos = 0;
        while (pos < set.count && (set.tags[pos] & ~U(127)) != tag) ++pos;
        bool fresh = pos == set.count;
        unsigned way = fresh ? pos : set.tags[pos] & 31;
        if (fresh && pos == cfg.ways) {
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
                for (id = 0; id < cfg.entries && b.mshr[id].release > t; ++id)
                    earliest = std::min(earliest, b.mshr[id].release);
                if (id == cfg.entries) return retry(cycle, earliest);
            }
        } else if (!write && fill > t && b.mshr[line.slot[s]].readers == cfg.merge_limit) {
            return retry(cycle, fill);
        }

        // Every backpressure check precedes all state changes.
        b.lookup = t + 1;
        if (fresh) {
            if (set.count < cfg.ways) ++set.count;
            if (line.dirty) {
                unsigned n = __builtin_popcount(unsigned(line.dirty));
                transfer(channel_of(p), t, n);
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
            fill = std::max(b.fill, transfer(channel_of(p), t, 1));
            b.fill = fill + 1;
            line.fill[s] = fill;
            line.pending_until[s] = fill;
            line.slot[s] = uint8_t(id);
            b.cursor = id + 1 == cfg.entries ? 0 : id + 1;
            b.mshr[id] = Mshr{};
        }
        Mshr &m = b.mshr[line.slot[s]];
        ++m.readers;
        m.release = b.drain.reserve(std::max(fill, m.release) + 1, t);
        return {cycles(m.release + 1), outcome};
    }
};
} // namespace sim

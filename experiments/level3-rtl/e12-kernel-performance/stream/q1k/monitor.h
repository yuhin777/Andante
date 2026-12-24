#pragma once
#include "plan.h"
#include "registers.h"
#include <array>
#include <chrono>
#include <iostream>

namespace q1k {
// One descriptor at most per hart per CTA. Three disjoint index miss intervals
// bracket two intervals with Main progress on both harts. If neither hart has
// retired a CTA, one descriptor must span a Main write on its own hart.
class Progress {
    using Clock = std::chrono::steady_clock;
    Clock::time_point next{};
    std::array<uint32_t, 16> sample{};
    unsigned polls = 0, step = 0;
    bool witnessed = false;

  public:
    template <class Bus> void observe(Bus &bus) {
        using namespace ob4_csr;
        if (witnessed || Clock::now() < next)
            return;
        next = Clock::now() + std::chrono::microseconds(25);
        ++polls;
        constexpr unsigned index = L2 + 8 * 5;
        constexpr unsigned d0 = native(0) + 4 * 7, d1 = native(1) + 4 * 7;
        const auto releases = bus.read(Releases);
        if (releases != sample[0]) {
            step = 0;
            sample.fill(0);
            sample[0] = releases;
            sample[1] = bus.read(index);
        }
        if (!releases)
            return;
        const unsigned pos = 2 + 3 * step;
        if (step % 2 == 0) {
            sample[pos] = bus.read(index);
            if (sample[pos] == sample[pos - 1])
                return;
            if (step == 4) {
                sample[15] = bus.read(Releases);
                witnessed = sample[15] == sample[0];
                return;
            }
            sample[pos + 1] = bus.read(d0);
            sample[pos + 2] = bus.read(d1);
        } else {
            sample[pos] = bus.read(d0);
            sample[pos + 1] = bus.read(d1);
            if (sample[pos] == sample[pos - 2] || sample[pos + 1] == sample[pos - 1])
                return;
            sample[pos + 2] = bus.read(index);
        }
        ++step;
    }

    template <class Bus> void report(Bus &bus, bool mixed, bool failed) const {
        using namespace ob4_csr;
        std::cout << "OVERLAP samples=" << polls << " witness=" << witnessed << " values=";
        for (unsigned i = 0; i < sample.size(); ++i)
            std::cout << (i ? "," : "") << sample[i];
        std::cout << "\nL2";
        std::array<uint64_t, L2Counters> totals{};
        for (unsigned i = 0; i < totals.size(); ++i) {
            const auto lo = bus.read(L2 + i * 8);
            totals[i] = lo | (uint64_t(bus.read(L2 + i * 8 + 4)) << 32);
            std::cout << ' ' << totals[i];
        }
        for (unsigned h = 0; h < 2; ++h) {
            std::cout << "\nHART " << h;
            for (unsigned i = 0; i < NativeWords; ++i)
                std::cout << ' ' << bus.read(native(h) + 4 * i);
        }
        std::cout << std::endl;
        if (failed) {
            const auto hi = bus.read(FaultIdHead);
            std::cerr << "Fault key_id=" << fault_id(hi) << " head=" << fault_head(hi) << '\n';
            return;
        }
        const auto misses = totals[3] + totals[4] + totals[5];
        check(misses == totals[9] && totals[11] == 64 * misses && uint32_t(misses) == bus.read(Misses) &&
                  uint32_t(totals[0] + totals[1] + totals[2]) == bus.read(Hits),
              "L2 counters");
        check(totals[2] + totals[5] + totals[8] == index_reads(), "index traffic mismatch");
        check(mixed || !witnessed, "unexpected same-hart overlap in Serial");
    }
};
} // namespace q1k

#include "cache.hpp"
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <random>

using sim::Cache;
using sim::Outcome;
using U = uint64_t;
#define CHECK(expr) do { if (!(expr)) { std::cerr << "Failed line " << __LINE__ \
  << ": " << #expr << '\n'; std::abort(); } } while (false)

static void decoder() {
    // Parity masks from each new_index bit in the publisher's hashing.cc.
    constexpr U h7[] = {0x1fc9, 0x3f92, 0x7f24, 0xfe49, 0x1fc92, 0x3f924, 0x7f248};
    constexpr U h8[] = {0xeb49d, 0x1d693a, 0x3ad274, 0x75a4e8,
                        0xeb49d1, 0x1d693a2, 0x3ad2744, 0x75a4e88};
    std::mt19937_64 rng(0x5090);
    for (unsigned i = 0; i < 100000; ++i) {
        U a = (i < 64 ? U(1) << i : rng()) & ~U(31);
        unsigned p = ((a & 0xf00) >> 5) | ((a & 0x80) >> 7) | ((a & 0x30000) >> 15);
        for (unsigned j = 0; j < 7; ++j) p ^= __builtin_parityll((a >> 8) & h7[j]) << j;
        U packed = 0;
        for (unsigned k = 0, bit = 0; k < 64; ++k)
            if (!(0x30f80ULL & (U(1) << k))) packed |= ((a >> k) & 1) << bit++;
        unsigned index = (packed >> 7) & 255;
        for (unsigned j = 0; j < 8; ++j)
            index ^= __builtin_parityll((packed >> 15) & h8[j]) << j;
        CHECK(Cache::partition(a) == p && Cache::set_index(a) == index);
    }
}

static void sectors() {
    Cache c;
    auto a = c.access(0, 0), b = c.access(0, 0);
    CHECK(a.outcome == Outcome::Forward && b.outcome == Outcome::Merge);
    CHECK(a.ready > 514 && b.ready > a.ready);
    CHECK(c.access(1, 32).outcome == Outcome::Forward && c.dram_reads() == 2);
    CHECK(c.access(1, 64, true).outcome == Outcome::Forward);
    CHECK(c.access(1, 64).outcome == Outcome::Hit && c.dram_reads() == 2);
    CHECK(c.access(2, 32, true).outcome == Outcome::Merge);
    CHECK(c.access(2, 32).outcome == Outcome::Hit);
    auto hit = c.access(b.ready, 0);
    CHECK(hit.outcome == Outcome::Hit && hit.ready - b.ready >= 260);
    CHECK(hit.ready - b.ready < 270 && c.dram_writes() == 0);
}

static void replacement() {
    constexpr U stride = U(1) << 49; // outside both published hash windows
    Cache c;
    for (U i = 0; i < 24; ++i)
        CHECK(c.access(0, i * stride).outcome == Outcome::Forward);
    auto blocked = c.access(0, 24 * stride);
    CHECK(blocked.outcome == Outcome::Retry && blocked.ready > 0);
    CHECK(c.access(0, 24 * stride).ready == blocked.ready && c.dram_reads() == 24);
    CHECK(c.access(blocked.ready, 24 * stride).outcome == Outcome::Forward);
    CHECK(c.access(2000, stride).outcome == Outcome::Hit);
    CHECK(c.access(2000, 0).outcome == Outcome::Forward);
    CHECK(c.access(2000, stride).outcome == Outcome::Hit);
    CHECK(c.access(2000, 2 * stride).outcome == Outcome::Forward);
    Cache w;
    for (U a = 0; a < 128; a += 32) w.access(0, a, true);
    for (U i = 1; i <= 24; ++i) w.access(0, i * stride, true);
    CHECK(w.dram_writes() == 4 && !w.dram_reads());
}

static void pressure() {
    Cache c;
    for (U i = 0; i < 64; ++i) CHECK(c.access(0, 0, true).outcome != Outcome::Retry);
    auto busy = c.access(0, 0);
    CHECK(busy.outcome == Outcome::Retry && c.access(busy.ready, 0).outcome == Outcome::Hit);
    Cache m;
    for (U i = 0; i < 96; ++i)
        CHECK(m.access(i*5/4, 0).outcome == (i ? Outcome::Merge : Outcome::Forward));
    auto limited = m.access(120, 0);
    CHECK(limited.outcome == Outcome::Retry && limited.ready > 120);
    CHECK(m.access(limited.ready, 0).outcome == Outcome::Hit && m.dram_reads() == 1);
    Cache r;
    unsigned n = 0;
    for (U a = 0; n < 193; a += 128) {
        if (Cache::partition(a)) continue;
        auto ans = r.access(n * 5 / 4, a);
        if (n < 192) CHECK(ans.outcome == Outcome::Forward);
        else {
            CHECK(ans.outcome == Outcome::Retry && r.dram_reads() == 192);
            CHECK(r.access(ans.ready, a).outcome == Outcome::Forward);
        }
        ++n;
    }
}

static U service(double eff, double scale) {
    Cache c(eff, scale);
    U finish = 0;
    unsigned per[8]{};
    for (U a = 0; c.dram_reads() < 8 * 48; a += 32) {
        auto p = Cache::partition(a);
        if (p >= 8 || per[p] == 48) continue;
        auto ans = c.access(0, a);
        CHECK(ans.outcome == Outcome::Forward);
        finish = std::max(finish, ans.ready);
        ++per[p];
    }
    return finish;
}

int main(int argc, char **argv) {
    decoder();
    sectors();
    replacement();
    pressure();
    U fast = service(1, 1), slow = service(0.5, 1);
    CHECK(slow - fast >= 320 && slow - fast <= 325);
    CHECK(service(1, 2) > fast + 510);
    std::cout << "Cache checks passed. Single-channel 384-sector burst at 100% and 50% efficiency: "
              << fast << ", " << slow << " core cycles.\n";
    if (argc < 2) return 0;
    U count = std::strtoull(argv[1], nullptr, 10);
    Cache c;
    U checksum = 0, retries = 0, now = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (U i = 0; i < count; ++i) {
        // Eight readers per 128-byte line, 64 requests per core cycle.
        U a = (i / 32) * 128 + (i & 3) * 32;
        now = std::max(now, i / 64);
        auto ans = c.access(now, a);
        while (ans.outcome == Outcome::Retry) {
            ++retries;
            ans = c.access(now = ans.ready, a);
        }
        checksum += ans.ready;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << count << " requests in " << sec << " s, " << count / sec / 1e6
              << " Mreq/s, reads " << c.dram_reads() << ", retries " << retries
              << ", checksum " << checksum << '\n';
}

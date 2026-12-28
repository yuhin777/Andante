#pragma once
#include "layout.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace q1k {
using Image = std::vector<uint8_t>;
using Winners = std::vector<unsigned>;
constexpr unsigned IdBits = 20, IdMask = (1u << IdBits) - 1;
constexpr unsigned max_keys = INDEX_KEYS(HISTORY), k = INDEX_TOPK;
constexpr unsigned tile(unsigned r) {
    return (r / 4) * REQUEST_BYTES;
}
constexpr unsigned pos(unsigned r, unsigned base, unsigned stride) {
    return tile(r) + base + (r % 4) * stride;
}
constexpr unsigned live(unsigned r) {
    return INDEX_KEYS(HISTORY - Q_ROWS + 1 + r);
}
static_assert(sizeof(unsigned) == 4 && sizeof(float) == 4 && SUFFIX_ROWS == 4);
static_assert(Q_ROWS == 4 * REQUEST_COUNT && REQUEST_COUNT * REQUEST_BYTES <= INDEX_K);
static_assert(640 <= INDEX_Q && INDEX_Q + 4 * 72 * INDEX_HEADS <= INDEX_IDS);
static_assert(INDEX_IDS + 4 * 4 * k <= QUERY && QUERY + 4 * QUERY_STRIDE <= OUTPUT);
static_assert(OUTPUT + 4 * ROW_STRIDE <= LSE && LSE + 4 * 512 <= REQUEST_BYTES);
static_assert(live(0) >= k && live(Q_ROWS - 1) == max_keys && max_keys % 16 == 0 &&
              max_keys <= (k == 512 ? 262144 : 1048576));
// A 1 Mi token pool has 65536 groups. The descriptor carries the
// group count in a 32-bit field and the hardware retains all 17 bits.
static_assert(max_keys / 16 <= 65536);
static_assert(INDEX_K + (max_keys / 16) * 1088 <= LOCAL_MAP);
static_assert(GLOBAL_KV + GLOBAL_BYTES <= IMAGE_BYTES);
inline void require(bool ok, const std::string &why) {
    if (!ok)
        throw std::runtime_error(why);
}
template <class T> void put(uint8_t *p, T x) {
    std::memcpy(p, &x, sizeof(x));
}
void descriptor(uint8_t *d, unsigned r) {
    std::memset(d, 0, 128);
    put<uint64_t>(d, DDR_BASE + pos(r, INDEX_Q, 72 * INDEX_HEADS));
    put<uint64_t>(d + 8, DDR_BASE + INDEX_K);
    put<uint64_t>(d + 16, DDR_BASE + pos(r, INDEX_IDS, 4 * k));
    put<uint32_t>(d + 24, max_keys / 16);
    put<uint32_t>(d + 28, 8 + 2 * (INDEX_HEADS == 64) + (k == 2048));
    put<uint32_t>(d + 32, live(r));
    put<uint32_t>(d + 36, live(r + 1));
}

void descriptors(uint8_t *m) {
    for (unsigned r = 0; r < Q_ROWS; r += 2)
        descriptor(m + tile(r) + 128 * ((r % 4) / 2), r);
}
inline uint64_t rank(float x, unsigned id) {
    if (id > IdMask || !std::isfinite(x))
        throw std::runtime_error("invalid rank operand or ID");
    uint32_t b;
    std::memcpy(&b, &x, 4);
    if (x == 0)
        b = 0;
    uint32_t code = b >> 31 ? ~b : b ^ 0x80000000u;
    return (uint64_t(code) << IdBits) | id;
}
struct Result {
    unsigned first, last, bound, cutoff;
};
std::array<Result, Q_ROWS> results;
Winners select(uint8_t *m, unsigned r, std::vector<uint64_t> &c, std::ostream *ranks = nullptr) {
    require(c.size() == live(r), "candidate span");
    if (ranks) {
        // Only the two-row export observes rank codes. nth_element reorders c.
        std::vector<uint32_t> ordered;
        ordered.reserve(c.size());
        for (auto pair : c) {
            require((pair & IdMask) == ordered.size(), "noncanonical rank order");
            ordered.push_back(uint32_t(pair >> IdBits));
        }
        ranks->write(reinterpret_cast<const char *>(ordered.data()), 4 * ordered.size());
    }
    std::nth_element(c.begin(), c.begin() + k, c.end(), std::greater<uint64_t>());
    const uint64_t bound = *std::min_element(c.begin(), c.begin() + k);
    require(c.size() == k || *std::max_element(c.begin() + k, c.end()) < bound, "rank partition");
    Winners ids(k);
    for (unsigned j = 0; j < k; ++j)
        ids[j] = c[j] & IdMask;
    std::sort(ids.begin(), ids.end());
    require(ids.back() < live(r) && std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
            "invalid selection");
    results[r] = {ids.front(), ids.back(), unsigned(bound >> IdBits), unsigned(bound & IdMask)};
    std::memcpy(m + pos(r, INDEX_IDS, 4 * k), ids.data(), 4 * k);
    return ids;
}
unsigned jobs = 1;
template <class Fn> void parallel(unsigned count, Fn fn) {
    std::atomic<unsigned> next{0};
    std::vector<std::future<void>> tasks;
    for (unsigned t = 0; t < std::min<unsigned>(count, jobs); ++t)
        tasks.push_back(std::async(std::launch::async, [&] {
            for (unsigned i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;)
                fn(i);
        }));
    for (auto &task : tasks)
        task.get();
}
void save(const char *path, const Image &m) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(m.data()), m.size());
    f.close();
    require(f.good(), std::string("write failed ") + path);
}
int compare(const char *path) {
    std::ifstream ref("expected.bin", std::ios::binary), got(path, std::ios::binary);
    Image a(1 << 20), b(a.size());
    for (unsigned offset = 0; offset < IMAGE_BYTES; offset += a.size()) {
        require(bool(ref.read(reinterpret_cast<char *>(a.data()), a.size())), "short expected.bin");
        require(bool(got.read(reinterpret_cast<char *>(b.data()), b.size())), "short readback");
        if (a != b) {
            auto j = std::mismatch(a.begin(), a.end(), b.begin()).first - a.begin();
            std::cerr << "DDR mismatch at 0x" << std::hex << offset + j << " expected " << unsigned(a[j])
                      << " observed " << unsigned(b[j]) << std::dec << '\n';
            return 1;
        }
    }
    require(ref.peek() == EOF && got.peek() == EOF, "unexpected file size");
    std::cout << "PASS " << IMAGE_BYTES << " bytes\n";
    return 0;
}
// The streaming-engine test reads one real end-of-context pair. Keep all
// pointers in the descriptor at their original positions in the Q1024 image.
template <class Row> int export_pair(Image &m, Row row) {
    constexpr unsigned first = Q_ROWS - 2;
    std::ofstream out("case.tile", std::ios::binary);
    const auto copy = [&](unsigned start, unsigned length) {
        require(uint64_t(start) + length <= m.size(), "pair span");
        out.write(reinterpret_cast<const char *>(m.data() + start), length);
    };
    copy(tile(first) + 128, 64);
    copy(pos(first, INDEX_Q, INDEX_HEADS * 72), 2 * INDEX_HEADS * 72);
    copy(INDEX_K, 68 * max_keys);
    for (unsigned r = first; r < Q_ROWS; ++r)
        row(m.data(), r, &out);
    copy(pos(first, INDEX_IDS, 4 * k), 8 * k);
    out.close();
    require(out.good(), "writing case.tile");
    std::cout << "PASS case.tile rows=" << first << "," << first + 1 << " bounds=" << live(first) << ","
              << live(first + 1) << std::endl;
    return 0;
}

template <class Setup, class Row> int run(int argc, char **argv, Setup setup, Row row) {
    if (argc == 3 && std::string(argv[1]) == "check")
        return compare(argv[2]);
    const bool pair = argc >= 2 && std::string(argv[1]) == "pair";
    require(argc == 2 || (pair && argc == 3),
            "usage: ./oracle WORKERS | ./oracle pair [WORKERS] | ./oracle check output.bin");
    require(!pair || Q_ROWS == 1024, "pair export requires a complete 1024-row suffix");
    const auto workers = pair ? (argc == 3 ? std::stoul(argv[2]) : 1) : std::stoul(argv[1]);
    require(workers >= 1 && workers <= 256, "invalid thread count");
    jobs = unsigned(workers);
    require(std::fesetround(FE_TONEAREST) == 0, "rounding");
    auto start = std::chrono::steady_clock::now();
    auto secs = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    Image m(IMAGE_BYTES, 0xa5);
    setup(m);
    descriptors(m.data());
    if (pair)
        return export_pair(m, row);
    save("input.bin", m);
    std::cerr << "prepared " << Q_ROWS << " rows " << secs() << " s\n";
    parallel(Q_ROWS, [&](unsigned r) { row(m.data(), r, nullptr); });
    std::ofstream f("selections.csv");
    f << "row,context,live,first,last,cutoff_rank,cutoff_id\n";
    for (unsigned r = 0; r < Q_ROWS; ++r) {
        auto p = results[r];
        f << r << ',' << HISTORY - Q_ROWS + 1 + r << ',' << live(r) << ',' << p.first << ',' << p.last
          << ',' << p.bound << ',' << p.cutoff << '\n';
    }
    f.close();
    require(f.good(), "write failed selections.csv");
    save("expected.bin", m);
    std::cout << "PASS L=" << HISTORY << " Q=" << Q_ROWS << " workers=" << jobs << " bytes=" << m.size()
              << " elapsed=" << secs() << " s\n";
    return 0;
}
} // namespace q1k

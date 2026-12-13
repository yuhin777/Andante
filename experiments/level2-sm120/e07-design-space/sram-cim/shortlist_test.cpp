#include "Vshortlist.h"
#include "profiles.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <queue>
#include <random>
#include <vector>

namespace {
using Word = uint32_t;
using Scores = std::vector<float>;
using Rows = std::array<Scores,8>;
Vshortlist dut;
std::mt19937 rng(2026);
unsigned long long cycles = 0;
int completed = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "cycle %llu: %s\n", cycles, what);
        std::exit(1);
    }
}

enum { START = 1, INPUT = 2, END = 4, OUTPUT = 8 };

void edge(int expected, Word id = 0) {
    dut.clk = 0;
    dut.eval();
    int actual = dut.start_ready | (dut.in_ready << 1) |
                 (dut.end_ready << 2) | (dut.out_valid << 3);
    check(actual == expected, "unexpected service or handshake");
    if (dut.out_valid) check(dut.out_id == id, "ID, ordering or padding");
    dut.clk = 1;
    dut.eval();
    ++cycles;
}

void reset() {
    dut.rst = 1;
    dut.start_valid = dut.in_valid = dut.end_valid = dut.out_ready = 1;
    edge(0);
    dut.rst = 0;
    dut.start_valid = dut.in_valid = dut.end_valid = dut.out_ready = 0;
}

void start(int k) {
    dut.start_valid = 1;
    dut.large_k = k == 2048;
    edge(START);
    dut.start_valid = 0;
    dut.large_k = !dut.large_k;
}

Word rank_of(float score) {
    check(std::isfinite(score), "nonfinite score");
    Word bits;
    std::memcpy(&bits, &score, sizeof(bits));
    if (score == 0.f) bits = 0;
    return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
}

// The reference orders the original floats, independent of the rank bits
// and the sequence of admissions, discards and merges inside the DUT.
std::vector<Word> sorted_ids(const Scores& scores, int k, Word base) {
    std::vector<Word> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0u);
    std::sort(ids.begin(), ids.end(), [&](Word a, Word b) {
        return scores[a] == scores[b] ? a > b : scores[a] > scores[b];
    });
    if (ids.size() > size_t(k)) ids.resize(k);
    std::sort(ids.begin(), ids.end());
    for (Word& id : ids) id += base;
    ids.resize(k, 0xffffffffu);
    return ids;
}

// Predict service separately with a heap of the best k scores so far.
// Sample its minimum only at the end of seeding and after each full merge.
struct History {
    std::priority_queue<float, Scores, std::greater<float>> best;
    int size = 0;
    float cutoff = 0;

    bool full(float x, int k) {
        best.push(x);
        if (best.size() > size_t(k)) best.pop();
        if (size < k || x >= cutoff) ++size;
        bool merge = size == k + 512;
        if (merge) size = k;
        if (size == k) cutoff = best.top();
        return merge;
    }
};

int split_cycles(int n) { return 32 * ((n + 31) / 32 + 3); }
int merge_cycles(int n) { return split_cycles(n) + 2*n; }

void blocked(int clocks) {
    for (int i = 0; i < clocks; ++i) edge(0);
}

struct Service {
    int full = 0, final = 0, regular_cycles = 0, final_cycles = 0;
};

Service tile(const Rows& rows, int k, bool stress) {
    Service s;
    History history[8];
    Word base[8];
    size_t max_n = 0;
    for (int r = 0; r < 8; ++r) {
        max_n = std::max(max_n, rows[r].size());
        base[r] = stress ? Word(max_visible - rows[r].size()) : 0u;
    }
    start(k);
    int wait = 0;
    for (size_t i = 0; i < max_n; ++i) {
        for (int r = 0; r < 8; ++r) {
            if (i >= rows[r].size()) continue;
            dut.in_valid = 1;
            dut.in_row = r;
            dut.in_id = base[r] + i;
            dut.in_rank = rank_of(rows[r][i]);
            if (stress && !wait && rng() % 8 == 0) {
                dut.in_valid = 0;
                edge(INPUT | END);
                dut.in_valid = 1;
            }
            dut.end_valid = i + 1 == max_n && r == 7;
            // Hold a candidate through the preceding row's entire merge.
            blocked(wait);
            wait = 0;
            edge(INPUT);
            if (history[r].full(rows[r][i], k)) {
                wait = merge_cycles(k + 512);
                ++s.full;
                s.regular_cycles += wait;
            }
        }
    }
    dut.in_valid = 0;
    dut.end_valid = 1;
    blocked(wait);
    edge(INPUT | END);
    dut.end_valid = 0;
    for (const auto& row : history) {
        if (row.size > k) {
            ++s.final;
            s.final_cycles += merge_cycles(row.size);
        }
    }
    blocked(8 + s.final_cycles);
    for (int r = 0; r < 8; ++r) {
        for (Word expected : sorted_ids(rows[r], k, base[r])) {
            edge(0);
            dut.out_ready = 0;
            if (stress && rng() % 7 == 0) {
                edge(OUTPUT, expected);
                edge(OUTPUT, expected);
            }
            dut.out_ready = 1;
            edge(OUTPUT, expected);
        }
    }
    ++completed;
    return s;
}

void interruptions() {
    for (int n : {1, 32, 33, 34, 35, split_cycles(1024) + 1}) {
        start(512);
        dut.in_valid = 1;
        dut.in_rank = 0;
        dut.in_row = 7;
        for (int i = 0; i < 1024; ++i) {
            dut.in_id = i;
            edge(INPUT);
        }
        blocked(n);
        reset(); // A split, drain, bit choice or pending compaction write.
    }
    start(2048);
    dut.end_valid = 1;
    edge(INPUT | END);
    blocked(8 + 1);
    edge(OUTPUT, 0xffffffffu);
    reset();
}

void replay(const char* path) {
    std::ifstream file(path, std::ios::binary);
    for (const auto& p : profiles) {
        Rows scores;
        for (auto& row : scores) {
            row.resize(max_visible);
            file.read(reinterpret_cast<char*>(row.data()), row.size() * sizeof(float));
            check(bool(file), "missing or short score stream");
        }
        for (int n : {131072, 262144, 524288}) {
            Rows rows;
            int v = 0;
            for (int r = 0; r < 8; ++r) {
                int bound = (n - 7 + r - p.window) / p.pool;
                rows[r].assign(scores[r].begin(), scores[r].begin() + bound);
                v += bound;
            }
            auto before = cycles;
            auto s = tile(rows, p.k, false);
            std::printf("replay profile=%s n=%d candidates=%d k=%d full=%d final=%d "
                        "regular_cycles=%d final_cycles=%d selector_cycles=%llu\n",
                        p.name, n, v, p.k, s.full, s.final,
                        s.regular_cycles, s.final_cycles, cycles - before);
        }
    }
    check(file.peek() == std::ifstream::traits_type::eof(), "excess scores");
}
}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    check(argc <= 2, "usage: Vshortlist [scores.bin]");
    reset();
    interruptions();
    for (int k : {512, 2048}) {
        Rows rows;
        int lengths[] = {0, 1, k-1, k, k+1, k+511, k+512, k+1536};
        for (int r = 0; r < 8; ++r)
            for (int i = 0; i < lengths[r]; ++i)
                rows[r].push_back(i % 2 ? -0.f : 0.f);
        tile(rows, k, true);
        for (int r = 0; r < 8; ++r) {
            rows[r].clear();
            for (int i = 0; i < k + 1537; ++i) {
                float x = r == 0 ? float(i) : r == 1 ? -float(i) :
                          r < 5 ? float(int(rng() % 5) - 2) : float(int(rng() % 65536) - 32768);
                rows[r].push_back(x);
            }
        }
        tile(rows, k, true);
        // Overwrite only the live prefix after poisoning every tail lane.
        // Cover all 32 final-group lengths across eight independent rows.
        for (auto& row : rows) row.assign(k + 512, 1.e30f);
        tile(rows, k, false);
        for (int group = 0; group < 4; ++group) {
            for (int r = 0; r < 8; ++r) {
                const int extra = 32 - (8 * group + r);
                rows[r].clear();
                for (int i = 0; i < k + extra; ++i) {
                    // Exercise long common prefixes and cutoff ties at bit zero.
                    const float a = -1.f;
                    rows[r].push_back((i % 7) ? a : std::nextafter(a, -2.f));
                }
            }
            tile(rows, k, true);
        }
        tile({}, k, true);
    }
    if (argc == 2) replay(argv[1]);
    dut.final();
    std::printf("PASS tiles=%d cycles=%llu\n", completed, cycles);
}

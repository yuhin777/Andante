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
bool stopping = false;
bool continuous = false;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "cycle %llu: %s\n", cycles, what);
        std::exit(1);
    }
}

enum { START = 1, INPUT = 2, END = 4, OUTPUT = 8, PAUSE = 16 };

void edge(int expected, Word id = 0) {
    dut.clk = 0;
    dut.eval();
    int actual = dut.start_ready | (dut.in_ready << 1) |
                 (dut.end_ready << 2) | (dut.out_valid << 3) | (dut.pause_ready << 4);
    if (!dut.rst) check(bool(dut.stop_request) == stopping, "registered stop lifetime");
    check(actual == expected, "unexpected service or handshake");
    if (dut.out_valid) check(dut.out_id == id, "ID, ordering or padding");
    dut.clk = 1;
    dut.eval();
    ++cycles;
}

void reset() {
    dut.rst = 1;
    dut.start_valid = dut.in_valid = dut.pause_valid = dut.end_valid = dut.out_ready = 1;
    edge(0);
    stopping = false;
    dut.rst = 0;
    dut.start_valid = dut.in_valid = dut.pause_valid = dut.end_valid = dut.out_ready = 0;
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
// Sample its minimum only at the end of seeding and after each actual row merge.
struct History {
    std::priority_queue<float, Scores, std::greater<float>> best;
    int size = 0;
    float cutoff = 0;

    void accept(float x, int k) {
        if (best.size() < size_t(k)) best.push(x);
        else if (x > best.top()) {
            best.pop();
            best.push(x);
        }
        if (size < k || x >= cutoff) {
            ++size;
            if (size == k) cutoff = best.top();
            if (size == k + 480) stopping = true;
            check(size <= k + 512, "in-flight reserve exhausted");
        }
    }

    int merge(int k, bool final) {
        if (size < k + (final ? 1 : 480)) return 0;
        int n = size;
        cutoff = best.top();
        size = k;
        return n;
    }
};

int split_cycles(int n) { return 32 * ((n + 31) / 32 + 3); }
int merge_cycles(int n) { return split_cycles(n) + 2*n; }

void blocked(int clocks) {
    for (int i = 0; i < clocks; ++i) edge(0);
}

struct Service {
    int pauses = 0, merges = 0, final = 0;
    int regular_cycles = 0, final_cycles = 0;
};

// Compress idle scorer clocks. Each boundary sees only the already committed
// prefix. Drain the rest of the launched group before handing off the RAM.
Service tile(const Rows& rows, int k, bool stress, int heads = 32, bool reserve_test = false,
             Word first_id = 0) {
    const auto before = cycles;
    Service s;
    History history[8];
    Word base[8];
    size_t max_n = 0, pos = 0, candidates = 0;
    for (int r = 0; r < 8; ++r) {
        max_n = std::max(max_n, rows[r].size());
        const Word limit = k == 512 ? 1u << 18 : 1u << 20;
        base[r] = stress ? Word(limit - rows[r].size()) : first_id;
        candidates += rows[r].size();
    }
    start(k);
    auto feed = [&](size_t limit) {
        for (; pos < limit; ++pos) {
            for (int r = 0; r < 8; ++r) {
                if (pos >= rows[r].size()) continue;
                if (stress && rng() % 8 == 0) {
                    dut.in_valid = 0;
                    edge(INPUT | END | (stopping ? PAUSE : 0));
                }
                dut.in_valid = 1;
                dut.in_row = r;
                dut.in_id = base[r] + pos;
                dut.in_rank = rank_of(rows[r][pos]);
                // An offered candidate always wins, even if filtered out.
                dut.end_valid = stress && pos + 1 == max_n;
                dut.pause_valid = stopping && (dut.end_valid || reserve_test);
                edge(INPUT);
                dut.end_valid = dut.pause_valid = 0;
                history[r].accept(rows[r][pos], k);
                check(bool(dut.stop_request) == stopping, "stop threshold edge");
            }
        }
        dut.in_valid = 0;
    };
    auto drain = [&](bool final) {
        dut.end_valid = final;
        dut.pause_valid = stopping;
        edge(INPUT | END | (final ? 0 : PAUSE));
        dut.end_valid = dut.pause_valid = 0;
        int clocks = 0, merges = 0;
        for (auto& row : history) {
            int n = row.merge(k, final);
            if (n) {
                ++merges;
                clocks += merge_cycles(n);
            }
        }
        blocked(8 + clocks);
        if (final) {
            s.final = merges;
            s.final_cycles = clocks;
        } else {
            check(merges > 0, "empty nonterminal stop");
            ++s.pauses;
            s.merges += merges;
            s.regular_cycles += clocks;
            stopping = false;
            check(dut.in_ready && !dut.stop_request, "first legal resume edge");
        }
    };
    if (reserve_test) {
        // Exercise the entire architectural reserve independently of the
        // sampled pipeline. The new group can launch on the crossing edge.
        feed(k + 479);
        check(!dut.stop_request, "premature stop at launch");
        feed(k + 480);
        check(dut.stop_request, "missing stop after launch");
        feed(k + 512);
        drain(false);
    } else {
        const int pending = (heads == 32 ? 3 : 2) + int(continuous);
        for (size_t g = 16; g < max_n; g += 16) {
            feed(g - pending);
            if (stopping) {
                feed(g);
                drain(false);
            }
        }
    }
    feed(max_n);
    drain(true);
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
    stopping = false;
    check(dut.start_ready && !dut.stop_request, "selector retirement");
    if (!stress)
        check(cycles - before == 1 + candidates + 9*s.pauses + s.regular_cycles +
              9 + s.final_cycles + 16*k, "selector service total");
    ++completed;
    return s;
}

void interruptions() {
    for (int n : {-1, 1, 32, 33, 34, 35, split_cycles(1024) + 1}) {
        start(512);
        dut.in_valid = 1;
        dut.in_rank = 0;
        dut.in_row = 0;
        for (int i = 0; i < 1024; ++i) {
            dut.in_id = i;
            edge(INPUT);
            if (i == 991) stopping = true;
        }
        dut.in_valid = 0;
        if (n >= 0) {
            dut.pause_valid = 1;
            edge(INPUT | END | PAUSE);
            dut.pause_valid = 0;
            blocked(1 + n); // Row check plus split, drain, choice or pending copy.
        }
        reset();
    }
    start(2048);
    dut.end_valid = 1;
    edge(INPUT | END);
    blocked(8 + 1);
    edge(OUTPUT, 0xffffffffu);
    reset();
}

int frontier(const Profile& p, int n, int row) {
    return (n - 7 + row - p.window) / p.pool;
}

// Drive only the last aligned suffix of a 1 Mi context. Ties keep the largest
// legal IDs through a nonterminal merge, a final merge and ordered export.
void suffix(const Profile& p) {
    constexpr int n = 1 << 20;
    const int first = frontier(p, n, 7) - (p.k + 512);
    Rows rows;
    for (int r = 0; r < 8; ++r)
        rows[r].assign(frontier(p, n, r) - first, 1.f);
    auto s = tile(rows, p.k, false, p.heads, false, first);
    check(s.pauses == 1 && s.merges == 8 && s.final == 8, "1 Mi suffix merges");
    // Cross bit 19 inside the winning list as well as testing its maximum.
    if (p.k == 2048) tile(rows, p.k, false, p.heads, false, (1u << 19) - p.k);
}

// Feed the entire last eight-row tile through the selector. Keep the archived
// five-profile score file independent of these deterministic boundary tests.
void full_prefix(const Profile& p) {
    constexpr int n = 1 << 20;
    Rows rows;
    std::mt19937 stream(713 + p.heads);
    for (int r = 0; r < 8; ++r) {
        rows[r].resize(frontier(p, n, r));
        for (auto& score : rows[r]) score = float(int(stream() % 65536) - 32768);
        rows[r].back() = 65536.f;
    }
    auto s = tile(rows, p.k, false, p.heads);
    check(s.merges > 0, "missing 1 Mi merges");
    std::printf("full_prefix profile=%s n=%d max_id=%zu pauses=%d merges=%d\n",
                p.name, n, rows.back().size() - 1, s.pauses, s.merges);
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
                int bound = frontier(p, n, r);
                rows[r].assign(scores[r].begin(), scores[r].begin() + bound);
                v += bound;
            }
            auto before = cycles;
            auto s = tile(rows, p.k, false, p.heads);
            std::printf("replay profile=%s n=%d candidates=%d k=%d pauses=%d merges=%d final=%d "
                        "regular_cycles=%d final_cycles=%d selector_cycles=%llu\n",
                        p.name, n, v, p.k, s.pauses, s.merges, s.final,
                        s.regular_cycles, s.final_cycles, cycles - before);
        }
    }
    check(file.peek() == std::ifstream::traits_type::eof(), "excess scores");
}
}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    continuous = argc == 3 && std::strcmp(argv[2], "--continuous") == 0;
    check(argc <= 2 || continuous, "usage: Vshortlist [scores.bin [--continuous]]");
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
        // All rows receive the triggering edge together in logical key order.
        // Preserve one just-under-threshold row until terminal flush.
        for (auto& row : rows) row.assign(k + 513, 1.f);
        rows[1].resize(k + 479);
        rows[3].resize(k + 480);
        auto reserve = tile(rows, k, false, 64, true);
        check(reserve.pauses == 1 && reserve.merges == 7 && reserve.final == 7,
              "shared reserve and retained short row");
        for (auto& row : rows) row.assign(k + 480, 1.f);
        auto terminal = tile(rows, k, true);
        check(!terminal.pauses && terminal.final == 8, "end wins over pending stop");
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
    if (argc >= 2) replay(argv[1]);
    auto boundaries = [&](const Profile& p) {
        suffix(p);
        if (argc >= 2) full_prefix(p);
    };
    for (const auto& p : profiles) boundaries(p);
    boundaries({"ax", 64, 2048, 1, 0});
    boundaries({"dots_bf", 64, 2048, 1, 0});
    dut.final();
    std::printf("PASS tiles=%d cycles=%llu\n", completed, cycles);
}

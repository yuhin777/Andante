// Drive compressed groups of 32 consecutive slots, including masked ones.
// The output oracle sorts all input records without any streaming cutoff.
#include "Vopenbpu4_fold_select.h"
#include "verilated.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <utility>
#include <vector>

using Record = std::pair<uint32_t, uint32_t>;
enum class Pattern {
    Ties, Descend, Ascend, Threshold, Random, SparseTies, MaxId, BitWalk,
    PendingFits, PendingOneOver, PendingTwoOver
};
enum class Abort { None, Append, Split, Compact, Export };

struct Check {
    Vopenbpu4_fold_select d;
    uint64_t edge = 0, merges = 0, cases = 0, words = 0;
    std::mt19937 random{0xc074ab65};

    void require(bool ok, const char *what) {
        if (ok) return;
        std::fprintf(stderr, "FAIL selector case %llu edge %llu %s\n",
                     (unsigned long long)cases, (unsigned long long)edge, what);
        std::exit(1);
    }
    void tick() {
        d.clk = 0;
        d.eval();
        // Launch itself is free for Native. Keep ownership through the
        // final slot even if the row is masked and emits no rank.
        const bool owned = d.rst_n && !d.clear_i && !d.start_i &&
                           (d.group_start_o || (d.fp4_owned_o && !d.group_done_i));
        d.clk = 1;
        d.eval();
        require(d.fp4_owned_o == owned, "FP4 group handoff");
        ++edge;
        d.clk = 0;
    }
    void clear() {
        d.clear_i = 1;
        tick();
        d.clear_i = 0;
        d.eval();
        require(!d.group_start_o && !d.merge_o && !d.word_valid_o, "flush");
    }
    uint32_t rank(Pattern p, unsigned r, unsigned id, unsigned k, unsigned v) {
        switch (p) {
        case Pattern::Ties: return 0x80000000u;
        case Pattern::Descend: return 0xf0000000u - id;
        case Pattern::Ascend: return 0x10000000u + id;
        case Pattern::Threshold: return id < k + 497 - r ? 0x80000000u : 0x407fffffu;
        case Pattern::PendingFits:
        case Pattern::PendingOneOver:
        case Pattern::PendingTwoOver: {
            // Row 0 admits k+496 by slot 29. Row 1 is still waiting
            // for both final keys and may already hold k+495 or k+496.
            const unsigned extra = p == Pattern::PendingFits ? 494 :
                                   p == Pattern::PendingOneOver ? 495 : 496;
            const bool hit = r ? (id < k + extra || id >= k+510)
                               : (id < k+496 || id >= k+512);
            return hit ? 0x80000000u : 0x407fffffu;
        }
        case Pattern::Random: return random();
        case Pattern::SparseTies: return (random() % 11) << 28;
        case Pattern::MaxId: return id + 1 == v ? 0xf1000000u : 0xf0000000u - id;
        case Pattern::BitWalk: return (r ? 0xffffffffu : 0u) ^ (1u << (id % 32));
        }
        std::abort();
    }

    void run(unsigned k, unsigned rows, unsigned a, unsigned b, Pattern pattern,
             Abort stop = Abort::None) {
        ++cases;
        const unsigned v[2] = {a, b};
        const unsigned groups = (std::max(a, b) + 15) / 16;
        std::array<std::vector<Record>, 2> oracle, admitted;
        uint32_t cutoff[2] = {};
        d.start_i = 1;
        d.k2048_i = k == 2048;
        d.two_rows_i = rows == 2;
        d.empty_i = groups == 0;
        d.more_i = groups != 0;
        d.rank_valid_i = d.group_done_i = d.word_ready_i = 0;
        d.slot_ready_i = 1;
        tick();
        d.start_i = 0;
        for (unsigned g = 0; g < groups; ++g) {
            const unsigned wait = random() % 4;
            for (unsigned i = 0; i <= wait; ++i) {
                d.slot_ready_i = i == wait;
                d.eval();
                require(d.group_start_o == (i == wait) && d.input_wait_o == (i != wait) &&
                        !d.merge_o && !d.word_valid_o, "first available group edge");
                tick();
            }
            for (unsigned slot = 0; slot < 32; ++slot) {
                // C2 retires even, odd for one row, then the other.
                const unsigned id = 16 * g + 2 * (slot / 4) + slot % 2, r = (slot / 2) % 2;
                if (slot == 30 && 16 * g == k+496 &&
                    (pattern == Pattern::PendingFits || pattern == Pattern::PendingOneOver ||
                     pattern == Pattern::PendingTwoOver)) {
                    require(admitted[0].size() == k+496, "row 0 has no pending keys");
                    const unsigned reserved = admitted[1].size() + 2 + 16;
                    const unsigned overflow = pattern == Pattern::PendingFits ? 0 :
                                              pattern == Pattern::PendingOneOver ? 1 : 2;
                    require(reserved == k+512+overflow, "row 1 two-key reservation witness");
                }
                d.group_done_i = slot == 31;
                d.rank_valid_i = id < v[r];
                d.rank_id_i = id;
                d.rank_row_i = r;
                d.rank_i = rank(pattern, r, id, k, v[r]);
                if (d.rank_valid_i) {
                    oracle[r].emplace_back(d.rank_i, id);
                    if (d.rank_i >= cutoff[r]) admitted[r].emplace_back(d.rank_i, id);
                    if (oracle[r].size() == k)
                        cutoff[r] = std::min_element(oracle[r].begin(), oracle[r].end())->first;
                }
                d.eval();
                require(d.fp4_owned_o && !d.group_start_o && !d.merge_o && !d.word_valid_o,
                        "exclusive append");
                if (stop == Abort::Append && slot == 11) return clear();
                tick();
            }
            d.group_done_i = d.rank_valid_i = 0;
            d.more_i = g + 1 < groups;
            unsigned cycles = 0;
            for (unsigned r = 0; r < rows; ++r) {
                auto &row = admitted[r];
                unsigned n = row.size();
                require(n <= k + 512, "software occupancy");
                if (n <= k + (d.more_i ? 496 : 0)) continue;
                ++merges;
                cycles += 32 * ((n + 7) / 8 + 4) + 2 * n;
                std::sort(row.begin(), row.end(), std::greater<Record>());
                row.resize(k);
                cutoff[r] = row.back().first;
            }
            if (cycles || !d.more_i) {
                d.eval();
                require(!d.group_start_o && !d.merge_o, "boundary");
                tick();
            }
            for (unsigned i = 0; i < cycles; ++i) {
                d.eval();
                require(!d.group_start_o && d.merge_o && !d.word_valid_o, "merge duration");
                if ((stop == Abort::Split && i == 45) ||
                    (stop == Abort::Compact && i + 17 == cycles)) return clear();
                tick();
            }
        }

        // One issue edge before the first synchronous export response.
        d.eval();
        require(!d.merge_o && !d.word_valid_o, "first export read");
        tick();
        for (unsigned r = 0; r < rows; ++r) {
            auto &all = oracle[r];
            std::sort(all.begin(), all.end(), std::greater<Record>());
            std::vector<uint32_t> expected;
            for (unsigned j = 0; j < std::min(k, v[r]); ++j) expected.push_back(all[j].second);
            std::sort(expected.begin(), expected.end());
            expected.resize(k, 0xffffffffu);
            for (unsigned j = 0; j < k; ++j) {
                unsigned stalls = j % 16 == 15 ? 1 + random() % 5 : random() % 2;
                for (unsigned s = 0; s <= stalls; ++s) {
                    d.word_ready_i = s == stalls;
                    d.eval();
                    require(d.word_valid_o && !d.merge_o && !d.group_start_o, "export stall");
                    require(d.word_o == expected[j], "stable sorted ID or padding");
                    require(d.word_last_o == (r + 1 == rows && j + 1 == k), "end marker");
                    if (stop == Abort::Export && j == 15) return clear();
                    tick();
                }
                ++words;
            }
        }
        d.eval();
        require(stop == Abort::None && !d.word_valid_o && !d.group_start_o, "completion");
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Check c;
    c.d.rst_n = 0;
    c.tick();
    c.d.rst_n = 1;
    for (unsigned k : {512u, 2048u}) {
        for (unsigned n : {0u, 1u, 15u, 16u, 17u, k-1, k, k+1, k+496, k+497, k+512, k+513})
            c.run(k, 2, n, n, Pattern::Ties);
        for (unsigned tail = 0; tail < 16; ++tail)
            c.run(k, 2, k + 32 + tail, k + 31 - tail, Pattern::Random);
        c.run(k, 2, k+528, k+528, Pattern::Threshold);
        for (auto p : {Pattern::PendingFits, Pattern::PendingOneOver, Pattern::PendingTwoOver})
            c.run(k, 2, k+528, k+528, p);
        // Opposite bit votes, tied scores, multiple compactions and a
        // different final partial bank for each row.
        c.run(k, 2, k+1051, k+1054, Pattern::BitWalk);
        c.run(k, 2, k+513, 0, Pattern::Descend);
        c.run(k, 2, 0, k+2049, Pattern::Ascend);
        c.run(k, 2, 16383, 7312, Pattern::SparseTies);
        c.run(k, 2, 19342, 16383, Pattern::Random);
        c.run(k, 1, k == 512 ? 131072 : 524288, 0, Pattern::MaxId);
        for (Abort when : {Abort::Append, Abort::Split, Abort::Compact, Abort::Export}) {
            c.run(k, 2, k+512, k+512, Pattern::Ties, when);
            c.run(k, 1, k+11, 0, Pattern::Random);
        }
    }
    std::printf("PASS selector cases=%llu merges=%llu words=%llu cycles=%llu\n",
                (unsigned long long)c.cases, (unsigned long long)c.merges,
                (unsigned long long)c.words, (unsigned long long)c.edge);
}

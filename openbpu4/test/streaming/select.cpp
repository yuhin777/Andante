// Differential check of the iterative shared heap and ordered release.
// An STL min-heap predicts admission only. A separate full sort checks IDs.
#include "Vtb_select.h"
#include "sift.h"
#include "verilated.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <numeric>
#include <queue>
#include <random>
#include <utility>
#include <vector>

using Heap = std::priority_queue<Record, std::vector<Record>, std::greater<Record>>;
enum class Pattern { Ties, Increasing, Decreasing, Mixed, Wide, QueuedReject, RootPair, RootReject, ChildPair };
enum class Abort { None, Clearing, Queued, Update, Commit, Settle, Reuse, Count, Scatter, Prime, Handoff, Send, HighId };

struct Dispatch {
    unsigned edge, row, id, clocks;
    uint32_t rank;
    bool accepted;
};

// Predict every enabled physical access. In particular, reading both IDs
// of a source pair separately would preserve the output but fail this test.
struct Ports {
    unsigned reads = 0, writes = 0;
    std::array<unsigned, 2> addr{};
    void read(unsigned bank, unsigned index) {
        reads |= 1u << bank;
        addr[bank] = index;
    }
    void write(unsigned bank, unsigned index, unsigned halves) {
        writes |= halves << (2 * bank);
        addr[bank] = index;
    }
};

struct Test {
    Vtb_select dut;
    std::mt19937 rng{0xa1955u};
    unsigned tile = 0, edge = 0, pushes = 0, rejects = 0, sends = 0, immediate = 0;
    unsigned bypassed = 0, stalls = 0;

    void check(bool ok, const char *what) const {
        if (!ok) {
            std::fprintf(stderr, "FAIL tile %u edge %u %s\n", tile, edge, what);
            std::exit(1);
        }
    }

    void check_ports(const Ports &ports) const {
        check(dut.bank_reads == ports.reads, "SRAM read enables");
        check(dut.bank_writes == ports.writes, "SRAM half writes");
        for (unsigned b = 0; b < 2; ++b)
            if ((ports.reads & (1u << b)) || (ports.writes & (3u << (2 * b))))
                check(((dut.bank_addr >> (10 * b)) & 1023) == ports.addr[b], "SRAM address");
    }

    // Index by clocks since the row command, excluding the first valid
    // word. A stable sort of source positions gives exact scatter targets
    // independently of the hardware histograms and read-modify-writes.
    std::vector<Ports> publication(const std::vector<Record> &tree,
                                   const std::vector<unsigned> &expected,
                                   unsigned row, unsigned sort_mask, unsigned passes) const {
        if (!passes) return std::vector<Ports>(1);
        const unsigned k = tree.size();
        std::vector<Ports> plan((2 * passes + 1) * k + 32 * passes + 3);
        for (unsigned b = row; b < 2; ++b) {
            if (!(sort_mask & (1u << b))) continue;
            for (unsigned i = 0; i < k / 2; ++i) {
                plan[1 + 2 * i].read(b, i);
                if (!row || !(sort_mask & 1)) plan[2 + 2 * i].write(b, i, 1u << b);
            }
        }
        std::vector<unsigned> ids, positions(k), next(k);
        for (auto item : tree) ids.push_back(item.second);
        for (unsigned p = 0; p < passes; ++p) {
            const unsigned src = row ^ (p & 1), dst = src ^ 1;
            const unsigned prime = k + 33 + p * (2 * k + 32);
            plan[prime].read(src, 0);
            std::iota(positions.begin(), positions.end(), 0);
            auto digit = [&](unsigned i) { return (ids[i] >> (5 * p)) & 31; };
            std::stable_sort(positions.begin(), positions.end(),
                             [&](unsigned i, unsigned j) { return digit(i) < digit(j); });
            for (unsigned dest = 0; dest < k; ++dest) {
                const unsigned i = positions[dest], fetch = prime + 1 + 2 * i;
                plan[fetch].read(dst, dest / 2);
                plan[fetch + 1].write(dst, dest / 2, 1u << row);
                if ((i & 1) && i + 1 < k) plan[fetch + 1].read(src, (i + 1) / 2);
                next[dest] = ids[i];
            }
            ids.swap(next);
        }
        check(ids == expected, "heap and stable passes vs full sort");
        plan.back().read(row ^ (passes & 1), 0);
        return plan;
    }

    void rise() {
        dut.clk = 1;
        dut.eval();
        dut.clk = 0;
        ++edge;
    }

    uint32_t rank(Pattern p, unsigned row, unsigned id, unsigned k) {
        // For V=2^20, select every 512th ID in row 0. All 32 final
        // buckets occur and each low ID has a partner differing in bit 19.
        if (p == Pattern::Wide && !row) return id % 512 ? 0x7ffffffeu : 0x80000000u;
        if (p == Pattern::Ties || p == Pattern::Wide) return 0x80000000u;
        if (p == Pattern::Increasing) return 0x00800000u + id;
        if (p == Pattern::Decreasing) return 0xff7fffffu - id;
        if (p == Pattern::RootPair || p == Pattern::RootReject || p == Pattern::ChildPair) {
            // The smallest three scores after fill are base + {0,4,8}.
            // Reject until the last pair so the drain exposes both updates.
            constexpr uint32_t base = 0x80000000u;
            if (id < k) return base + 4 * id;
            if (id < k + 14) return base - 2;
            if (p == Pattern::ChildPair) return base + 5 + (id & 1);
            if (p == Pattern::RootReject) return base + 2 - (id & 1);
            return base + 1 + (id & 1);
        }
        // Exercise both parities of rank bit 0 and repeated ranks.
        static constexpr uint32_t bins[] = {
            0x00800000u, 0x7ffffffeu, 0x80000000u, 0x80000001u,
            0x90000801u, 0xaab00000u, 0xb1230001u, 0xff7fffffu
        };
        return bins[rng() % 8];
    }

    void run(unsigned k, unsigned rows, unsigned a, unsigned b, Pattern pattern,
             unsigned spacing, unsigned tail, Abort abort = Abort::None) {
        ++tile;
        edge = 0;
        const unsigned sort_mask = (a > k) | ((b > k) << 1);
        const unsigned clear_end = sort_mask ? k / 2 : 0;
        dut.bounds_i = uint64_t(a) | (uint64_t(b) << 21);
        const unsigned first = clear_end + 1 + tile % 2;
        const unsigned levels = k == 512 ? 9 : 11;
        const unsigned max_service = 2 * levels + 2;
        const bool stress = pattern == Pattern::QueuedReject;
        const unsigned slots = 16 * ((std::max(a, b) + 15) / 16);
        const unsigned singleton = first + k * spacing;
        // Deliberately leave gaps for absent phases here. The engine
        // scoreboard also checks the compacted single-row cadence.
        const unsigned finish = stress ? singleton + 4 :
            (slots ? first + (slots - 1) * spacing + 1 : 0) + tail;
        const std::array<unsigned, 2> limit{a, b};
        std::array<Heap, 2> heap;
        std::vector<std::vector<Record>> tree(rows, std::vector<Record>(k));
        std::array<std::vector<Record>, 2> records;
        std::deque<Dispatch> queue;
        std::vector<unsigned> expected;
        unsigned next_pop = clear_end + 1, last_write = clear_end, last_pop = 0;
        unsigned ready = clear_end + 1;
        unsigned offer = first, slot = 0, odd = 0;
        unsigned order = UINT32_MAX, send = UINT32_MAX, output_row = 0, word = 0;
        std::vector<Ports> plan;
        unsigned passes = 0, held = 0;
        bool pushed = false, last_sent = false;

        for (; edge < finish + 100000; rise()) {
            dut.start_i = edge == 0;
            // Only K and row count are sampled at start. Bounds remain live.
            dut.k2048_i = edge ? k != 2048 : k == 2048;
            dut.two_rows_i = edge ? rows != 2 : rows == 2;
            const unsigned row = slot % 2;
            const unsigned token = (slot & ~1u) + odd;
            dut.rank_valid_i = edge == offer && edge <= finish && token < limit[row];
            const bool queued = pushed || queue.size() == 2;
            const bool present = queue.size() > unsigned(queued);
            pushed = dut.rank_valid_i && limit[row] > k;
            if (dut.rank_valid_i) {
                // The stress tile ends with a rejected first member of
                // an adjacent pair followed by a winning tie.
                const bool loser = stress && row && token == k;
                const uint32_t value = stress ? (loser ? 0x7ffffffeu : 0x80000000u)
                                              : rank(pattern, row, token, k);
                dut.rank_row_i = row;
                dut.rank_id_i = token;
                dut.rank_i = value;
                records[row].emplace_back(value, token);
                if (!pushed) ++bypassed;
            }
            if (pushed) {
                check(queue.size() < 2, "FIFO capacity including a pop on this edge");
                const unsigned pop = std::max(edge + 2, next_pop);
                const Record record = records[row].back();
                const bool accept = heap[row].size() < k || record > heap[row].top();
                check(accept == (record > tree[row][0]), "tree and priority queue admission");
                const unsigned clocks = accept ? sift(tree[row], record) : 1;
                if (accept) {
                    if (heap[row].size() == k) heap[row].pop();
                    heap[row].push(record);
                    last_write = pop + clocks - 1;
                } else ++rejects;
                next_pop = pop + clocks;
                check(clocks <= max_service, "worst-case service bound");
                if (pattern == Pattern::Ties || pattern == Pattern::Increasing ||
                    (pattern == Pattern::Wide && row))
                    check(clocks == max_service, "continuous full descent");
                if (stress && row && token >= k) {
                    check(accept == (token != k) && pop == singleton + 2 + max_service + token - k,
                          "delayed reject and queued successor");
                    if (accept) check(queue.size() == 1, "successor actually queued");
                }
                last_pop = pop;
                queue.push_back({pop, row, token, clocks, record.first, accept});
                ++pushes;
            }
            if (edge == offer) {
                // Alternate row pairs even for a masked or omitted row.
                // Only the FIFO stress accelerates the final pair to p+3,p+4.
                if (odd) ++slot;
                odd ^= 1;
                offer = stress && slot == k + 1 ? singleton + 3 + odd : first + slot * spacing + odd;
            }
            dut.finish_i = edge == finish;
            if (dut.finish_i) {
                check(records[0].size() == a && records[1].size() == b, "masked scorer slots");
                order = std::max({finish, last_write, last_pop}) + 2;
                if (pattern == Pattern::RootPair) check(order == finish + 8, "two root updates");
                if (pattern == Pattern::RootReject) check(order == finish + 6, "new root rejects");
                if (pattern == Pattern::ChildPair) check(order == finish + 12, "two slot 1 updates");
            }
            const bool end_row = word + 1 == k;
            const bool final = output_row + 1 == rows && end_row;
            // Stall both parities, line boundaries, padding and the final word.
            const bool block = word < 2 || word == 31 || word == limit[output_row] || end_row ||
                               (pattern == Pattern::Wide && (word + 1 == k / 2 || word == k / 2));
            dut.word_ready_i = pattern == Pattern::Increasing ||
                               (edge == send && (!block || held >= 2) && rng() % 4 != 0);
            dut.eval();

            check(bool(dut.clearing_o) == (edge && edge <= clear_end), "parallel clear");
            check(bool(dut.available) == (edge >= ready), "first legal reuse edge");
            check(bool(dut.queued) == queued && bool(dut.present) == present, "FIFO occupancy");
            const bool pop = !queue.empty() && queue.front().edge == edge;
            check(bool(dut.pop) == pop, "iterative service and FIFO latency");
            check(bool(dut.accepted) == (pop && queue.front().accepted), "admission");
            if (pop) {
                ready = edge + queue.front().clocks;
                check(dut.pop_id == queue.front().id && dut.pop_row == queue.front().row &&
                      dut.pop_rank == queue.front().rank, "score FIFO payload and ordering");
                if (!dut.accepted && queue.size() == 2) {
                    check(queue.back().edge == edge + 1, "one-edge reject");
                    ++immediate;
                }
                queue.pop_front();
            }
            check(bool(dut.order_start) == (edge == order), "drain and handoff");
            if (edge == order) {
                check(queue.empty() && dut.order_row == output_row, "sort owner");
                auto &all = records[output_row];
                std::sort(all.begin(), all.end(), std::greater<Record>());
                const unsigned live = std::min(k, unsigned(all.size()));
                expected.clear();
                for (unsigned j = 0; j < live; ++j) expected.push_back(all[j].second);
                std::sort(expected.begin(), expected.end());
                expected.resize(k, UINT32_MAX);
                const unsigned v = limit[output_row];
                if (pattern == Pattern::Wide)
                    for (unsigned j = 0; j < k; ++j)
                        check(expected[j] == (output_row ? v - k + j : 512 * j), "wide row oracle");
                passes = v <= k ? 0 : v <= 1024 ? 2 : v <= 32768 ? 3 : 4;
                plan = publication(tree[output_row], expected, output_row, sort_mask, passes);
                send = edge + plan.size();
            }
            if (edge >= order) {
                const unsigned age = edge - order;
                Ports ports = age < plan.size() ? plan[age] : Ports{};
                if (passes && edge == send && dut.word_ready_i && (word & 1) && !end_row)
                    ports.read(output_row ^ (passes & 1), (word + 1) / 2);
                check(dut.order_reads == ports.reads, "publication read schedule");
                check_ports(ports);
            } else {
                check(!dut.order_reads, "early order read");
                if (edge && edge <= clear_end) {
                    Ports clear;
                    for (unsigned bank = 0; bank < 2; ++bank)
                        if (sort_mask & (1u << bank)) clear.write(bank, edge - 1, 3);
                    check_ports(clear);
                } else {
                    const unsigned enabled = (sort_mask & 1 ? 3 : 0) | (sort_mask & 2 ? 12 : 0);
                    check(!(dut.bank_reads & ~sort_mask) && !(dut.bank_writes & ~enabled),
                          "heap traffic on bypassed row");
                }
            }
            check(bool(dut.word_valid_o) == (edge == send), "output cadence");
            check(bool(dut.word_last_o) == (edge == send && final), "final marker");
            if (edge == send)
                check(dut.word_o == expected.at(word), "stable sorted ID or padding");

            const bool cancel = (abort == Abort::Clearing && edge == 29) ||
                                (abort == Abort::Queued && edge == first + 1) ||
                                (abort == Abort::Update && edge == first + 7) ||
                                (abort == Abort::Commit && edge == first + 2 + max_service - 1) ||
                                (abort == Abort::Settle && edge == finish + 3) ||
                                (abort == Abort::Reuse && edge == finish + 4) ||
                                (abort == Abort::Count && edge == order + k && order != UINT32_MAX) ||
                                (abort == Abort::Scatter && edge == order + k + 37 && order != UINT32_MAX) ||
                                (abort == Abort::Prime && edge + 1 == send) ||
                                (abort == Abort::Handoff && output_row == 1 && edge + 1 == order) ||
                                (abort == Abort::Send && edge == send && final && held == 1) ||
                                (abort == Abort::HighId && pop && dut.pop_id == (1u << 19));
            if (cancel) {
                if (abort == Abort::Reuse || abort == Abort::HighId)
                    check(dut.accepted, "queued winner ready before cancel");
                dut.clear_i = 1;
                dut.eval();
                check(!dut.pop && !dut.accepted, "cancel suppresses dispatch");
                rise();
                dut.clear_i = 0;
                return;
            }
            if (edge == send) {
                ++send;
                if (!dut.word_ready_i) {
                    ++held;
                    ++stalls;
                } else {
                    held = 0;
                    ++sends;
                    if (++word == k) {
                        if (++output_row == rows) last_sent = true;
                        else {
                            word = 0;
                            order = edge + 2;
                            send = UINT32_MAX;
                        }
                    }
                }
            }
            if (last_sent) {
                check(abort == Abort::None, "missed cancellation");
                rise();
                return;
            }
        }
        check(false, "timeout");
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Test test;
    test.dut.rst_n = 0;
    test.dut.clear_i = 0;
    test.dut.start_i = 0;
    test.dut.rank_valid_i = 0;
    test.dut.finish_i = 0;
    test.dut.eval();
    test.rise();
    test.dut.rst_n = 1;
    for (unsigned k : {512u, 2048u}) {
        // No idle cycle between cancellation, retirement and the next tile.
        for (auto when : {Abort::Clearing, Abort::Queued, Abort::Update, Abort::Commit,
                          Abort::Count, Abort::Scatter, Abort::Prime, Abort::Handoff, Abort::Send})
            test.run(k, 2, k + 39, k + 31, Pattern::Mixed, 64, 0, when);
        test.run(k, 2, 3, 1, Pattern::Ties, 64, 0, Abort::Send);
        test.run(k, 1, 0, 0, Pattern::Mixed, 64, 0);
        test.run(k, 2, 0, 1, Pattern::Ties, 64, 8);
        test.run(k, 2, 0, 0, Pattern::Mixed, 64, 17);
        test.run(k, 1, k - 1, 0, Pattern::Mixed, 64, 0);
        test.run(k, 2, k, k - 1, Pattern::Increasing, 64, 0);
        test.run(k, 2, k, k + 1, Pattern::Ties, 128, 0);
        test.run(k, 2, k + 1, k, Pattern::Decreasing, 64, 0);
        // Exercise pass thresholds on both sides, with the highest valid
        // ID selected, including odd-pass results followed by another row.
        test.run(k, 2, 1023, 1024, Pattern::Ties, 64, 0);
        test.run(k, 2, 1025, 1024, Pattern::Increasing, 64, 0);
        test.run(k, 2, 32767, 32768, Pattern::Mixed, 64, 0);
        test.run(k, 2, 32768, 32769, Pattern::Ties, 64, 0);
        test.run(k, 2, 2 * k, 2 * k, Pattern::Increasing, 64, 0);
        test.run(k, 2, 2 * k, 2 * k, Pattern::Decreasing, 64, 0);
        test.run(k, 2, k + 1, k + 2, Pattern::QueuedReject, 64, 0);
        // Cancel on the first root write of the last pair and on its next pop.
        for (auto when : {Abort::Settle, Abort::Reuse})
            test.run(k, 2, 0, k + 16, Pattern::RootPair, 64, 0, when);
        for (auto p : {Pattern::RootPair, Pattern::RootReject, Pattern::ChildPair})
            test.run(k, 2, 0, k + 16, p, 64, 0);
        test.run(k, 2, 40001, 39999, Pattern::Mixed, 64, 64);
        test.run(k, 1, k == 512 ? 131072 : 524288, 0, Pattern::Ties, 64, 0);
    }
    test.run(512, 2, 13, 32, Pattern::Mixed, 64, 0);
    test.run(512, 2, 262144, 262143, Pattern::Ties, 64, 0);
    // The V=524288 case above ends at 0x7ffff. Cross that
    // boundary by one on either side and hold the final ID under stall.
    test.run(2048, 2, 524287, 524289, Pattern::Ties, 64, 0);
    // A masked second row makes spacing 32 one live pair every 64 clocks.
    test.run(2048, 1, 524289, 0, Pattern::Ties, 32, 0, Abort::HighId);
    test.run(2048, 2, 1048576, 1048576, Pattern::Wide, 64, 0);
    test.check(test.immediate > 0, "no immediate successor after a rejection");
    test.check(test.bypassed && test.stalls, "missing bypass or backpressure");
    std::printf("PASS shared heap tiles=%u pushes=%u bypassed=%u rejects=%u immediate=%u words=%u stalls=%u\n",
                test.tile, test.pushes, test.bypassed, test.rejects, test.immediate, test.sends, test.stalls);
}

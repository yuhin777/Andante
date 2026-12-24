// Differential check of the iterative shared heap and ordered release.
// An STL min-heap predicts admission only. A separate full sort checks IDs.
#include "Vtb_select.h"
#include "verilated.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <queue>
#include <random>
#include <utility>
#include <vector>

using Record = std::pair<uint32_t, unsigned>;
using Heap = std::priority_queue<Record, std::vector<Record>, std::greater<Record>>;
enum class Pattern { Ties, Increasing, Decreasing, Mixed, QueuedReject, RootPair, RootReject, ChildPair };
enum class Abort { None, Clearing, Queued, Update, Commit, Settle, Reuse, Count, Scatter, Handoff, Send };

struct Dispatch {
    unsigned edge, row, id, clocks;
    bool accepted;
};

// Predict service from the path in the cleared, fixed-size tree. The STL
// queue independently decides admission, including while the tree fills.
unsigned sift(std::vector<Record> &slots, Record item) {
    unsigned hole = 0, clocks = 1;
    for (unsigned child = 1; child < slots.size(); child = 2 * hole) {
        clocks += 2;
        if (child != 1 && slots[child + 1] < slots[child]) ++child;
        if (item <= slots[child]) {
            slots[hole] = item;
            return clocks;
        }
        slots[hole] = slots[child];
        hole = child;
    }
    slots[hole] = item;
    return clocks + 1;
}

struct Test {
    Vtb_select dut;
    std::mt19937 rng{0xa1955u};
    unsigned tile = 0, edge = 0, pushes = 0, rejects = 0, sends = 0, immediate = 0;

    void check(bool ok, const char *what) const {
        if (!ok) {
            std::fprintf(stderr, "FAIL tile %u edge %u %s\n", tile, edge, what);
            std::exit(1);
        }
    }

    void rise() {
        dut.clk = 1;
        dut.eval();
        dut.clk = 0;
        ++edge;
    }

    uint32_t rank(Pattern p, unsigned id, unsigned k) {
        if (p == Pattern::Ties) return 0x80000000u;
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
        const unsigned clear_end = k / 2;
        const unsigned first = clear_end + 1 + tile % 2;
        const unsigned levels = k == 512 ? 9 : 11;
        const unsigned max_service = 2 * levels + 2;
        const bool stress = pattern == Pattern::QueuedReject;
        const unsigned slots = 16 * ((std::max(a, b) + 15) / 16);
        const unsigned singleton = first + k * spacing;
        // The real scorer includes every masked slot up to the group end.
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
        bool holding = false, last_sent = false;

        for (; edge < finish + 100000; rise()) {
            dut.start_i = edge == 0;
            // Perturb both shape pins immediately after descriptor acceptance.
            dut.k2048_i = edge ? k != 2048 : k == 2048;
            dut.two_rows_i = edge ? rows != 2 : rows == 2;
            const unsigned row = slot % 2;
            const unsigned token = (slot & ~1u) + odd;
            dut.rank_valid_i = edge == offer && edge <= finish && token < limit[row];
            if (dut.rank_valid_i) {
                // The stress tile ends with a rejected first member of
                // an adjacent pair followed by a winning tie.
                const bool loser = stress && row && token == k;
                const uint32_t value = stress ? (loser ? 0x7ffffffeu : 0x80000000u)
                                              : rank(pattern, token, k);
                dut.rank_row_i = row;
                dut.rank_id_i = token;
                dut.rank_i = value;
                check(queue.size() < 2, "FIFO capacity including a pop on this edge");
                const unsigned pop = std::max(edge + 2, next_pop);
                const Record record{value, token};
                records[row].push_back(record);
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
                if (pattern == Pattern::Ties || pattern == Pattern::Increasing)
                    check(clocks == max_service, "continuous full descent");
                if (stress && row && token >= k) {
                    check(accept != loser && pop == singleton + 2 + max_service + token - k,
                          "delayed reject and queued successor");
                    if (!loser) check(queue.size() == 1, "successor actually queued");
                }
                last_pop = pop;
                queue.push_back({pop, row, token, clocks, accept});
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
            dut.word_ready_i = pattern == Pattern::Increasing ||
                               (rng() % 4 != 0 && (!end_row || holding));
            dut.eval();

            check(bool(dut.clearing_o) == (edge && edge <= clear_end), "parallel clear");
            check(bool(dut.available) == (edge >= ready), "first legal reuse edge");
            const bool pop = !queue.empty() && queue.front().edge == edge;
            check(bool(dut.pop) == pop, "iterative service and FIFO latency");
            check(bool(dut.accepted) == (pop && queue.front().accepted), "admission");
            if (pop) {
                ready = edge + queue.front().clocks;
                check(dut.pop_id == queue.front().id && dut.pop_row == queue.front().row,
                      "score FIFO ordering");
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
                send = edge + (live ? 3 * k + 6 * live + 130 : k + 2) + 1;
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
                                (abort == Abort::Scatter && edge == order + k + 39 && order != UINT32_MAX) ||
                                (abort == Abort::Handoff && output_row == 1 && edge + 1 == order) ||
                                (abort == Abort::Send && edge == send && final);
            if (cancel) {
                if (abort == Abort::Reuse) check(dut.accepted, "queued winner ready before cancel");
                dut.clear_i = 1;
                dut.eval();
                check(!dut.pop && !dut.accepted, "cancel suppresses dispatch");
                rise();
                dut.clear_i = 0;
                return;
            }
            if (edge == send) {
                holding = !dut.word_ready_i;
                if (holding) ++send;
                else {
                    ++sends;
                    if (++word == k) {
                        if (++output_row == rows) last_sent = true;
                        else {
                            word = 0;
                            order = edge + 2;
                            send = UINT32_MAX;
                        }
                    } else send = edge + 2;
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
                          Abort::Count, Abort::Scatter, Abort::Handoff, Abort::Send})
            test.run(k, 2, 39, 31, Pattern::Mixed, 64, 0, when);
        test.run(k, 1, 0, 0, Pattern::Mixed, 64, 0);
        test.run(k, 2, 0, 1, Pattern::Ties, 64, 8);
        test.run(k, 2, 0, 0, Pattern::Mixed, 64, 17);
        test.run(k, 1, k - 1, 0, Pattern::Mixed, 64, 0);
        test.run(k, 2, k, k + 1, Pattern::Ties, 128, 0);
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
    test.check(test.immediate > 0, "no immediate successor after a rejection");
    std::printf("PASS shared heap tiles=%u offers=%u rejects=%u immediate=%u words=%u\n",
                test.tile, test.pushes, test.rejects, test.immediate, test.sends);
}

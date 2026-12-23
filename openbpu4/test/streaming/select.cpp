// Differential check of the shared replace-min pipeline and ordered release.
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
enum class Pattern { Ties, Increasing, Decreasing, Mixed };
enum class Abort { None, Clearing, Queued, Update, Count, Scatter, Send };

struct Dispatch {
    unsigned edge, row, id;
    bool accepted;
};

struct Test {
    Vtb_select dut;
    std::mt19937 rng{0xa1955u};
    unsigned tile = 0, edge = 0, pushes = 0, rejects = 0, sends = 0;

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

    uint32_t rank(Pattern p, unsigned id) {
        if (p == Pattern::Ties) return 0x80000000u;
        if (p == Pattern::Increasing) return 0x00800000u + id;
        if (p == Pattern::Decreasing) return 0xff7fffffu - id;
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
        std::array<unsigned, 2> limit{a, b}, id{}, reuse{};
        std::array<Heap, 2> heap;
        std::array<std::vector<Record>, 2> records;
        std::deque<Dispatch> queue;
        std::vector<unsigned> expected;
        unsigned next_pop = clear_end + 1, busy_through = clear_end;
        unsigned offer = first, row = a ? 0 : 1;
        unsigned finish = a || b ? UINT32_MAX : tail;
        unsigned order = UINT32_MAX, send = UINT32_MAX, output_row = 0, word = 0;
        bool holding = false, last_sent = false;

        for (; edge < first + (a + b + 1) * spacing + 100000; rise()) {
            dut.start_i = edge == 0;
            // Perturb both shape pins immediately after descriptor acceptance.
            dut.k2048_i = edge ? k != 2048 : k == 2048;
            dut.two_rows_i = edge ? rows != 2 : rows == 2;
            dut.rank_valid_i = edge == offer && id[row] < limit[row];
            if (dut.rank_valid_i) {
                const unsigned token = id[row]++;
                const uint32_t value = rank(pattern, token);
                dut.rank_row_i = row;
                dut.rank_id_i = token;
                dut.rank_i = value;
                // Offset zero is the first clear edge, one after start.
                unsigned pop = std::max({edge + 2, next_pop, reuse[row]}) | 1u;
                next_pop = pop + 2;
                const Record record{value, token};
                records[row].push_back(record);
                const bool accept = heap[row].size() < k || record > heap[row].top();
                if (accept) {
                    if (heap[row].size() == k) heap[row].pop();
                    heap[row].push(record);
                    reuse[row] = pop + 4;
                    busy_through = pop + 2 * levels;
                } else ++rejects;
                queue.push_back({pop, row, token, accept});
                ++pushes;
                if (id == limit) {
                    finish = edge + tail;
                } else if (spacing == 2) {
                    // Issue alternating rows at the heap's maximum legal
                    // rate, with a different owner on every issue edge.
                    row = 1 - row;
                    offer += 2;
                } else if ((token & 1) == 0 && id[row] < limit[row]) {
                    offer = edge + 1;
                } else {
                    offer = edge + spacing - (token & 1);
                    if (id[1 - row] < limit[1 - row]) row = 1 - row;
                }
            }
            dut.finish_i = edge == finish;
            if (dut.finish_i)
                order = std::max({finish, busy_through, next_pop - 2}) + 2;
            const bool final = output_row + 1 == rows && word + 1 == k;
            dut.word_ready_i = rng() % 4 != 0 && !(final && !holding);
            dut.eval();

            check(bool(dut.clearing_o) == (edge && edge <= clear_end), "parallel clear");
            const bool pop = !queue.empty() && queue.front().edge == edge;
            check(bool(dut.pop) == pop, "issue phase and row guard");
            check(bool(dut.accepted) == (pop && queue.front().accepted), "admission");
            if (pop) {
                check(dut.pop_id == queue.front().id && dut.pop_row == queue.front().row,
                      "score FIFO ordering");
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
                                (abort == Abort::Count && edge == order + k && order != UINT32_MAX) ||
                                (abort == Abort::Scatter && edge == order + k + 39 && order != UINT32_MAX) ||
                                (abort == Abort::Send && edge == send && final);
            if (cancel) {
                dut.clear_i = 1;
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
        for (auto when : {Abort::Clearing, Abort::Queued, Abort::Update, Abort::Count,
                          Abort::Scatter, Abort::Send})
            test.run(k, 2, 39, 31, Pattern::Mixed, 8, 0, when);
        test.run(k, 1, 0, 0, Pattern::Mixed, 64, 0);
        test.run(k, 2, 0, 1, Pattern::Ties, 64, 8);
        test.run(k, 2, 0, 0, Pattern::Mixed, 64, 17);
        test.run(k, 1, k - 1, 0, Pattern::Mixed, 64, 0);
        test.run(k, 2, k, k + 1, Pattern::Ties, 128, 0);
        test.run(k, 2, 2 * k, 2 * k, Pattern::Mixed, 2, 0);
        test.run(k, 2, 2 * k + 1, 2 * k, Pattern::Decreasing, 8, 0);
        test.run(k, 2, 2 * k, k + 49, Pattern::Increasing, 8, 0);
        test.run(k, 2, 40001, 39999, Pattern::Mixed, 8, 64);
        test.run(k, 1, k == 512 ? 131072 : 524288, 0, Pattern::Ties, 8, 0);
    }
    test.run(512, 2, 13, 32, Pattern::Mixed, 64, 0);
    std::printf("PASS shared heap tiles=%u offers=%u rejects=%u words=%u\n",
                test.tile, test.pushes, test.rejects, test.sends);
}

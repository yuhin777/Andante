// Expand the model's sparse transfers to a dense pre-edge scoreboard.
// No expected edge is inferred from a DUT output.
#include "Vtb_stream.h"
#include "verilated.h"
#include <algorithm>
#include <array>
#include <iostream>
#include <string>
#include <vector>

using Line = std::array<uint32_t, 16>;
struct Edge {
    uint64_t read = 0, write = 0;
    unsigned tag = 0, response = 0, row = 0, id = 0, head = 0;
    uint32_t rank = 0, word = 0;
    bool grant = false, reply = false, store = false, retire = false;
    bool start = false, done = false, release = false, issue = false, live = false, owned = false;
    bool pop = false, accepted = false, order = false, valid = false, last = false, taken = false;
    bool cancel = false, fault = false;
    Line data{};
};

struct Test {
    Vtb_stream d;
    unsigned tile = 0, tick = 0, cycles = 0, scores = 0, stores = 0, chains = 0;
    void check(bool ok, const char *field) const {
        if (!ok) {
            std::cerr << "FAIL tile " << tile << " edge " << tick << " " << field << '\n';
            std::exit(1);
        }
    }
    void rise() {
        d.clk = 1;
        d.eval();
        d.clk = 0;
        ++cycles;
    }
    void run() {
        ++tile;
        unsigned h, k, rows, bound[2], group = 0;
        uint64_t q, key, out;
        std::cin >> h >> k >> rows >> bound[0] >> bound[1] >> q >> key >> out;
        std::vector<Edge> events;
        auto at = [&](unsigned t) -> Edge& {
            if (t >= events.size()) events.resize(t+1);
            return events[t];
        };
        unsigned stop = 0;
        while (!stop) {
            std::string op;
            unsigned t, grant, reply, tag;
            std::cin >> op >> t;
            check(bool(std::cin), "incomplete schedule");
            if (op == "read" || op == "write") {
                std::cin >> grant;
                if (op == "read") std::cin >> reply >> tag;
                uint64_t addr;
                Line data;
                std::cin >> addr;
                for (auto& word : data) std::cin >> word;
                if (op == "read") {
                    for (unsigned j=t; j<=grant; ++j) {
                        at(j).read = addr;
                        at(j).tag = tag;
                    }
                    at(grant).grant = true;
                    at(reply).reply = true;
                    at(reply).response = tag;
                    at(reply).data = data;
                } else {
                    for (unsigned j=t; j<=grant; ++j) {
                        at(j).write = addr;
                        at(j).data = data;
                    }
                    at(grant).store = true;
                }
            } else if (op == "group") {
                const unsigned done = t + 32*h + 55;
                at(t).start = true;
                at(done).done = true;
                at(t + 28*h + 7).release = true;
                for (unsigned i=t+1; i<=done; ++i) at(i).owned = true;
                for (unsigned i=0; i<32*h; ++i) {
                    const unsigned phase = i/(2*h);
                    const unsigned id = group*16 + (phase & ~1u) + ((i ^ (i>>1)) & 1);
                    at(t+2+i).issue = true;
                    at(t+2+i).live = id < bound[phase%2];
                }
                ++group;
            } else if (op == "rank") {
                unsigned pop, accepted;
                std::cin >> at(t).row >> at(t).id >> at(t).rank >> pop >> accepted;
                at(pop).pop = true;
                at(pop).accepted = accepted;
            } else if (op == "order") {
                at(t).order = true;
            } else if (op == "word") {
                unsigned word, last;
                std::cin >> grant >> word >> last;
                for (unsigned j=t; j<=grant; ++j) {
                    at(j).valid = true;
                    at(j).word = word;
                    at(j).last = last;
                }
                at(grant).taken = true;
            } else if (op == "retire" || op == "end") {
                at(t).retire = true;
                if (op == "end") stop = t;
            } else {
                check(op == "abort" || op == "fault", "unknown event");
                if (op == "fault") {
                    at(t).fault = true;
                    std::cin >> at(t).row >> at(t).id >> at(t).head;
                }
                at(t).cancel = true;
                stop = t;
            }
        }
        Line desc = {uint32_t(q), uint32_t(q>>32), uint32_t(key), uint32_t(key>>32),
                     uint32_t(out), uint32_t(out>>32), (std::max(bound[0],bound[1])+15)/16,
                     (rows<<2) | (h == 64 ? 2u : 0u) | (k == 2048), bound[0], bound[1]};
        for (tick=0; tick<=stop; ++tick) {
            const auto& e = events.at(tick);
            d.start_i = tick == 0;
            if (!tick) std::copy(desc.begin(),desc.end(),&d.desc_i[0]);
            else std::fill_n(&d.desc_i[0],16,0xccccccccu);
            d.clear_i = e.cancel;
            d.rd_ready_i = e.grant;
            d.rsp_valid_i = e.reply;
            d.rsp_tag = e.response;
            if (e.reply) std::copy(e.data.begin(),e.data.end(),&d.rsp_data[0]);
            d.wr_ready_i = e.store;
            d.wr_retire_i = e.retire;
            d.eval();
            check(d.busy_o == (tick != 0) && d.owned == e.owned, "tile or FP4 ownership");
            check(d.clearing == (tick && tick <= k/2), "parallel clear");
            check(d.rd_valid_o == bool(e.read) && d.rsp_ready_o, "read timing");
            if (e.read) check(d.rd_tag == e.tag && d.rd_addr == e.read, "read payload");
            check(d.group_start == e.start && d.group_done == e.done, "group timing");
            check(d.issue == e.issue && d.live == e.live && d.release_key == e.release,
                  "issue, prefix or release");
            check(d.fault_o == e.fault, "numerical fault");
            if (e.fault)
                check(d.fault_row_o == e.row && d.fault_id_o == e.id && d.fault_head_o == e.head,
                      "fault owner");
            check(d.rank_valid == bool(e.rank), "offer edge");
            if (e.rank) {
                check(d.rank_row == e.row && d.rank_id == e.id, "rank owner");
                check(d.rank_value == e.rank, "V10 rank");
                ++scores;
            }
            // A synchronous abort suppresses even a previously scheduled pop.
            check(d.pop == (e.pop && !e.cancel) && d.accepted == (e.accepted && !e.cancel),
                  "heap dispatch");
            check(d.order_start == e.order && d.word_valid == e.valid, "sort or send timing");
            if (e.valid) check(d.word_ready == e.taken && d.word_last == e.last &&
                                d.word_data == e.word, "ordered stream");
            check(d.wr_valid_o == bool(e.write), "store timing");
            if (e.write) check(d.wr_addr_o == e.write &&
                               std::equal(e.data.begin(),e.data.end(),&d.wr_data_o[0]), "line");
            stores += e.store;
            chains += e.start && e.owned;
            rise();
        }
        d.clear_i = d.wr_retire_i = d.rsp_valid_i = 0;
        d.eval();
        check(!d.busy_o && !d.owned && !d.wr_valid_o && !d.rd_valid_o && !d.fault_o,
              "earliest reuse");
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Test test;
    test.d.rst_n = 0;
    test.rise();
    test.d.rst_n = 1;
    std::string op;
    while (std::cin >> op && op == "tile") test.run();
    test.check(op == "done" && test.chains && test.stores && test.scores, "missing cases");
    std::cout << "PASS streaming cycle comparison tiles=" << test.tile << " edges=" << test.cycles
              << " scores=" << test.scores << " chained=" << test.chains
              << " lines=" << test.stores << '\n';
}

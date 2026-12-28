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
    unsigned tag = 0, response = 0, row = 0, id = 0;
    unsigned fault_row = 0, fault_id = 0, fault_head = 0;
    unsigned query = 0, addr = 0, slice = 0;
    std::array<uint32_t, 4> query_data{};
    uint32_t rank = 0, word = 0;
    bool grant = false, reply = false, stall = false, store = false, retire = false;
    bool start = false, done = false, release = false, issue = false, live = false, owned = false;
    bool queued = false, present = false, pop = false, accepted = false;
    bool order = false, valid = false, last = false, taken = false;
    bool cancel = false, fault = false;
    Line data{};
};

struct Test {
    Vtb_stream d;
    unsigned tile = 0, tick = 0, cycles = 0, scores = 0, stores = 0, chains = 0;
    unsigned bypass = 0, pops = 0, held = 0, overlap = 0, contiguous = 0;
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
            unsigned t, grant, raw, reply, tag, unpack;
            std::cin >> op >> t;
            check(bool(std::cin), "incomplete schedule");
            if (op == "read" || op == "write") {
                std::cin >> grant;
                if (op == "read") std::cin >> raw >> reply >> tag >> unpack;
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
                    check(grant < raw && raw <= reply, "response schedule");
                    for (unsigned j=raw; j<=reply; ++j) {
                        auto& e = at(j);
                        check(!e.reply && e.stall == (j < reply), "response collision");
                        e.reply = true;
                        e.response = tag;
                        e.data = data;
                    }
                    // The previous line's final slice can be consumed on
                    // the same edge as the next response. Use the absolute
                    // line address to check the destination independently.
                    if (unpack) {
                        unsigned block = ((addr-q)/64)/18, line = ((addr-q)/64)%18;
                        unsigned row = block/(h/16), base = 64*row+16*(block%(h/16));
                        check(unpack == (line < 16 ? 4u : 16u), "unpack length");
                        for (unsigned i=0; i<unpack; ++i) {
                            auto& e = at(reply+1+i);
                            e.stall = i+1 < unpack;
                            e.query = line < 16 ? 1 : line == 16 ? 2 : 4;
                            e.addr = base + (line < 16 ? 2*(line%8)+i/2 : i);
                            e.slice = 2*(line/8)+i%2;
                            unsigned len = line < 16 ? 4 : 1;
                            std::copy_n(data.begin()+i*len, len, e.query_data.begin());
                        }
                    }
                } else {
                    for (unsigned j=t; j<=grant; ++j) {
                        at(j).write = addr;
                        at(j).data = data;
                    }
                    at(grant).store = true;
                }
            } else if (op == "group") {
                // Each nonempty row of a pair owns 2H issues. A one-key
                // tail keeps both parity slots. The first row of the last
                // active pair releases the bank after capturing high K.
                unsigned phase = t, release = 0;
                for (unsigned even=16*group; even<16*(group+1); even+=2) {
                    if (even < std::max(bound[0],bound[1])) release = phase + 7;
                    for (unsigned row=0; row<rows; ++row) {
                        if (even >= bound[row]) continue;
                        for (unsigned i=0; i<2*h; ++i) {
                            auto& e = at(phase+2+i);
                            check(!e.issue, "overlapping issue slots");
                            e.issue = true;
                            e.live = even + ((i ^ (i>>1)) & 1) < bound[row];
                        }
                        phase += 2*h;
                    }
                }
                check(release && !at(t).done, "empty or overlapping group");
                const unsigned done = phase + 55;
                at(t).start = true;
                at(done).done = true;
                at(release).release = true;
                for (unsigned i=t+1; i<=done; ++i) at(i).owned = true;
                ++group;
            } else if (op == "rank") {
                unsigned pop, accepted;
                std::cin >> at(t).row >> at(t).id >> at(t).rank >> pop >> accepted;
                check(bool(pop) == (bound[at(t).row] > k), "direct row entered heap");
                if (pop) {
                    check(pop >= t+2 && !at(pop).pop, "invalid pop schedule");
                    at(t+1).queued = true;
                    for (unsigned j=t+2; j<=pop; ++j) {
                        check(!at(j).present, "overlapping FIFO heads");
                        at(j).present = true;
                    }
                    at(pop).pop = true;
                    at(pop).accepted = accepted;
                }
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
                    // An older rank may still be visible on this edge.
                    at(t).fault = true;
                    std::cin >> at(t).fault_row >> at(t).fault_id >> at(t).fault_head;
                }
                at(t).cancel = true;
                stop = t;
            }
        }
        Line desc = {uint32_t(q), uint32_t(q>>32), uint32_t(key), uint32_t(key>>32),
                     uint32_t(out), uint32_t(out>>32), (std::max(bound[0],bound[1])+15)/16,
                     (rows<<2) | (h == 64 ? 2u : 0u) | (k == 2048), bound[0], bound[1]};
        unsigned pending = 0;
        const unsigned clear_end = std::max(bound[0],bound[1]) > k ? k/2 : 0;
        for (tick=0; tick<=stop; ++tick) {
            const auto& e = events.at(tick);
            d.start_i = tick == 0;
            if (!tick) std::copy(desc.begin(),desc.end(),&d.desc_i[0]);
            else std::fill_n(&d.desc_i[0],16,0xccccccccu);
            d.clear_i = e.cancel;
            d.rd_ready_i = e.grant;
            // The cluster masks L2 delivery on the abort edge.
            d.rsp_valid_i = e.reply && !e.cancel;
            d.rsp_tag = e.response;
            if (e.reply) std::copy(e.data.begin(),e.data.end(),&d.rsp_data[0]);
            d.wr_ready_i = e.store;
            d.wr_retire_i = e.retire;
            d.eval();
            check(d.busy_o == (tick != 0) && d.owned == e.owned, "tile or FP4 ownership");
            check(d.clearing == (tick && tick <= clear_end), "parallel clear");
            check(d.rd_valid_o == bool(e.read) && d.rsp_ready_o == !e.stall, "read timing");
            if (e.read) check(d.rd_tag == e.tag && d.rd_addr == e.read, "read payload");
            check(d.query_write == e.query, "query write timing");
            if (e.query) {
                check(d.query_addr == e.addr && (e.query != 1 || d.query_slice == e.slice),
                      "query write target");
                check(std::equal(e.query_data.begin(), e.query_data.begin()+(e.query == 1 ? 4 : 1),
                                 &d.query_data[0]), "query write data");
            }
            check(d.group_start == e.start && d.group_done == e.done, "group timing");
            check(d.issue == e.issue && d.live == e.live && d.release_key == e.release,
                  "issue, prefix or release");
            check(d.fault_o == e.fault, "numerical fault");
            if (e.fault)
                check(d.fault_row_o == e.fault_row && d.fault_id_o == e.fault_id &&
                      d.fault_head_o == e.fault_head,
                      "fault owner");
            check(d.rank_valid == bool(e.rank), "offer edge");
            if (e.rank) {
                check(d.rank_row == e.row && d.rank_id == e.id, "rank owner");
                check(d.rank_value == e.rank, "SM120 rank");
                ++scores;
                bypass += bound[e.row] <= k;
            }
            check(d.queued == e.queued && d.present == e.present, "rank FIFO");
            // A synchronous abort suppresses even a previously scheduled pop.
            check(d.pop == (e.pop && !e.cancel) && d.accepted == (e.accepted && !e.cancel),
                  "heap dispatch");
            check(d.order_start == e.order && d.word_valid == e.valid, "sort or send timing");
            if (e.valid) check(d.word_ready == e.taken && d.word_last == e.last &&
                                d.word_data == e.word, "ordered stream");
            check(d.wr_valid_o == bool(e.write), "store timing");
            if (e.write) check(d.wr_addr_o == e.write &&
                               std::equal(e.data.begin(),e.data.end(),&d.wr_data_o[0]), "line");
            check(d.pending_writes == pending && (!e.retire || pending), "B accounting");
            pending += unsigned(e.store);
            pending -= unsigned(e.retire);
            pops += e.pop && !e.cancel;
            held += d.rsp_valid_i && e.stall;
            overlap += d.rsp_valid_i && !e.stall && e.query;
            contiguous += tick && e.taken && events[tick-1].taken;
            stores += e.store;
            chains += e.start && e.owned;
            rise();
        }
        d.clear_i = d.wr_retire_i = d.rsp_valid_i = 0;
        d.eval();
        check(!d.busy_o && !d.owned && !d.wr_valid_o && !d.rd_valid_o && !d.fault_o &&
              !d.pending_writes && !d.queued && !d.present && !d.word_valid && !d.clearing,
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
    if (op == "coverage") {
        test.check(test.chains && test.stores && test.bypass && test.pops && test.held &&
                   test.overlap && test.contiguous, "missing cases");
        std::cin >> op;
    }
    test.check(op == "done" && test.tile, "incomplete run");
    std::cout << "PASS streaming cycle comparison tiles=" << test.tile << " edges=" << test.cycles
              << " scores=" << test.scores << " chained=" << test.chains
              << " direct=" << test.bypass << " pops=" << test.pops << " held=" << test.held
              << " Q_handoffs=" << test.overlap << " lines=" << test.stores << '\n';
}

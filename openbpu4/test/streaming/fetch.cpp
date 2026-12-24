// Independent line/credit model for the streaming L2 client. All checks
// sample the offer before the edge that consumes a request or reply.
#include "Vopenbpu4_stream_fetch.h"
#include "verilated.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

enum class Mode { Directed, Random, Abort, Reset, CancelQuery, CancelTail };

struct Request {
    unsigned line = 0;
    uint64_t due = 0;
};

struct Check {
    Vopenbpu4_stream_fetch d;
    std::mt19937 rng{0x52f1a8};
    uint64_t edge = 0;
    unsigned cases = 0, reads = 0, releases = 0;
    void require(bool ok, const char *what) const {
        if (ok) return;
        std::fprintf(stderr, "FAIL fetch case %u edge %llu %s\n",
                     cases, (unsigned long long)edge, what);
        std::exit(1);
    }
    void rise() {
        d.clk = 1;
        d.eval();
        d.clk = 0;
        ++edge;
    }
    uint32_t word(unsigned line, unsigned i) const {
        return (cases << 24) ^ (line << 4) ^ i ^ 0xdeadbeefu;
    }
    void reply(unsigned tag, unsigned line) {
        // idx_l2_rd_rsp_t is {tag[2:0], data[511:0], err=0}.
        uint32_t carry = 0;
        for (unsigned i = 0; i < 16; ++i) {
            const auto value = word(line, i);
            d.rsp_i[i] = (value << 1) | carry;
            carry = value >> 31;
        }
        d.rsp_i[16] = carry | (tag << 1);
    }
    void run(unsigned groups, Mode mode) {
        ++cases;
        const bool random = mode == Mode::Random;
        const bool directed = mode == Mode::Directed;
        const bool tail_cancel = mode == Mode::CancelTail;
        const bool cancel = mode == Mode::Abort || mode == Mode::Reset || tail_cancel;
        const bool max_tile = groups == 65536 && !cancel;
        constexpr uint64_t q = 0x4000002, k = 0x5000001;
        // H32 row 1 only, or H64 with both rows.
        const unsigned q_lines = directed ? 144 : 36;
        const unsigned q_skip = directed ? 0 : 36;
        d.q_live_i = directed ? 3 : 2;
        d.q_base_i = q;
        d.k_base_i = k;
        d.h64_i = directed;
        d.group_i = d.groups_i = 0;
        d.clear_i = d.rsp_valid_i = d.key_rd_i = d.release_i = 0;
        d.start_i = 1;
        d.eval();
        require(!d.slot_ready_o && !d.rd_valid_o, "retained state on restart");
        rise();
        d.start_i = 0;
        d.groups_i = groups;
        require(d.groups_i == groups, "truncated group count");

        std::array<Request, 4> requests{};
        std::vector<unsigned> returned(groups);
        unsigned issued = 0, consumed = 0, step = 0;
        unsigned held = 4, last_read = 0, unpack_line = 0;
        unsigned final_tag = 4, issue_stalls = 0, release_stalls = 0;
        const unsigned total = q_lines + 17 * groups;
        const unsigned cancel_after = tail_cancel ? total : q_lines + 4;
        bool have_read = false, saw_future = false, saw_lower = false;
        bool held_query = false, simultaneous = false;
        uint64_t earliest = edge, unpack_start = 0, unpack_end = 0;
        const uint64_t deadline = edge + 4096 + 512 * groups;
        while (consumed < groups) {
            require(edge < deadline, "timeout");
            unsigned free = 4, rsp = 4;
            for (unsigned t = 0; t < 4; ++t) {
                if (!requests[t].due && free == 4) free = t;
                // Prefer a high tag if several responses are due.
                if (requests[t].due && requests[t].due <= edge)
                    rsp = t;
            }
            const bool query = issued < q_lines;
            const unsigned index = query ? issued : issued - q_lines;
            const bool offer = edge >= earliest && free < 4 &&
                (query || (index < 17 * groups && index / 17 < consumed + 2));
            const unsigned tag = held == 4 ? free : held;
            if (held != 4 && free < held) saw_lower = true;
            // Stall the third K request across tag 1's return.
            d.rd_ready_i = random ? rng()%3 != 0 :
                !(directed && !query && index == 2 && held == 4);
            // Keep the last request stable across backpressure before the
            // final issue advances fill to the exclusive group count.
            if (max_tile && offer && issued + 1 == total && issue_stalls < 4) {
                d.rd_ready_i = 0;
                ++issue_stalls;
            }
            d.rsp_valid_i = rsp != 4;
            if (d.rsp_valid_i) reply(rsp, requests[rsp].line);
            d.group_i = consumed;
            const bool ready = returned[consumed] == 17;
            d.key_rd_i = ready && (!random || rng()%4 != 0);
            if (max_tile && ready && consumed + 1 == groups && step == 23 && release_stalls < 4) {
                d.key_rd_i = 0;
                ++release_stalls;
            }
            d.key_line_i = step%3 == 0 ? 16 : step/3 + (step%3 == 2 ? 8 : 0);
            d.release_i = d.key_rd_i && step == 23;
            d.eval();
            require(d.rsp_ready_o == (edge >= unpack_end), "query response capture edge");
            require(d.rd_valid_o == offer, "tag or slot availability");
            const bool unpack = edge <= unpack_end;
            const unsigned line = unpack_line % 18;
            require(d.q_wr_o == (unpack && line < 16) &&
                    d.scale_wr_o == (unpack && line == 16) &&
                    d.weight_wr_o == (unpack && line == 17), "query programming enable");
            if (unpack) {
                const unsigned part = edge - unpack_start;
                const unsigned base = (directed ? 0 : 64) + (unpack_line / 18)*16;
                require(d.q_addr_o == base + (line < 16 ? (line % 8)*2 + part/2 : part),
                        "query programming address");
                if (line < 16)
                    require(d.q_slice_o == (line/8)*2 + part%2, "query slice");
                const unsigned width = line < 16 ? 4 : 1;
                for (unsigned i = 0; i < width; ++i)
                    require(d.q_data_o[i] == word(unpack_line, part*width+i), "query payload");
            }
            require(d.slot_ready_o == ready, "bank ownership or last reply");
            if (have_read) {
                for (unsigned i = 0; i < 16; ++i)
                    require(d.key_data_o[i] == word(last_read, i), "wrong or unstable bank payload");
            }
            if (offer) {
                const uint64_t addr = query ? q + q_skip + index : k + index;
                require(d.rd_o == ((addr << 3) | tag), "wrong address or burst tag");
                held = d.rd_ready_i ? 4 : tag;
                if (d.rd_ready_i) {
                    // Delay group zero's first line until all of group one has returned.
                    unsigned latency = random ? 1 + rng()%19 : 1;
                    if (!query && ((directed && index == 0) ||
                                   (cancel && issued + 4 >= cancel_after))) latency = 100;
                    if (max_tile && issued + 1 == total) {
                        final_tag = tag;
                        latency = 40; // All earlier random replies arrive within 19 clocks.
                    }
                    const auto due = edge + latency;
                    requests[tag] = {issued++, due};
                    if (query) {
                        earliest = std::max(due, unpack_end) + 1;
                        if (issued == q_lines) earliest += 16; // Final weight line.
                    }
                    ++reads;
                }
            }
            if (d.rsp_valid_i && !d.rsp_ready_o) {
                held_query = true;
                if (mode == Mode::CancelQuery) {
                    d.clear_i = 1;
                    rise();
                    d.clear_i = d.rsp_valid_i = 0;
                    d.eval();
                    require(!d.rd_valid_o && !d.q_wr_o && d.rsp_ready_o, "cancel during unpack");
                    return;
                }
            }
            if (d.rsp_valid_i && d.rsp_ready_o) {
                const unsigned response = requests[rsp].line;
                if (response < q_lines) {
                    simultaneous |= unpack;
                    unpack_line = response;
                    unpack_start = edge + 1;
                    unpack_end = edge + (response%18 < 16 ? 4 : 16);
                } else {
                    const unsigned group = (response - q_lines) / 17;
                    if (max_tile && response + 1 == total)
                        require(rsp == final_tag && group == 65535 && consumed == group &&
                                returned[group] == 16 && !d.slot_ready_o, "final tag or early bank release");
                    if (++returned[group] == 17 && group == 1 && returned[0] < 17)
                        saw_future = true;
                }
                requests[rsp] = {};
            }
            if (d.key_rd_i) {
                have_read = true;
                last_read = q_lines + 17 * consumed + d.key_line_i;
                ++step;
            }
            if (d.release_i) {
                ++consumed;
                ++releases;
                step = 0;
            }
            rise();
            if (cancel && issued == cancel_after) {
                // Cancel all four outstanding reads and flush the old L2 before reuse.
                for (const auto &request : requests)
                    require(request.due > edge && request.line + 4 >= issued, "cancelled credit set");
                d.group_i = consumed;
                d.key_rd_i = d.release_i = d.rsp_valid_i = 0;
                d.clear_i = mode != Mode::Reset;
                d.rst_n = mode != Mode::Reset;
                d.eval();
                require(!d.rd_valid_o, "overcommitted four tags");
                rise();
                d.clear_i = 0;
                d.rst_n = 1;
                d.eval();
                require(!d.slot_ready_o && !d.rd_valid_o, "live bank after cancel");
                return;
            }
        }
        require(!cancel && mode != Mode::CancelQuery && issued == total, "incomplete tile");
        for (const auto &request : requests) require(!request.due, "credit leaked past last release");
        if (max_tile) require(final_tag < 4 && issue_stalls == 4 && release_stalls == 4,
                              "missing last-group backpressure");
        if (directed) require(saw_future && saw_lower && held_query && simultaneous,
                              "missing adversarial service");
        d.key_rd_i = d.release_i = d.rsp_valid_i = 0;
        d.group_i = groups;
        require(d.group_i == groups, "wrapped group after last release");
        // Clock the terminal value through the group-increment assertion.
        for (unsigned idle = 0; idle < 4; ++idle) {
            d.eval();
            require(!d.rd_valid_o && !d.slot_ready_o, "refill after last group");
            for (unsigned i = 0; i < 16; ++i)
                require(d.key_data_o[i] == word(last_read, i), "final read lost on release");
            rise();
        }
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Check c;
    c.d.rst_n = 0;
    c.rise();
    c.d.rst_n = 1;
    c.run(1, Mode::CancelQuery);
    c.run(2, Mode::Abort);
    c.run(4, Mode::Directed);
    c.run(2, Mode::Reset);
    c.run(1, Mode::Random);
    c.run(32768, Mode::Random);
    c.run(32769, Mode::Random);
    c.run(65536, Mode::CancelTail);
    c.run(65536, Mode::Random);
    std::printf("PASS fetch cases=%u reads=%u releases=%u cycles=%llu\n",
                c.cases, c.reads, c.releases, (unsigned long long)c.edge);
}

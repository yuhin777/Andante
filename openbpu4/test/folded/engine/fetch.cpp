// Stress the two single-port K slots independently of scorer latency.
// Model the single read tag through Q unpack and complete K line commit.
#include "Vopenbpu4_fold_fetch.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

struct Check {
    Vopenbpu4_fold_fetch d;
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
    void reply(unsigned line) {
        // idx_l2_rd_rsp_t is {tag=0, data[511:0], err=0}.
        uint32_t carry = 0;
        for (unsigned i = 0; i < 16; ++i) {
            const auto value = word(line, i);
            d.rsp_i[i] = (value << 1) | carry;
            carry = value >> 31;
        }
        d.rsp_i[16] = carry;
    }
    void run(unsigned groups, unsigned first_delay, bool cancel = false) {
        ++cases;
        constexpr uint64_t q = 0x4000002, k = 0x5000001;
        constexpr unsigned q_lines = 36; // H32, only row 1 is live.
        d.groups_i = 0;
        d.q_live_i = 2;
        d.q_base_i = q;
        d.k_base_i = k;
        d.h64_i = 0;
        d.slot_i = d.clear_i = d.rsp_valid_i = d.key_rd_i = d.release_i = 0;
        d.start_i = 1;
        d.eval();
        require(!d.slot_ready_o && !d.rd_valid_o, "retained state on restart");
        rise();
        d.start_i = 0;
        d.groups_i = groups;
        unsigned line = 0, consumed = 0, step = 0;
        uint64_t due = 0, next = edge, first = 0;
        const bool random = groups > 4;
        const uint64_t end = edge + 4096 + 512 * groups;
        while (consumed < groups) {
            require(edge < end, "timeout");
            const bool query = line < q_lines;
            const unsigned index = query ? line : line - q_lines;
            const unsigned filled = query ? 0 : index / 17;
            const bool ready = filled > consumed;
            const bool offer = edge >= next && (query || (filled < groups && filled < consumed+2));
            d.slot_i = consumed % 2;
            d.rd_ready_i = !random || rng()%3 != 0;
            d.rsp_valid_i = edge == due;
            if (d.rsp_valid_i) reply(index);
            // Use C2 read order with no arithmetic bubbles. Release on
            // the high capture edge, keeping the read mux on its owner.
            d.key_rd_i = ready && (consumed || edge >= first + first_delay) && step < 24;
            d.key_line_i = step%3 == 0 ? 16 : step/3 + (step%3 == 2 ? 8 : 0);
            d.release_i = step == 24;
            d.clear_i = cancel && d.release_i;
            d.eval();
            require(d.rsp_ready_o && d.rd_valid_o == offer, "tag or slot availability");
            require(d.slot_ready_o == ready, "slot marked full on wrong edge");
            if (step) {
                const unsigned s = step - 1;
                const unsigned key_line = s%3 == 0 ? 16 : s/3 + (s%3 == 2 ? 8 : 0);
                for (unsigned i = 0; i < 16; ++i)
                    require(d.key_data_o[i] == word(17*consumed+key_line, i), "wrong slot payload");
            }
            if (offer) {
                const uint64_t addr = query ? q+q_lines+index : k+index;
                require(d.rd_o == (addr << 3), "wrong address or burst tag");
                if (d.rd_ready_i) {
                    due = edge + (random ? 1 + rng()%9 : 1);
                    next = due + 1 + (query ? (index%18 < 16 ? 4 : 16) : 0);
                    ++reads;
                }
            }
            if (d.rsp_valid_i) {
                if (!query && index == 16) first = edge + 1;
                if (!random && !query && index == 33)
                    require(edge == first + 33, "second group line 16 timing");
                ++line;
            }
            if (d.release_i) {
                if (!random && !consumed)
                    require(edge == first + first_delay + 24, "first release timing");
                ++consumed;
                ++releases;
                step = 0;
            } else if (d.key_rd_i) ++step;
            rise();
            if (d.clear_i) {
                // As in the cluster, the old L2 client is reset before reuse.
                d.groups_i = 0;
                d.clear_i = d.release_i = d.rsp_valid_i = 0;
                d.eval();
                require(!d.slot_ready_o && !d.rd_valid_o, "live slot after abort");
                d.slot_i ^= 1;
                d.eval();
                require(!d.slot_ready_o, "other slot live after abort");
                return;
            }
        }
        require(!cancel && line == q_lines + groups * 17, "missing final commit");
        d.release_i = 0;
        d.eval();
        require(!d.rd_valid_o && !d.slot_ready_o, "refill after last group");
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Check c;
    c.d.rst_n = 0;
    c.rise();
    c.d.rst_n = 1;
    // Last-line commit one clock after, on and before the old release.
    c.run(4, 8);
    c.run(4, 9, true);
    c.run(4, 9);
    c.run(4, 10);
    // Maximum 512 Ki token stream, including the 16-bit count endpoint.
    c.run(32768, 0);
    std::printf("PASS fetch cases=%u reads=%u releases=%u cycles=%llu\n",
                c.cases, c.reads, c.releases, (unsigned long long)c.edge);
}

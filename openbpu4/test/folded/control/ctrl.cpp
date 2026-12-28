// The router owns operand decoding. Exercise the ordinal, one-cycle SMEM
// probe, captured descriptor and final decision at the controller boundary.
#include "Vopenbpu4_fold_ctrl.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr unsigned Cores = TEST_CORES, Hart = TEST_HART, Sentinel = 512;
constexpr uint64_t Base = 1ull << 32, Size = 1ull << 32, End = Base + Size;
constexpr uint64_t Q = Base, K = Base + 0x100040, Out = Base + 0x8000000;
using Row = std::array<uint32_t, 32>;

void address(Row &row, int field, uint64_t addr) {
    row[2*field] = uint32_t(addr);
    row[2*field+1] = uint32_t(addr >> 32);
}

Row descriptor(unsigned rows, unsigned k = 512, unsigned h = 64,
               unsigned a = 129, unsigned b = 0) {
    Row row{};
    address(row, 0, Q);
    address(row, 1, K);
    address(row, 2, Out);
    row[6] = (std::max(a, b) + 15) / 16;
    row[7] = rows * 4 + 2 * (h == 64) + (k == 2048);
    row[8] = a;
    row[9] = b;
    return row;
}

struct Test {
    Vopenbpu4_fold_ctrl d;
    unsigned edge = 0, accepted = 0, denied = 0, aborted = 0;
    unsigned next = Hart, tiles = 0, last = 0;
    void check(bool ok, const char *msg) const {
        if (ok) return;
        std::fprintf(stderr, "C%u hart %u edge %u (ordinal %u): %s\n", Cores, Hart, edge, next, msg);
        std::exit(1);
    }
    void step() {
        d.clk = 0; d.eval();
        d.clk = 1; d.eval();
        d.clk = 0; d.eval();
        ++edge;
    }
    void progress() const {
        bool complete = d.rows_i <= 1024 && next >= tiles;
        check(d.complete_o == complete, "completion");
        check(d.next_o == (complete || d.rows_i > 1024 ? Sentinel : next), "ordinal");
        check(d.active_tile_o == last, "active owner");
    }
    void idle() const {
        progress();
        check(!d.smem_valid_o && !d.done_o, "unexpected owner after release");
    }
    void reset(unsigned rows) {
        d.rst_n = 0;
        d.abort_i = d.probe_i = d.start_i = d.reject_i = 0;
        d.smem_ready_i = d.smem_rsp_valid_i = 0;
        d.rows_i = rows;
        d.ddr_bytes_i = Size;
        next = Hart;
        last = 0;
        tiles = (rows + 1) / 2;
        step();
        d.rst_n = 1;
        step();
        idle();
    }
    void abort() {
        d.abort_i = 1;
        d.eval();
        check(!d.smem_valid_o, "abort permitted a SMEM grant");
        step();
        next = Hart;
        last = 0;
        d.smem_rsp_valid_i = d.abort_i = d.smem_ready_i = 0;
        step();
        idle();
        ++aborted;
    }
    void submit(const Row &row, bool expect, unsigned cancel = 0) {
        idle();
        check(next < tiles, "test submitted past sentinel");
        d.probe_i = 1;
        step();
        d.probe_i = 0;
        for (unsigned i = 0, n = edge % 7; i <= n; ++i) {
            progress();
            check(d.smem_valid_o && !d.done_o, "dropped SMEM offer");
            if (i == n) break;
            step();
        }
        d.smem_ready_i = 1;
        if (cancel == 1) return abort();
        step();
        check(!d.smem_valid_o && !d.done_o, "repeated probe");
        d.smem_rsp_valid_i = 1;
        for (int i = 0; i < 32; ++i) d.smem_rsp_i[i] = row[i];
        if (cancel == 2) return abort();
        step();
        d.smem_rsp_valid_i = 0;
        for (int i = 0; i < 32; ++i) d.smem_rsp_i[i] = ~row[i];
        if (cancel == 3) return abort();
        for (int i = 0; !d.done_o; ++i) {
            check(i < 16 && !d.smem_valid_o, "validation failed to finish");
            progress();
            step();
        }
        // A losing second visit must neither resample SMEM nor consume t.
        for (unsigned i = 0, n = edge % 5 + 1; i < n; ++i) {
            check(d.done_o && d.ok_o == expect && !d.smem_valid_o, "decision");
            if (expect)
                for (int j = 0; j < 16; ++j)
                    check(d.desc_o[j] == row[j], "descriptor changed before transfer");
            progress();
            step();
        }
        if (cancel == 4) return abort();
        d.start_i = expect;
        d.reject_i = !expect;
        step();
        d.start_i = d.reject_i = d.smem_ready_i = 0;
        if (expect) {
            ++accepted;
            last = next;
            next += Cores;
        } else ++denied;
        idle();
    }
    void invalid(const Row &row, unsigned field, uint32_t value) {
        auto bad = row;
        bad[field] = value;
        submit(bad, false);
    }
    void bad_base(const Row &row, int field, uint64_t base) {
        auto bad = row;
        address(bad, field, base);
        submit(bad, false);
    }
    void run() {
        for (unsigned rows : {0u, 1u, 2u, 3u, 4u, 5u, 17u, 1023u, 1024u, 1025u, 2047u}) {
            reset(rows);
            if (rows > 1024) continue;
            while (next < tiles) {
                unsigned valid = std::min(2u, rows - 2*next);
                auto row = descriptor(valid);
                if (valid == 1) invalid(row, 9, 1);
                submit(row, true);
            }
            for (int i = 0; i < 5; ++i) { step(); idle(); }
        }
        reset(16);
        auto row = descriptor(2);
        for (unsigned bit = 320; bit < 1024; ++bit)
            invalid(row, bit/32, 1u << (bit%32));
        for (int bit = 4; bit < 32; ++bit) invalid(row, 7, row[7] | (1u<<bit));
        for (uint32_t count : {0u, 1u, 3u}) invalid(row, 7, 4*count);
        invalid(row, 6, 8);  // 129 keys require nine whole blocks.
        invalid(row, 8, 262145);
        invalid(row, 9, 0x80000000u);
        submit(row, true);
        invalid(row, 9, 0xffffffffu);  // A reject preserves the previous owner.
        for (unsigned cancel = 1; cancel <= 4; ++cancel) {
            submit(row, true, cancel);
            submit(row, true);
        }
        for (unsigned valid : {1u, 2u}) for (unsigned h : {32u, 64u})
        for (unsigned k : {512u, 2048u}) {
            const auto max = k == 512 ? 262144u : 1048576u;
            // Check both sides of the old ceiling and the last raw
            // group, including the carry into a 17-bit pool count.
            for (auto bound : {max/2-1, max/2, max/2+1, max-15, max-1, max}) {
                reset(2*Hart + valid);
                auto probe = descriptor(valid, k, h, bound);
                invalid(probe, 6, probe[6]-1);
                invalid(probe, 8, bound | (1u<<21));
                submit(probe, true);
            }
            row = descriptor(valid, k, h, valid == 1 ? max : 0, valid == 1 ? 0 : max);
            uint64_t lengths[] = {72ull*h*valid, 1088ull*(max/16), 4ull*k*valid};
            for (int f = 0; f < 3; ++f) {
                reset(2*Hart + valid);
                unsigned alignment = f == 1 ? 64 : 128;
                bad_base(row, f, (f == 1 ? K : Q) + alignment/2);
                bad_base(row, f, Base - alignment);
                bad_base(row, f, 0ull - alignment);
                bad_base(row, f, End - lengths[f] + alignment);
                invalid(row, 6, max/16-1);
                auto over = row;
                ++over[6]; // Sufficient backing groups, invalid logical extent.
                invalid(over, 8, max+1);
                if (valid == 2) invalid(over, 9, max+1);
                auto exact = row;
                address(exact, f, End - lengths[f]);
                submit(exact, true);
            }
            reset(2*Hart + valid);
            auto empty = descriptor(valid, k, h, 0, 0);
            address(empty, 0, 0);
            address(empty, 1, 0);
            bad_base(empty, 0, 64);
            bad_base(empty, 1, 32);
            bad_base(empty, 2, 0);
            submit(empty, true);
        }
        reset(2*Hart+2);
        d.ddr_bytes_i = 64ull << 20;
        row = descriptor(2, 2048, 64, 1048576);
        address(row, 2, Base+65536);
        submit(row, false); // The top bit of a 68 MiB K span must survive.
        d.final();
        std::printf("PASS ctrl C%u hart %u: %u accepted, %u rejected, %u aborted, %u cycles\n",
                    Cores, Hart, accepted, denied, aborted, edge);
    }
};
} // namespace

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Test test;
    test.run();
}

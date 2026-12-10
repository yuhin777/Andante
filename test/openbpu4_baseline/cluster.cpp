// Drive the production cluster through its preload and AXI pins only.
#include "Vopenbpu4_cluster_top.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;
using Line = std::array<uint8_t, 64>;
constexpr uint64_t DeviceBase = 0x240000000ULL;
constexpr size_t DdrBytes = 16 * 1024 * 1024;
constexpr size_t CodeBytes = 32768;
constexpr unsigned PerfWords = 18;
constexpr unsigned P = TEST_CORES == 2 ? 2 : 4;
enum class Image { Smoke, Native, Diagnostic };

// IDX CSR fields are MSB first within each hart. Each 64-bit field is
// exported by Verilator as two adjacent little-endian words.
template<class Bank>
uint64_t field(const Bank& bank, unsigned fields, unsigned hart, unsigned index) {
    const auto word = 2 * ((hart + 1) * fields - index - 1);
    return uint64_t(bank[word+1]) << 32 | bank[word];
}

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

Bytes read_file(const std::string& path, size_t size) {
    Bytes bytes(size);
    std::ifstream in(path, std::ios::binary);
    require(in.read(reinterpret_cast<char*>(bytes.data()), size) && in.peek() == EOF,
            "Missing or wrong size for " + path);
    return bytes;
}

struct Header {
    unsigned id;
    size_t offset;
};
struct Data {
    Line bytes;
    uint64_t mask;
};
struct Completion {
    unsigned id;
    uint64_t due;
    Line data;
};

class Driver {
    using Top = Vopenbpu4_cluster_top;
    std::unique_ptr<Top> top{new Top};
    Top& d = *top;
    uint64_t tick = 0;
    std::deque<Header> aw;
    std::deque<Data> w;
    std::deque<Completion> r, b;
    bool inject_read = false, inject_write = false;
    unsigned hold_aw = 0, hold_w = 0, b_delay = 5;
    uint64_t last_ar = 0, last_b = 0, read_bytes = 0, write_bytes = 0;
    bool check_records = false;
    std::array<std::array<bool, 192>, TEST_CORES> written{};

    static size_t offset(uint64_t addr) {
        require(addr >= DeviceBase && addr < DeviceBase + DdrBytes && !(addr & 63),
                "Bad translated DDR address");
        return addr - DeviceBase;
    }

    void cycle() {
        // Independently stall all three request channels. Newer reads can
        // return earlier, but a stalled response always keeps its ID and data.
        d.clk = 0;
        d.m_axi_arready = tick % 5 != 0;
        d.m_axi_awready = tick % 7 != 1 && !hold_aw;
        d.m_axi_wready = tick % 3 != 2 && !hold_w;
        if (hold_aw && d.core_run_en_i) --hold_aw;
        if (hold_w && d.core_run_en_i) --hold_w;
        if (!d.m_axi_rvalid) {
            const auto it = std::find_if(r.begin(), r.end(),
                                         [&](const Completion& c){ return c.due <= tick; });
            if (it != r.end()) {
                d.m_axi_rvalid = 1;
                d.m_axi_rid = it->id;
                d.m_axi_rresp = inject_read ? 2 : 0;
                std::memcpy(&d.m_axi_rdata[0], it->data.data(), 64);
                r.erase(it);
            }
        }
        if (!d.m_axi_bvalid && !b.empty() && b.front().due <= tick) {
            d.m_axi_bvalid = 1;
            d.m_axi_bid = b.front().id;
            d.m_axi_bresp = inject_write ? 2 : 0;
            b.pop_front();
        }
        d.eval();
        bool got_r = d.m_axi_rvalid && d.m_axi_rready;
        bool got_b = d.m_axi_bvalid && d.m_axi_bready;
        if (got_b) last_b = tick;
        if (got_r) read_bytes += 64;
        if (d.m_axi_arvalid && d.m_axi_arready) {
            last_ar = tick;
            require(!d.m_axi_arlen && d.m_axi_arsize == 6 && d.m_axi_arburst == 1,
                    "Expected a single AXI INCR read");
            Completion c{d.m_axi_arid, tick + 3 + (d.m_axi_arid * 7) % 11, {}};
            std::memcpy(c.data.data(), memory.data() + offset(d.m_axi_araddr), 64);
            r.push_back(c);
        }
        if (d.m_axi_awvalid && d.m_axi_awready) {
            require(!d.m_axi_awlen && d.m_axi_awsize == 6 && d.m_axi_awburst == 1,
                    "Expected a single AXI INCR write");
            aw.push_back({d.m_axi_awid, offset(d.m_axi_awaddr)});
        }
        if (d.m_axi_wvalid && d.m_axi_wready) {
            write_bytes += 64;
            require(d.m_axi_wlast, "Missing WLAST");
            Data data{{}, d.m_axi_wstrb};
            std::memcpy(data.bytes.data(), &d.m_axi_wdata[0], 64);
            w.push_back(data);
        }
        if (!aw.empty() && !w.empty()) {
            for (unsigned i = 0; i < 64; ++i) {
                if (!((w.front().mask >> i) & 1)) continue;
                const auto addr = aw.front().offset + i;
                if (check_records) {
                    const auto c = (addr - 0x800000) / 0x100000;
                    const auto pos = addr % 0x100000;
                    require(c < TEST_CORES && pos < 192 && !written[c][pos],
                            "Duplicate or stray M3 output strobe at " + std::to_string(addr));
                    written[c][pos] = true;
                }
                memory[addr] = w.front().bytes[i];
            }
            b.push_back({aw.front().id, tick + b_delay, {}});
            aw.pop_front();
            w.pop_front();
        }
        d.clk = 1;
        d.eval();
        if (got_r) d.m_axi_rvalid = 0;
        if (got_b) d.m_axi_bvalid = 0;
        ++tick;
    }

    void launch(const Bytes& code, unsigned ctas, uint64_t timeout) {
        d.core_run_en_i = 0;
        last_ar = last_b = read_bytes = write_bytes = 0;
        written = {};
        d.expected_ctas_per_core_i = ctas;
        d.timeout_cycles_i = timeout;
        d.launch_clear_i = 1;
        cycle();
        d.launch_clear_i = 0;
        d.preload_drained_i = 0;
        d.iram_preload_we_i = 1;
        for (size_t i = 0; i < code.size(); i += 8) {
            d.iram_preload_addr_i = i / 8;
            std::memcpy(&d.iram_preload_wdata_i, code.data() + i, 8);
            cycle();
        }
        d.iram_preload_we_i = 0;
        d.preload_drained_i = 1;
        d.core_run_en_i = 1;
        uint64_t first_fault = 0;
        for (uint64_t i = 0; i < timeout + 5000 && !d.cluster_done_o; ++i) {
            cycle();
            if (d.first_err_o && !first_fault) first_fault = d.elapsed_cycles_o;
        }
        if (first_fault)
            require(d.elapsed_cycles_o >= first_fault + 2, "Failed drain preceded local reset");
        require(d.cluster_done_o, "Cluster did not drain");
        require(aw.empty() && w.empty() && r.empty() && b.empty() && !d.m_axi_rvalid &&
                !d.m_axi_bvalid && d.l2_drained_o, "Done with live AXI traffic");
        d.core_run_en_i = 0;
        cycle();
        if (TEST_IDX) {
            auto l2 = [&](unsigned i) { return field(d.l2_idx_perf_o, 13, 0, i); };
            require(l2(11) == read_bytes && l2(12) == write_bytes, "AXI byte count including drain");
            require(l2(0) + l2(1) + l2(2) == d.l2_hit_cnt_o && l2(0) == d.l2_l1d_hit_cnt_o &&
                    l2(1) == d.l2_dxa_hit_cnt_o && l2(3) + l2(4) + l2(5) == d.l2_miss_cnt_o,
                    "L2 source counts");
            if (!d.first_err_o) {
                // One install can satisfy several distinct ports. Only later
                // fill grants consume extra cycles, each serving at least one waiter.
                require(l2(9) == d.l2_miss_cnt_o && l2(9) * 64 == read_bytes &&
                        l2(10) <= l2(9) + l2(6) + l2(7) + l2(8), "MSHR installs or fanout");
            }
        }
        if (d.first_err_o != 8) require(!d.idx_fault_info_o, "Stale numeric fault detail");
    }

public:
    Bytes memory = Bytes(DdrBytes);
    Driver() {
        d.rst_n = d.launch_clear_i = d.core_run_en_i = d.iram_preload_we_i = 0;
        d.preload_drained_i = d.m_axi_rlast = 1;
        d.preload_err_valid_i = d.m_axi_rvalid = d.m_axi_bvalid = 0;
        d.preload_err_addr_i = d.iram_preload_addr_i = d.iram_preload_wdata_i = 0;
        d.expected_ctas_per_core_i = d.timeout_cycles_i = 0;
        d.data_buffer_i = DeviceBase;
        d.code_buffer_i = DeviceBase - CodeBytes;
        d.ddr_bytes_i = DdrBytes;
        cycle();
        cycle();
        d.rst_n = 1;
    }
    ~Driver() { d.final(); }

#if TEST_IDX
#include "../openbpu4_andante/jobs.h"
#endif

    void local_fence() {
        // Each hart warms a distinct line. Only hart 0 fences, then reads a
        // cold line unrelated to its store so L2 alias checks cannot order it.
        std::vector<uint32_t> program = {
            0x00004297, // auipc x5, 4           -> completion PC
            0x00100093, // addi x1, x0, 1
            0x02009093, // slli x1, x1, 32      -> DDR base
            0xf14021f3, // csrr x3, mhartid
            0x00619193, // slli x3, x3, 6
            0x00308233, // add x4, x1, x3       -> private line
            0x00023103, // ld x2, 0(x4)
            0x00019863, // bnez x3, +16         -> delay
            0x1010b023, // sd x1, 256(x1)
            0x0330000f, // fence rw, rw
            0x1400b103, // ld x2, 320(x1)
        };
        program.insert(program.end(), 48, 0x00000013); // nop
        program.push_back(0x00023103); // ld x2, 0(x4)
        program.push_back(0x00028067); // jalr x0, 0(x5)
        Bytes code(CodeBytes);
        std::memcpy(code.data(), program.data(), program.size() * 4);
        b_delay = 48;
        launch(code, 0, 1000);
        b_delay = 5;
        require(!d.first_err_o && last_b && last_ar > last_b,
                "FENCE failed to order the younger load after the store response");
        require(d.l2_miss_cnt_o == TEST_CORES + 1 && d.l2_l1d_hit_cnt_o == 1,
                "FENCE must invalidate only the issuing hart's L1D");
        std::cout << "PASS RV64 FENCE write drain and private cache invalidation\n";
    }

    void fp_abort() {
        // The eight-batch path can still hold a younger request at timeout.
        // Both profiles have an unretired invalid 0/0 on the fault edge.
        // Abort once on decode and once at the launch deadline. Relaunch
        // without a platform reset, reuse f1 and check both f1 and fcsr.
        for (bool timeout : {false, true}) {
            const uint32_t program[] = {
                0x00c0007b, // start_warp x0
                0xf2000053, // fmv.d.x f0,x0
                0x1a0000d3, // fdiv.d f1,f0,f0
                0x02000153, // fadd.d f2,f0,f0
                0x120001d3, // fmul.d f3,f0,f0
                timeout ? 0x0000006fu : 0x0000002bu
            };
            Bytes code(CodeBytes);
            std::memcpy(code.data(), program, sizeof(program));
            launch(code, 1, timeout ? 19 : 200);
            require(d.first_err_o == (timeout ? 7 : 4) && d.elapsed_cycles_o < 35 &&
                    (timeout || d.err_addr_o == 0x80000014) && !d.perf_counters_o[0],
                    "Expected abort with outstanding FP, without CTA release");

            std::vector<uint32_t> clean = {0x00004297, 0xf20000d3}; // done PC, f1 = +0
            clean.insert(clean.end(), 24, 0x00000013); // span the old divider latency
            clean.insert(clean.end(), {
                0xe20080d3, // fmv.x.d x1,f1
                0x00302173, // frcsr x2
                0x0020e0b3, // or x1,x1,x2
                0x00008463, // beqz x1,+8
                0x0000002b, // unexpected data or exception
                0x00028067  // jalr x0,0(x5)
            });
            std::memcpy(code.data(), clean.data(), clean.size() * 4);
            launch(code, 0, 200);
            require(!d.first_err_o, "FP writeback or flags survived abort");
        }
        std::cout << "PASS in-flight FP fault, timeout and clean relaunch\n";
    }

    void faults() {
        fp_abort();
        local_fence();
        auto test = [&](std::initializer_list<uint32_t> insns, unsigned error,
                        uint64_t address, uint64_t limit = 200) {
            Bytes code(CodeBytes);
            std::memcpy(code.data(), insns.begin(), insns.size() * 4);
            launch(code, 0, limit);
            require(d.first_err_o == error && d.err_addr_o == address && d.err_core_id_o == 0,
                    "Wrong first fault, expected " + std::to_string(error) + ", got " +
                    std::to_string(d.first_err_o) + " at " + std::to_string(d.err_addr_o));
            require(!d.perf_counters_o[0], "Fault produced a CTA release");
        };
        test({0x00000067}, 1, 0);                     // JALR to zero.
        test({0xfff00093, 0x0000b103}, 2, UINT64_MAX);
        test({0x00003103}, 3, 0);                     // Unexpected MMIO.
        // Lane 0 addresses SMEM. Lanes 1..7 address DDR. The entire issue
        // must fault at lane 1, even though each address is legal by itself.
        test({0x00100093, 0x02009093, 0x00a0d073, 0x080000b7, 0xfff00193,
              0x00a19073, 0x0000b103}, 2, 0x100000000ULL);
        require(!d.l2_miss_cnt_o && !d.l2_hit_cnt_o, "Mixed access reached L2");
        test({0x0000002b}, 4, 0x80000000);            // Legacy MAT4X4.
        if (!TEST_IDX) test({0x0600005b}, 4, 0x80000000);
        test({0x0600105b}, 4, 0x80000000); // Invalid IDX subfunction.
        test({0x0000006f}, 7, 0, 1);
        // A completed CTA remains visible after a later instruction faults.
        Bytes partial(CodeBytes);
        const uint32_t before_fault[] = {0x00c0007b, 0x00e0007b, 0x0000002b};
        std::memcpy(partial.data(), before_fault, sizeof(before_fault));
        launch(partial, 2, 200);
        require(d.first_err_o == 4 && d.err_addr_o == 0x80000008 &&
                d.perf_counters_o[0] == 1 && d.per_cta_snapshot_o[0] == 1,
                "Lost a completed CTA during fault cancellation");
        // li x1,1 followed by slli x1,x1,32 addresses logical DDR offset 0.
        inject_read = true;
        test({0x00100093, 0x02009093, 0x0000b103, 0x0000006f}, 5, 0x100000000ULL);
        inject_read = false;
        inject_write = true;
        test({0x00100093, 0x02009093, 0x0000b023, 0x0000006f}, 6, 0x100000000ULL);
        inject_write = false;
        hold_w = 60;
        test({0x00100093, 0x02009093, 0x0000b023, 0x0000006f}, 7, 0, 30);
        require(d.elapsed_cycles_o > 60, "Timeout lost the second half of a write");
        hold_aw = 60;
        test({0x00100093, 0x02009093, 0x0010b023, 0x0000006f}, 7, 0, 30);
        require(d.elapsed_cycles_o > 60 && memory[4] == 1,
                "Timeout lost the AW half of a write");
        // Time out a warp parked in PHASE_WAIT(0, 0) after BAR_INIT(0, 1) with no producer.
        test({0x00100093, 0x0210005b, 0x0200405b, 0x7f50306f}, 7, 0, 200);
        require(d.perf_counters_o[11] == 1, "Parked PHASE_WAIT did not execute before timeout");
        test({0x0000406f}, 0, 0);                     // Jump to the completion loop.
        test({0x0000406f}, 0, 0, d.elapsed_cycles_o); // Normal completion wins a tie.

        // Two launches without reset reusing data_buffer_i must see a rewritten DDR line.
        std::fill(memory.begin(), memory.end(), 0);
        const uint64_t pat_a = 0x1122334455667788ULL;
        const uint64_t pat_b = 0x99aabbccddeeff00ULL;
        std::memcpy(memory.data(), &pat_a, sizeof(pat_a));
        Bytes rewrite(CodeBytes);
        const uint32_t rewrite_insns[] = {
            0x00100093, // addi x1, x0, 1
            0x02009093, // slli x1, x1, 32       -> 0x1_0000_0000
            0x0000b103, // ld   x2, 0(x1)
            0xf14021f3, // csrr x3, mhartid
            0x00319193, // slli x3, x3, 3        -> 8 * mhartid
            0x00308233, // add  x4, x1, x3
            0x04223023, // sd   x2, 64(x4)
            0x7e50306f, // jal  x0, +0x3fe4      -> 0x8000_4000
        };
        std::memcpy(rewrite.data(), rewrite_insns, sizeof(rewrite_insns));
        launch(rewrite, 0, 1000);
        require(!d.first_err_o, "DDR rewrite first launch faulted");
        require(d.l2_miss_cnt_o >= 1 &&
                d.l2_hit_cnt_o == d.l2_dxa_hit_cnt_o + d.l2_l1d_hit_cnt_o,
                "DDR rewrite first launch L2 counter mismatch");
        for (unsigned c = 0; c < TEST_CORES; ++c) {
            uint64_t got = 0;
            std::memcpy(&got, memory.data() + 64 + 8 * c, sizeof(got));
            require(got == pat_a, "First launch read wrong DDR word");
        }
        std::memcpy(memory.data(), &pat_b, sizeof(pat_b));
        std::fill(memory.begin() + 64, memory.begin() + 128, 0);
        launch(rewrite, 0, 1000);
        require(!d.first_err_o, "DDR rewrite second launch faulted");
        require(d.l2_miss_cnt_o >= 1 &&
                d.l2_hit_cnt_o == d.l2_dxa_hit_cnt_o + d.l2_l1d_hit_cnt_o,
                "DDR rewrite second launch L2 counter mismatch");
        for (unsigned c = 0; c < TEST_CORES; ++c) {
            uint64_t got = 0;
            std::memcpy(&got, memory.data() + 64 + 8 * c, sizeof(got));
            require(got == pat_b, "Second launch read stale cached DDR line");
        }
        std::cout << "PASS fault priority, split write drain, parked wait timeout, "
                  << "DDR rewrite, deadline and restart\n";
    }

    void run(const std::string& dir, const std::string& out, Image image) {
        const bool msa = image != Image::Smoke;
        const bool idx = image == Image::Diagnostic;
        require(!idx || TEST_IDX, "Diagnostic image needs ENABLE_IDX=1");
        check_records = msa;
        memory = read_file(dir + "/ddr.bin", DdrBytes);
        launch(read_file(dir + "/code.bin", CodeBytes), 2, 1000000);
        std::ofstream dump(out, std::ios::binary);
        dump.write(reinterpret_cast<const char*>(memory.data()), memory.size());
        require(dump.good(), "Cannot write " + out);
        std::cout << TEST_CORES << " cores, " << d.elapsed_cycles_o << " cycles, L2 hits "
                  << d.l2_hit_cnt_o << " (DXA " << d.l2_dxa_hit_cnt_o << ", L1D "
                  << d.l2_l1d_hit_cnt_o << "), misses " << d.l2_miss_cnt_o << "\n";
        for (unsigned c = 0; c < TEST_CORES; ++c) {
            auto* p = &d.perf_counters_o[c * PerfWords];
            std::cout << "core " << c << " CTAs " << p[0] << " DXA " << p[1]
                      << " bursts " << p[2] << " lines " << p[3] << " MMA " << p[4]
                      << " wide " << p[5] << " FP4 " << p[6] << " D " << p[7]
                      << " flips " << p[8] << " commits " << p[9]
                      << " expected bytes " << p[10] << " waits " << p[11]
                      << " tests " << p[12] << " overlap " << p[15] << "/" << p[16]
                      << " MMA-to-store " << p[17] << "\n";
        }
        require(!d.first_err_o, "Cluster fault " + std::to_string(d.first_err_o) +
                " on core " + std::to_string(d.err_core_id_o) +
                " at " + std::to_string(d.err_addr_o));
        require(d.cores_idle_o == (1u << TEST_CORES) - 1 &&
                d.engines_idle_o == (1u << (5 * TEST_CORES)) - 1, "Lost completion status");
        uint64_t total_dxa_bursts = 0;
        for (unsigned c = 0; c < TEST_CORES; ++c) {
            auto* p = &d.perf_counters_o[c * PerfWords];
            auto* s = &d.per_cta_snapshot_o[c * PerfWords];
            total_dxa_bursts += p[2];
            require(p[0] == 2 && s[0] == 1, "CTA count or snapshot mismatch");
            if (msa) {
                const unsigned native[] = {1,49,652,326,48,4096/P,6144/P,2560,33,16,41728,33,0,2,1};
                const unsigned diag[] = {1,25,260,130,24,4096/P,0,1024,10,4,16640,10,0,3,1};
                for (unsigned i = 0; i < 15; ++i) {
                    const auto expected = idx ? diag[i] : native[i];
                    require(s[i] == expected && p[i] == 2 * expected,
                            "M3 total or snapshot field " + std::to_string(i));
                }
                for (unsigned i : {15u, 16u})
                    require(idx ? !s[i] && !p[i] : s[i] && p[i] > s[i], "M3 overlap");
                require(p[17] > s[17] && s[17], "M3 MMA-to-store interval");
                for (bool byte : written[c]) require(byte, "Missing M3 output strobe");
                auto run = [&](unsigned i) { return field(d.idx_totals_o, 24, c, i); };
                auto last = [&](unsigned i) { return field(d.idx_snapshot_o, 34, c, i); };
                const unsigned diag_idx[] = {1,0,392,392,25088,25088,768,768,4096/P,0,0,24,0,1,1,1,1};
                for (unsigned i = 0; i < 17; ++i) {
                    unsigned expected = idx ? diag_idx[i] : (TEST_IDX && i == 8 ? 4096/P :
                                                            TEST_IDX && i == 9 ? 6144/P : 0);
                    require(last(i) == expected && run(i) == 2 * expected,
                            "M3 IDX total or snapshot field " + std::to_string(i) + " got " +
                            std::to_string(run(i)) + "/" + std::to_string(last(i)));
                }
                if (idx) {
                    require(last(24) && last(24) < last(25) && last(25) < last(26) &&
                            last(25) < last(27) && last(27) < last(28) && last(26) < last(28) &&
                            last(28) < last(29) && last(29) < last(30) && last(30) < last(31) &&
                            last(31)+1 == last(32) && last(32) <= d.elapsed_cycles_o &&
                            (!last(33) || last(33) == last(32)), "IDX timestamp ordering");
                    std::cout << "IDX core " << c << " requests " << run(2) << " K64 " << run(6)
                              << " last admit " << last(24) << " last ACK " << last(32) << "\n";
                } else {
                    for (unsigned i = 17; i < 34; ++i)
                        require(!last(i) && (i >= 24 || !run(i)), "Inactive IDX counter");
                }
            } else {
                require(p[1] == 1 && p[2] == 8 && p[3] == 4 && p[4] == 1 &&
                        p[8] == 4 && p[9] == 1 && p[10] == 512 && !p[12] &&
                        !s[4] && s[8] == 1, "Smoke counter mismatch");
                // Eight warps fence in CTA 1, then warp 0 fences between CTAs and in CTA 2.
                require(p[14] == 10, "Smoke FENCE.GMEM launch total mismatch");
                require(s[14] == 1, "Smoke FENCE.GMEM second CTA snapshot mismatch");
            }
        }
        auto l2 = [&](unsigned i) { return field(d.l2_idx_perf_o, 13, 0, i); };
        require(d.l2_hit_cnt_o == d.l2_dxa_hit_cnt_o + d.l2_l1d_hit_cnt_o + l2(2),
                "L2 hit counter breakdown mismatch");
        require(l2(2) + l2(5) + l2(8) == (idx ? 784 * TEST_CORES : 0), "IDX L2 requests");
        if (TEST_IDX)
            require(l2(1) + l2(4) + l2(7) == total_dxa_bursts, "DXA L2 requests");
        require(d.l2_dxa_hit_cnt_o <= total_dxa_bursts && d.l2_miss_cnt_o > 0,
                "L2 counter bound mismatch");
        if (msa) {
            require(d.l2_dxa_hit_cnt_o > 0, "Expected M3 L2 DXA reuse hits");
        } else {
            require(!d.l2_dxa_hit_cnt_o && d.l2_miss_cnt_o >= 8u * TEST_CORES,
                    "Smoke L2 counter mismatch");
        }
    }
};
} // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    try {
        Driver driver;
        if (argc >= 2 && std::string(argv[1]) == "faults") driver.faults();
#if TEST_IDX
        else if (argc >= 3 && std::string(argv[1]) == "jobs") driver.jobs(argv[2]);
#endif
        else {
            require(argc >= 4, "Usage: cluster {smoke|msa|idx} DIR DUMP [+trace] or cluster faults");
            std::string mode(argv[1]);
            require(mode == "smoke" || mode == "msa" || mode == "idx", "Unknown image " + mode);
            driver.run(argv[2], argv[3], mode == "idx" ? Image::Diagnostic :
                       mode == "msa" ? Image::Native : Image::Smoke);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}

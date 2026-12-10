// Drive the production cluster through its preload and AXI pins only.
#include "Vtb_msa.h"
#include "msa.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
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
constexpr size_t DdrBytes = MSA_DDR_BYTES;
constexpr size_t CodeBytes = 32768;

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
    using Top = Vtb_msa;
    std::unique_ptr<Top> top{new Top};
    Top& d = *top;
    uint64_t tick = 0;
    std::deque<Header> aw;
    std::deque<Data> w;
    std::deque<Completion> r, b;
    uint64_t read_bytes = 0, write_bytes = 0;
    uint64_t start = 0;
    struct Counters {
        uint64_t issue = 0, fp = 0, mma = 0, window = 0, dxa = 0, k64 = 0, k16 = 0;
        uint64_t scan = 0, idx = 0, mma_win = 0, mma_fp = 0, win_fp = 0, idx_k16 = 0;
        uint64_t hazards = 0, wb = 0, first = 0, last = 0, completed = 0;
        uint64_t worker_fp = 0, worker_dot = 0, worker_win = 0, triple = 0, scan_wide = 0;
        unsigned rows = 0;
        std::vector<uint32_t> scores, copies;
        struct Span {
            uint64_t first = 0, last = 0, count = 0;
            void sample(uint64_t t) { if (!count++) first = t; last = t; }
        };
        std::array<Span, 11> idx_events{};
        uint32_t pc[8] = {};
    };
    std::array<Counters, CORES> stats{};
    std::array<std::string, CodeBytes / 4> symbols{};
    bool trace = false;

    void monitor() {
        const uint64_t time = tick - start;
        for (unsigned h = 0; h < CORES; ++h) {
            auto& s = stats[h];
            const unsigned e = d.event_o[h], pc = d.pc_o[h], w = e & 7;
            const bool issue = e & 8, fp = e & 16, mma = e & 32, win = e & 64;
            const bool idx = e & 2048, wide = e & 512;
            const unsigned ix = d.idx_o[h];
            const bool dot = e & 256;
            if (fp && w) {
                ++s.worker_fp;
                s.worker_dot += dot;
                s.worker_win += win;
                s.triple += dot && win;
            }
            s.scan_wide += wide && (e & 1024);
            if (ix & 512) s.idx_events = {};
            if (ix || (e & 1024)) {
                const unsigned bits = ix | (e & 1024);
                for (unsigned i = 0; i < s.idx_events.size(); ++i)
                    if ((bits >> i) & 1) s.idx_events[i].sample(time);
            }
            if (ix & 1) s.scores.push_back(d.rank_o[h]);
            if (d.native_rank_fire_o[h]) {
                for (unsigned lane = 0; lane < 8; ++lane) {
                    s.scores.push_back(d.native_rank_addr_o[h][lane]);
                    s.scores.push_back(d.native_rank_data_o[h][lane]);
                }
            }
            if (ix & 8) {
                std::cout << "X " << h << ' ' << s.rows++;
                for (const auto& span : s.idx_events)
                    std::cout << ' ' << span.first << ' ' << span.last << ' ' << span.count;
                std::cout << '\n';
            }
            const auto copy = d.copy_o[h];
            // Record each accepted attention K/V gather before any reordering.
            if ((copy >> 19) && d.copy_addr_o[h] >= MSA_KV_BASE &&
                d.copy_addr_o[h] < MSA_KV_BASE + 4u * MSA_POOL_STRIDE) {
                const uint32_t pool_off = (d.copy_addr_o[h] - MSA_KV_BASE) % MSA_POOL_STRIDE;
                if (pool_off >= MSA_POOL_K_BF16 && pool_off < MSA_POOL_END) {
                    s.copies.push_back(d.copy_addr_o[h]);
                    s.copies.push_back(copy & 0x7ffffu);
                }
            }
            s.issue += issue;
            s.fp += fp;
            s.mma += mma;
            s.window += win;
            s.dxa += (e >> 7) & 1;
            s.k64 += (e >> 8) & 1;
            s.k16 += wide;
            s.scan += (e >> 10) & 1;
            s.idx += idx;
            s.mma_win += mma && win;
            s.mma_fp += mma && fp;
            s.win_fp += win && fp;
            s.idx_k16 += idx && wide;
            s.hazards += (e >> 22) & 1;
            s.wb += (e >> 23) & 1;
            s.completed += (e >> 24) & 1;
            if (!s.first && (e & (256 | 1024))) s.first = time;
            if ((e & 4096) && d.addr_o[h] >= MSA_OUT_BF16 && d.addr_o[h] < MSA_OUT_END)
                s.last = time;
            if (issue) {
                s.pc[w] = pc;
                const auto& label = symbols[(pc & (CodeBytes - 1)) / 4];
                if (!label.empty())
                    std::cout << "E " << time << ' ' << h << ' ' << w << ' ' << label << ' '
                              << s.issue << ' ' << s.fp << ' ' << s.k64 << ' ' << s.k16 << ' '
                              << s.scan << ' ' << s.idx << ' ' << s.hazards << ' ' << s.wb
                              << ' ' << s.mma_win << ' ' << s.mma_fp << ' ' << s.win_fp << '\n';
                if (trace) std::cout << "I " << time << ' ' << h << ' ' << w << ' '
                                     << std::hex << pc << ' ' << d.value_o[h] << std::dec << '\n';
            }
        }
        if (d.first_err_o || !(time % 250000)) {
            std::cerr << "tick " << time << " error " << unsigned(d.first_err_o) << " addr "
                      << std::hex << d.err_addr_o << " pc";
            for (const auto& s : stats) for (auto pc : s.pc) std::cerr << ' ' << pc;
            std::cerr << std::dec << '\n';
            std::cout.flush();
        }
        if (d.first_err_o) throw std::runtime_error("cluster fault");
    }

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
        d.m_axi_awready = tick % 7 != 1;
        d.m_axi_wready = tick % 3 != 2;
        if (!d.m_axi_rvalid) {
            const auto it = std::find_if(r.begin(), r.end(),
                                         [&](const Completion& c){ return c.due <= tick; });
            if (it != r.end()) {
                d.m_axi_rvalid = 1;
                d.m_axi_rid = it->id;
                d.m_axi_rresp = 0;
                std::memcpy(&d.m_axi_rdata[0], it->data.data(), 64);
                r.erase(it);
            }
        }
        if (!d.m_axi_bvalid && !b.empty() && b.front().due <= tick) {
            d.m_axi_bvalid = 1;
            d.m_axi_bid = b.front().id;
            d.m_axi_bresp = 0;
            b.pop_front();
        }
        d.eval();
        bool got_r = d.m_axi_rvalid && d.m_axi_rready;
        bool got_b = d.m_axi_bvalid && d.m_axi_bready;
        if (d.core_run_en_i) monitor();
        if (got_r) read_bytes += 64;
        if (d.m_axi_arvalid && d.m_axi_arready) {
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
                require(addr >= MSA_IDS_OUT && addr < MSA_OUT_END, "Stray AXI write");
                memory[addr] = w.front().bytes[i];
            }
            b.push_back({aw.front().id, tick + 5, {}});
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
        start = tick;
        d.core_run_en_i = 1;
        for (uint64_t i = 0; i < timeout + 5000 && !d.cluster_done_o; ++i) cycle();
        require(d.cluster_done_o, "Cluster did not drain");
        require(aw.empty() && w.empty() && r.empty() && b.empty() && !d.m_axi_rvalid &&
                !d.m_axi_bvalid && d.l2_drained_o, "Done with live AXI traffic");
        d.core_run_en_i = 0;
        cycle();
    }

public:
    Bytes memory;
    Driver() {
        d.rst_n = d.launch_clear_i = d.core_run_en_i = d.iram_preload_we_i = 0;
        d.native_rank_pc_i = 0;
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

    void run(const std::string& image, const std::string& fixture,
             const std::string& dest, unsigned ctas) {
        trace = std::getenv("TRACE_ISSUE") != nullptr;
        memory = read_file(fixture + "/input.bin", DdrBytes);
        std::ifstream names(image + "/kernel.nm");
        require(bool(names), "Missing kernel.nm");
        uint64_t address;
        std::string type, name;
        while (names >> std::hex >> address >> type >> name) {
            if (type == "T" && name == "msa_rank_store")
                d.native_rank_pc_i = static_cast<uint32_t>(address);
            else if (type == "T" && name.rfind("msa_", 0) == 0)
                symbols[(address & (CodeBytes - 1)) / 4] = name;
        }
        auto timeout = std::getenv("MSA_TIMEOUT");
        launch(read_file(image + "/code.bin", CodeBytes), ctas,
               timeout ? std::stoull(timeout) : 4000000000ULL);
        std::cout << "TOTAL " << d.elapsed_cycles_o << ' ' << read_bytes << ' ' << write_bytes
                  << ' ' << d.l2_hit_cnt_o << ' ' << d.l2_miss_cnt_o << '\n';
        std::ofstream copies_txt(dest + "/copies.txt");
        require(bool(copies_txt), "Failed opening copies.txt");
        for (unsigned h = 0; h < CORES; ++h) {
            const auto& s = stats[h];
            std::cout << "O " << h << ' ' << s.worker_fp << ' ' << s.worker_dot << ' '
                      << s.worker_win << ' ' << s.triple << ' ' << s.scan_wide << '\n';
            auto dump = [&](const char* prefix, const std::vector<uint32_t>& values) {
                std::ofstream file(dest + "/" + prefix + std::to_string(h) + ".bin", std::ios::binary);
                if (!values.empty())
                    file.write(reinterpret_cast<const char*>(values.data()), values.size() * 4);
                require(bool(file), "Probe dump failed");
            };
            dump("scores", s.scores);
            dump("copies", s.copies);
            for (size_t i = 0; i + 1 < s.copies.size(); i += 2) {
                const uint32_t addr = s.copies[i];
                const uint32_t packed = s.copies[i + 1];
                copies_txt << h << " 0x" << std::hex << addr << std::dec << ' '
                           << (packed >> 10) << ' ' << (packed & 0x3ffu) << '\n';
            }
            require(s.fp == s.completed, "FP completions after drain");
            std::cout << "H " << h << ' ' << s.issue << ' ' << s.fp << ' ' << s.mma << ' '
                      << s.window << ' ' << s.dxa << ' ' << s.k64 << ' ' << s.k16 << ' '
                      << s.scan << ' ' << s.idx << ' ' << s.mma_win << ' ' << s.mma_fp << ' '
                      << s.win_fp << ' ' << s.idx_k16 << ' ' << s.hazards << ' ' << s.wb
                      << ' ' << s.first << ' ' << s.last << '\n';
        }
        const uint32_t* perf = &d.perf_counters_o[0];
        const uint32_t* idx_tot = &d.idx_totals_o[0];
        const uint32_t* idx_snap = &d.idx_snapshot_o[0];
        const uint32_t* l2_idx = &d.l2_idx_perf_o[0];
        for (unsigned h = 0; h < CORES; ++h) {
            std::cout << "PERF " << h;
            for (unsigned i = 0; i < 18; ++i) std::cout << ' ' << perf[h * 18 + i];
            std::cout << '\n';
            std::cout << "IT " << h;
            for (unsigned i = 0; i < 48; ++i) std::cout << ' ' << idx_tot[h * 48 + i];
            std::cout << '\n';
            std::cout << "IS " << h;
            for (unsigned i = 0; i < 68; ++i) std::cout << ' ' << idx_snap[h * 68 + i];
            std::cout << '\n';
        }
        std::cout << "L2I";
        for (unsigned i = 0; i < 26; ++i) std::cout << ' ' << l2_idx[i];
        std::cout << '\n';
        std::ofstream out(dest + "/output.bin", std::ios::binary);
        require(bool(out.write(reinterpret_cast<const char*>(memory.data()), memory.size())),
                "Output write failed");
    }
};
}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 5, "usage: Vtb_msa IMAGE FIXTURE RUN CTAS_PER_CORE");
        Verilated::commandArgs(argc, argv);
        Verilated::threadContextp()->threads(1);
        Driver().run(argv[1], argv[2], argv[3], std::stoul(argv[4]));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

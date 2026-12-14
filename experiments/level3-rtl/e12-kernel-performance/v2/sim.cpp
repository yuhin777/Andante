// Cycle driver for the production XRT pins. All non-pin signals are read-only.
#include "Vtb_v2.h"
#include "toggles.h"
#ifdef DOTS3
#include "dots3/layout.h"
#else
#include "layout.h"
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;
using Line = std::array<uint8_t,64>;
using Clock = std::chrono::steady_clock;
using Tick = uint64_t;
namespace fs = std::filesystem;
constexpr Tick Code = 0x170000000ULL, Data = 0x240000000ULL;
constexpr unsigned Memory = REQUEST_COUNT * REQUEST_BYTES, Program = 32768;
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
Bytes read_image(const fs::path& path, size_t size) {
    Bytes bytes(size);
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), size) || in.peek() != EOF)
        throw std::runtime_error("Wrong image size or missing " + path.string());
    return bytes;
}
template<class T> void save(const fs::path& path, const std::vector<T>& v) {
    std::ofstream out(path, std::ios::binary);
    if (!out.write(reinterpret_cast<const char*>(v.data()), sizeof(T)*v.size()))
        throw std::runtime_error("Write failed " + path.string());
}
struct Response { unsigned id; Tick due; Line data; bool error = false; };
struct Address { unsigned id; unsigned offset; };
struct Payload { Line data; uint64_t mask; };
struct Trace {
    std::vector<uint32_t> dots, ranks, ids, copies, loads, maploads, main, masses;
    uint32_t mass[8][16]{};
    unsigned field = 0;
    std::deque<uint32_t> lows;
    uint32_t tile[8][16]{};
    unsigned beat = 0;
    void native(uint64_t data, unsigned meta) {
        unsigned col = beat / 16 * 4 + ((meta >> 12) & 3), row = ((meta >> 10) & 3) * 2;
        require(col == beat/4 && row == (beat%4)*2, "K64 lane issue order");
        tile[row][col] = uint32_t(data);
        tile[row+1][col] = uint32_t(data >> 32);
        if (++beat == 64) {
            for (auto& r : tile) dots.insert(dots.end(), r, r+16);
            beat = 0;
        }
    }
    void finish(const fs::path& dir, unsigned c) const {
        require(lows.empty() && beat == 0, "Partial dot stream");
        std::string name = std::to_string(c) + ".bin";
        save(dir/("dots"+name), dots);
        save(dir/("ranks"+name), ranks);
        save(dir/("ids"+name), ids);
        save(dir/("copies"+name), copies);
        save(dir/("loads"+name), loads);
        save(dir/("maploads"+name), maploads);
        save(dir/("main"+name), main);
        require(field == 0, "Partial masses");
        save(dir/("masses"+name), masses);
    }
};
struct Counters {
    Tick start = 0, last = 0, busy = 0, issue = 0, useful = 0, wait = 0, merge = 0;
    Tick group_start = 0, groups = 0, service = 0, simultaneous = 0, concurrent = 0;
    Tick event[32]{}, state[12]{}, warp[8]{}, v2[32]{}, bytes[5]{};
    Tick banks[5][32]{};
};

class Host {
    Vtb_v2 d;
    Bytes code, mem;
    std::deque<Response> r, b;
    std::deque<Address> aw;
    std::deque<Payload> w;
    Tick tick = 0, limit = 0, deadline;
    ToggleWindow activity;
    Tick reads = 0, writes = 0, preload = 0, ar_wait = 0, aw_wait = 0, w_wait = 0;
    Tick payload = 0, r_wait = 0, b_wait = 0;
    Tick r_pending = 0, b_pending = 0, l2[18]{};
    std::array<Trace,2> trace;
    std::array<Counters,2> counts{};
    std::array<std::string,Program/4> symbols;
    fs::path input, output;
    std::string launch_name;
    bool native, index_only;
    unsigned rows = SUFFIX_ROWS, k = INDEX_TOPK, requests = REQUEST_COUNT;
    unsigned sent_lines = 0;
    // Optional passive sample of three complete paired tiles on core 0.
    // The PC is an issue marker only when bit 9 of events is set.
    std::ofstream sample;
    unsigned sample_tiles = 0;
    void monitor() {
        for (unsigned i = 0; i < 18; ++i) l2[i] += (d.l2_o >> i) & 1;
        for (int c = 0; c < 2; ++c) {
            const unsigned event = d.events_o[c], dot = d.dot_o[c], copy = d.copy_o[c];
            if (!c && sample.is_open() && sample_tiles < 4) {
                if ((event & 512) && symbols[(d.pc_o[c] >> 2) & 8191] == "csa_gather")
                    ++sample_tiles;
                if (sample_tiles && sample_tiles < 4)
                    sample << launch_name << ' ' << tick << ' ' << d.pc_o[c] << ' '
                           << event << ' ' << d.v2_o[c] << ' ' << d.sm_rd_o[c] << ' '
                           << d.sm_wr_o[c] << ' ' << d.tm_rd_o[c] << ' ' << d.tm_wr_o[c]
                           << ' ' << d.d_grant_o[c] << ' ' << d.bytes_o[c] << '\n';
            }
            auto& h = counts[c];
            auto& t = trace[c];
            for (unsigned i = 9; i < 32; ++i) h.event[i] += (event >> i) & 1;
            ++h.state[event & 15];
            for (unsigned i = 0; i < 32; ++i) h.v2[i] += (d.v2_o[c] >> i) & 1;
            const unsigned banks[]{d.sm_rd_o[c],d.sm_wr_o[c],d.tm_rd_o[c],d.tm_wr_o[c],d.d_grant_o[c]};
            for (unsigned i = 0; i < 5; ++i)
                for (unsigned bits=banks[i]; bits; bits &= bits-1) ++h.banks[i][__builtin_ctz(bits)];
            const auto sizes = d.bytes_o[c];
            h.bytes[0] += sizes & 511;
            h.bytes[1] += (sizes >> 9) & 511;
            h.bytes[2] += (sizes >> 18) & 63;
            h.bytes[3] += (sizes >> 24) & 15;
            h.bytes[4] += sizes >> 28;
            if (dot & 0x8000) {
                t.main.push_back(uint32_t(d.main_o[c]));
                t.main.push_back(uint32_t(d.main_o[c] >> 32));
            }
            unsigned meta = d.mass_meta_o[c], base = (meta >> 4) & 511;
            if ((meta >> 13) && base >= 64 && base < (k == 2048 ? 96u : 128u)) {
                require(t.field == (meta & 15), "Unexpected ST16 column");
                for (unsigned l = 0; l < 8; ++l) t.mass[l][t.field] = d.mass_o[c][l];
                if (++t.field == 16) {
                    for (auto& row : t.mass) t.masses.insert(t.masses.end(),row,row+16);
                    t.field = 0;
                }
            }
            for (unsigned l = 0; l < 8; ++l) if (d.map_o[c] & (1u<<l)) {
                unsigned addr = d.load_addr_o[c][l], local = addr % REQUEST_BYTES;
                if (local >= LOCAL_MAP && local < SINK) t.maploads.push_back(addr);
            }
            if (d.load_o[c]) {
                for (unsigned l = 0; l < 8; ++l) if (d.load_o[c] & (1u<<l)) {
                    unsigned addr = d.load_addr_o[c][l];
                    const auto local = addr % REQUEST_BYTES;
                    if (local >= LOCAL_KV && local < QUERY) t.loads.push_back(addr);
                }
            }
            if (copy >> 19) {
                t.copies.push_back(d.copy_addr_o[c]);
                t.copies.push_back(copy & 0x7ffff);
            }
            if (dot & 0x4000) t.native(d.native_o[c],dot);
            if (dot & 512) {
                require(!t.lows.empty(), "High half without low half");
                t.dots.push_back(t.lows.front());
                t.dots.push_back(d.high_o[c]);
                t.lows.pop_front();
            }
            if (dot & 256) t.lows.push_back(d.low_o[c]);
            if (dot & 128) t.ranks.push_back(d.rank_o[c]);
            if (dot & 1) {
                if (!h.busy++) h.start = tick;
                h.last = tick;
                h.simultaneous += (d.v2_o[c] & 3) != 0;
            }
            h.concurrent += (dot & 64) && (d.v2_o[c] & 3);
            h.useful += (dot >> 6) & 1;
            h.issue += (dot >> 5) & 1;
            h.merge += (dot >> 4) & 1;
            h.wait += (dot >> 3) & 1;
            if (dot & 4) h.group_start = tick;
            if (dot & 2) {
                Tick service = tick + 1 - h.group_start;
                require(service == 2170 || service == 1146, "Group timing");
                ++h.groups;
                h.service += service;
            }
            if ((event >> 9) & 1) {
                const unsigned warp = (event >> 6) & 7;
                const auto& sym = symbols[(d.pc_o[c] >> 2) & 8191];
                ++h.warp[warp];
                if (sym.empty()) continue;
                // Multi-tile issuers can retry for millions of clocks. Count
                // all instructions and use the admission event for progress.
                if (rows > 4 && sym == "submit") continue;
                std::cout << "PC " << launch_name << ' ' << c << ' ' << tick << ' ' << sym
                          << ' ' << h.event[12] << ' ' << h.event[11] << ' ' << h.event[9]
                          << ' ' << h.event[21] << ' ' << h.event[17] << ' ' << h.event[18]
                          << ' ' << h.event[16] << ' ' << warp << ' ' << h.v2[1] << '\n';
                // Cycle-free observation after the native list fence. No SMEM port request.
                if (warp == 0 && sym == "csa_selected") {
                    for (unsigned i = 0; i < k/32; ++i) {
                        d.list_line_i = i;
                        d.eval();
                        const auto* line = &d.list_o[c][0];
                        t.ids.insert(t.ids.end(), line, line+32);
                    }
                }
            }
        }
    }
    static unsigned offset(Tick addr) {
        require(addr >= Data && addr < Data + Memory && !(addr & 63), "DDR address");
        return unsigned(addr - Data);
    }
    void cycle() {
        require(tick < limit, "Simulation watchdog");
        d.ap_clk = 0;
        d.m_axi_gmem_arready = tick % 5 != 0;
        d.m_axi_gmem_awready = tick % 7 != 1;
        d.m_axi_gmem_wready = tick % 3 != 2;
        if (!d.m_axi_gmem_rvalid && !r.empty()) {
            auto it = std::find_if(r.begin(),r.end(),[&](auto& x){return x.due <= tick;});
            if (it != r.end()) {
                d.m_axi_gmem_rvalid = 1;
                d.m_axi_gmem_rid = it->id;
                d.m_axi_gmem_rresp = it->error ? 2 : 0;
                std::memcpy(&d.m_axi_gmem_rdata[0],it->data.data(),64);
                r.erase(it);
            }
        }
        if (!d.m_axi_gmem_bvalid && !b.empty()) {
            auto it = std::find_if(b.begin(),b.end(),[&](auto& x){return x.due <= tick;});
            if (it != b.end()) {
                d.m_axi_gmem_bvalid = 1;
                d.m_axi_gmem_bid = it->id;
                d.m_axi_gmem_bresp = it->error ? 2 : 0;
                b.erase(it);
            }
        }
        d.eval();
        if (d.ap_rst_n) activity.sample(tick);
        if (d.run_o) monitor();
        const bool read = d.m_axi_gmem_rvalid && d.m_axi_gmem_rready;
        const bool resp = d.m_axi_gmem_bvalid && d.m_axi_gmem_bready;
        const bool ctrl_aw = d.s_axi_control_awvalid && d.s_axi_control_awready;
        const bool ctrl_w = d.s_axi_control_wvalid && d.s_axi_control_wready;
        const bool ctrl_ar = d.s_axi_control_arvalid && d.s_axi_control_arready;
        ar_wait += d.m_axi_gmem_arvalid && !d.m_axi_gmem_arready;
        aw_wait += d.m_axi_gmem_awvalid && !d.m_axi_gmem_awready;
        w_wait += d.m_axi_gmem_wvalid && !d.m_axi_gmem_wready;
        r_pending += !r.empty() || d.m_axi_gmem_rvalid;
        b_pending += !b.empty() || d.m_axi_gmem_bvalid;
        r_wait += d.m_axi_gmem_rvalid && !read;
        b_wait += d.m_axi_gmem_bvalid && !resp;
        if (d.m_axi_gmem_arvalid && d.m_axi_gmem_arready) {
            const Tick a = d.m_axi_gmem_araddr;
            const unsigned id = d.m_axi_gmem_arid;
            require(!d.m_axi_gmem_arlen && d.m_axi_gmem_arsize == 6 &&
                    d.m_axi_gmem_arburst == 1 && !(a&63), "AXI AR");
            Response entry{id, tick + 3 + (id*7)%11, {}};
            if (a >= Code && a < Code+Program) {
                require(a == Code + preload, "Unexpected IRAM preload");
                std::memcpy(entry.data.data(),code.data()+(a-Code),64);
                preload += 64;
            } else {
                std::memcpy(entry.data.data(),mem.data()+offset(a),64);
                reads += 64;
            }
            r.push_back(entry);
        }
        if (d.m_axi_gmem_awvalid && d.m_axi_gmem_awready) {
            require(!d.m_axi_gmem_awlen && d.m_axi_gmem_awsize == 6 &&
                    d.m_axi_gmem_awburst == 1, "AXI AW");
            aw.push_back({d.m_axi_gmem_awid,offset(d.m_axi_gmem_awaddr)});
        }
        if (d.m_axi_gmem_wvalid && d.m_axi_gmem_wready) {
            require(d.m_axi_gmem_wlast && d.m_axi_gmem_wstrb, "AXI W");
            Payload entry{{},d.m_axi_gmem_wstrb};
            std::memcpy(entry.data.data(),&d.m_axi_gmem_wdata[0],64);
            w.push_back(entry);
            writes += 64;
            payload += __builtin_popcountll(entry.mask);
        }
        if (!aw.empty() && !w.empty()) {
            auto a = aw.front();
            for (int i=0; i<64; ++i)
                if ((w.front().mask >> i)&1) mem[a.offset+i] = w.front().data[i];
            ++sent_lines;
            b.push_back({a.id,tick + 5 + (a.id*11)%23,{},false});
            aw.pop_front();
            w.pop_front();
        }
        d.ap_clk = 1;
        d.eval();
        if (read) d.m_axi_gmem_rvalid = 0;
        if (resp) d.m_axi_gmem_bvalid = 0;
        if (ctrl_aw) d.s_axi_control_awvalid = 0;
        if (ctrl_w) d.s_axi_control_wvalid = 0;
        if (ctrl_ar) d.s_axi_control_arvalid = 0;
        ++tick;
        if (!(tick % 250000))
            std::cerr << "progress " << launch_name << " tick=" << tick << " pc=" << std::hex
                      << d.pc_o[0] << "," << d.pc_o[1] << std::dec << " reads=" << reads
                      << " writes=" << writes << '\n';
    }
    void write_reg(unsigned addr, uint32_t value, bool reject=false) {
        d.s_axi_control_awaddr = addr;
        d.s_axi_control_wdata = value;
        d.s_axi_control_wstrb = 15;
        d.s_axi_control_awvalid = d.s_axi_control_wvalid = 1;
        do cycle(); while (!d.s_axi_control_bvalid);
        require(d.s_axi_control_bresp == (reject ? 2 : 0), "AXI-Lite write response");
        cycle();
    }
    uint32_t read_reg(unsigned addr) {
        d.s_axi_control_araddr = addr;
        d.s_axi_control_arvalid = 1;
        do cycle(); while (!d.s_axi_control_rvalid);
        require(!d.s_axi_control_rresp, "AXI-Lite read response");
        auto result = d.s_axi_control_rdata;
        cycle();
        return result;
    }
    void configure(unsigned addr, Tick value) {
        write_reg(addr,uint32_t(value));
        write_reg(addr+4,value>>32);
    }
    void print_counters(Tick begin, Tick done) {
        std::cout << "JOIN " << launch_name << ' ' << begin << ' ' << done << ' ' << tick
                  << ' ' << preload << ' ' << reads << ' ' << writes << ' ' << ar_wait
                  << ' ' << aw_wait << ' ' << w_wait << ' ' << r_pending << ' ' << b_pending;
        for (auto n : l2) std::cout << ' ' << n;
        std::cout << '\n';
        std::cout << "AXI " << launch_name << ' ' << payload << ' ' << r_wait << ' ' << b_wait
                  << ' ' << counts[0].concurrent << ' ' << counts[1].concurrent << '\n';
        for (int c = 0; c < 2; ++c) {
            auto& h = counts[c];
            std::cout << "HART " << launch_name << ' ' << c << ' ' << h.start << ' ' << h.last
                      << ' ' << h.busy << ' ' << h.issue << ' ' << h.useful << ' ' << h.wait
                      << ' ' << h.merge << ' ' << h.groups << ' ' << h.service << ' ' << h.simultaneous;
            for (int i = 9; i < 32; ++i) std::cout << ' ' << h.event[i];
            std::cout << "\nSTATE " << launch_name << ' ' << c;
            for (auto n : h.state) std::cout << ' ' << n;
            std::cout << "\nV2 " << launch_name << ' ' << c;
            for (auto n : h.v2) std::cout << ' ' << n;
            for (auto n : h.bytes) std::cout << ' ' << n;
            for (auto n : h.warp) std::cout << ' ' << n;
            for (unsigned i = 0; i < 5; ++i) {
                std::cout << "\nBANK " << launch_name << ' ' << c << ' ' << i;
                for (unsigned j=0; j<(i<2 ? 32u : 16u); ++j) std::cout << ' ' << h.banks[i][j];
            }
            std::cout << '\n';
        }
        std::cout.flush();
    }
    void launch(const std::string& name, unsigned rows, unsigned expect = 0) {
        launch_name = name;
        sample_tiles = 0;
        code = read_image(input/name/"code.bin",Program);
        symbols.fill("");
        std::ifstream nm(input/name/"kernel.nm");
        std::string line, sym;
        while (std::getline(nm,line)) {
            std::istringstream record(line);
            uint64_t address;
            char type;
            if (record >> std::hex >> address >> type >> sym && type == 'T' &&
                (sym.rfind("csa_",0) == 0 || sym == "submit") && sym != "csa_mma_block")
                symbols.at((address - 0x80000000)/4) = sym;
        }
        const auto start = tick;
        limit = tick + deadline + 50000;
        counts = {};
        sent_lines = 0;
        payload = r_wait = b_wait = 0;
        reads = writes = preload = ar_wait = aw_wait = w_wait = r_pending = b_pending = 0;
        std::fill(std::begin(l2),std::end(l2),0);
        write_reg(0x28,native ? this->rows/2 : 1);
        if (FOLDED && !native) write_reg(0x2c,rows);
        write_reg(0,1);
        while (!d.done_o) cycle();
        const auto done = tick;
        require(aw.empty() && w.empty() && r.empty() && b.empty() &&
                !d.m_axi_gmem_rvalid && !d.m_axi_gmem_bvalid, "Unfinished AXI traffic");
        auto status = read_reg(0);
        while ((status & 6) != 6) status = read_reg(0);
        const auto err = read_reg(0x38);
        const auto drain = read_reg(0x3c);
        if (err != expect) {
            std::cerr << "Launch failure " << name << " code/core=" << err << " at "
                      << tick << " address=" << std::hex << read_reg(0x40)
                      << " PC=" << d.pc_o[0] << "," << d.pc_o[1] << std::dec << '\n';
            throw std::runtime_error("Failed launch");
        }
        // Failed launches reset the PCs instead of parking them at the exit.
        const unsigned required = err ? 0x30300 : 0x30303;
        require((status & 6) == 6 && (drain & required) == required, "Publication before drain");
        require(preload == Program, "Incomplete IRAM preload");
        print_counters(start, done);
    }
public:
    Host(fs::path in, fs::path out, Tick timeout) : deadline(timeout), input(in), output(out) {}
    void run(const std::string& mode, bool scan_only) {
        native = mode == "native";
        index_only = scan_only;
        require(!index_only || mode != "mixed", "Mixed replay requires both consumers");
        require(FOLDED ? (mode == "serial" || mode == "mixed") : native, "Wrong configuration");
        if (std::getenv("OB4_SCHEDULE_TRACE")) {
            sample.open(output/"schedule.txt");
            require(sample.good(), "Opening schedule trace");
        }
        mem = read_image(input/"input.bin",Memory);
        auto wall = Clock::now();
        limit = 10000;
        d.ap_rst_n = 0;
        d.s_axi_control_arvalid = d.s_axi_control_awvalid = d.s_axi_control_wvalid = 0;
        d.s_axi_control_rready = d.s_axi_control_bready = 1;
        d.m_axi_gmem_bvalid = d.m_axi_gmem_rvalid = 0;
        d.m_axi_gmem_rresp = d.m_axi_gmem_bresp = 0;
        d.m_axi_gmem_rlast = 1;
        d.list_line_i = 0;
        for (int i = 0; i < 4; ++i) cycle();
        activity.bind(d);
        d.ap_rst_n = 1;
        tick = 0;
        require((read_reg(0x64)>>30) == FOLDED, "Incorrect image capability");
        configure(0x10,Code);
        configure(0x18,Data);
        configure(0x20,Memory);
        configure(0x30,deadline);
        if (native) {
            const std::string prefix = "native";
            launch(prefix+"A",0);
            if (requests == 2) launch(prefix+"B",0);
        } else {
            launch("scanA",rows);
            if (mode == "mixed" && !index_only) {
                launch("mixed",rows);
            } else {
                if (!index_only) launch("attendA",0);
                if (requests == 2) launch("scanB",rows);
            }
            if (!index_only) launch("attendB",0);
        }
        const double seconds = std::chrono::duration<double>(Clock::now()-wall).count();
        std::cout << "TOTAL " << mode << ' ' << tick << ' ' << seconds << '\n';
        save(output/"output.bin",mem);
        for (int c=0; c<2; ++c) trace[c].finish(output,c);
        activity.finish(output/"activity.tsv", tick);
        if (sample.is_open()) {
            sample.close();
            require(sample.good(), "Writing schedule trace");
        }
        d.final();
    }
};
} // namespace

int main(int argc, char** argv) {
    try {
        Verilated::commandArgs(argc,argv);
        require(argc == 5 || argc == 6, "Vtb_v2 INPUT OUT MODE index|full [deadline]");
        require(fs::create_directories(argv[2]), "Output directory must be new");
        const Tick deadline = argc == 6 ? std::stoull(argv[5]) : 500000000ULL;
        require(std::string(argv[4]) == "index" || std::string(argv[4]) == "full", "Invalid scope");
        auto host = std::make_unique<Host>(argv[1],argv[2],deadline);
        host->run(argv[3],std::string(argv[4]) == "index");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

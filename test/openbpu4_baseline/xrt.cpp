// Boot the smoke image through the packaged kernel's AXI pins. The host
// checker compares the complete drained DDR dump against cluster simulation.
#include "Vopenbpu4_xrt.h"
#include "../../integration/openbpu4/baseline/u250/registers.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ob4_csr;
using Bytes = std::vector<uint8_t>;
constexpr uint64_t Code = 0x170000000ULL, Data = 0x240000000ULL;
constexpr unsigned Limit = 1000000;

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

void load(Bytes& bytes, const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    check(in.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) && in.peek() == EOF,
          "Missing or wrong size for " + path);
}

class Host {
    Vopenbpu4_xrt d;
    Bytes code = Bytes(32768), ddr = Bytes(16 << 20);
    unsigned tick = 0, preload = 0, reads = 0, writes = 0;
    bool aw = false, w = false;
    uint64_t address = 0, mask = 0;
    uint8_t line[64]{};
    unsigned bid = 0, response = 0;

    void cycle() {
        check(++tick < Limit + 20000, "XRT timeout");
        // One outstanding transfer per direction. AW and W can arrive in either
        // order. Keep R and B stable until the kernel accepts them.
        d.ap_clk = 0;
        d.m_axi_gmem_arready = !d.m_axi_gmem_rvalid && tick % 5;
        d.m_axi_gmem_awready = !aw && !response && tick % 3;
        d.m_axi_gmem_wready = !w && !response && tick % 4;
        d.m_axi_gmem_bvalid = response && tick >= response;
        d.m_axi_gmem_bid = bid;
        d.eval();
        const bool ar = d.m_axi_gmem_arvalid && d.m_axi_gmem_arready;
        const bool r = d.m_axi_gmem_rvalid && d.m_axi_gmem_rready;
        const bool b = d.m_axi_gmem_bvalid && d.m_axi_gmem_bready;
        const auto addr = d.m_axi_gmem_araddr;
        const auto rid = d.m_axi_gmem_arid;
        if (ar)
            check(!d.m_axi_gmem_arlen && d.m_axi_gmem_arsize == 6 &&
                  d.m_axi_gmem_arburst == 1 && !(addr & 63), "Invalid AXI read");
        if (d.m_axi_gmem_awvalid && d.m_axi_gmem_awready) {
            address = d.m_axi_gmem_awaddr - Data;
            check(!d.m_axi_gmem_awlen && d.m_axi_gmem_awsize == 6 &&
                  d.m_axi_gmem_awburst == 1 && !(address & 63) && address < ddr.size(),
                  "Invalid AXI write");
            bid = d.m_axi_gmem_awid;
            aw = true;
        }
        if (d.m_axi_gmem_wvalid && d.m_axi_gmem_wready) {
            mask = d.m_axi_gmem_wstrb;
            check(d.m_axi_gmem_wlast && mask, "Invalid AXI write data");
            std::memcpy(line, &d.m_axi_gmem_wdata[0], 64);
            ++writes;
            w = true;
        }
        if (aw && w) {
            for (unsigned i = 0; i < 64; ++i) {
                if (mask >> i & 1) ddr[address + i] = line[i];
            }
            aw = w = false;
            response = tick + 7;
        }
        const bool ctrl_aw = d.s_axi_control_awvalid && d.s_axi_control_awready;
        const bool ctrl_w = d.s_axi_control_wvalid && d.s_axi_control_wready;
        const bool ctrl_ar = d.s_axi_control_arvalid && d.s_axi_control_arready;
        d.ap_clk = 1;
        d.eval();
        if (ctrl_aw) d.s_axi_control_awvalid = 0;
        if (ctrl_w) d.s_axi_control_wvalid = 0;
        if (ctrl_ar) d.s_axi_control_arvalid = 0;
        if (b) response = 0;
        if (r) d.m_axi_gmem_rvalid = 0;
        if (ar) {
            const uint8_t* source;
            if (preload < code.size()) {
                check(!rid && addr == Code + preload, "Wrong preload address or ID");
                source = code.data() + preload;
                preload += 64;
            } else {
                check(addr - Data < ddr.size(), "Read outside data buffer");
                source = ddr.data() + (addr - Data);
                ++reads;
            }
            std::memcpy(&d.m_axi_gmem_rdata[0], source, 64);
            d.m_axi_gmem_rid = rid;
            d.m_axi_gmem_rvalid = 1;
        }
    }

    void write(unsigned offset, uint32_t value) {
        d.s_axi_control_awaddr = offset;
        d.s_axi_control_wdata = value;
        d.s_axi_control_wstrb = 15;
        // Alternate which half leads by a cycle.
        d.s_axi_control_awvalid = !(offset & 4);
        d.s_axi_control_wvalid = !!(offset & 4);
        cycle();
        if (offset & 4) d.s_axi_control_awvalid = 1;
        else d.s_axi_control_wvalid = 1;
        while (!d.s_axi_control_bvalid) cycle();
        check(!d.s_axi_control_bresp, "CSR write failed at " + std::to_string(offset));
        cycle();
    }

    uint32_t read(unsigned offset) {
        d.s_axi_control_araddr = offset;
        d.s_axi_control_arvalid = 1;
        while (!d.s_axi_control_rvalid) cycle();
        check(!d.s_axi_control_rresp, "CSR read failed at " + std::to_string(offset));
        const uint32_t value = d.s_axi_control_rdata;
        cycle();
        return value;
    }

    uint64_t read64(unsigned offset) {
        const auto lo = read(offset);
        return lo | (uint64_t(read(offset + 4)) << 32);
    }

    void configure(unsigned offset, uint64_t value) {
        write(offset, uint32_t(value));
        write(offset + 4, value >> 32);
        check(read64(offset) == value, "Configuration readback mismatch");
    }

    void counters(unsigned c) {
        std::array<uint32_t, NativeWords> total{}, last{};
        for (unsigned i = 0; i < NativeWords; ++i) {
            total[i] = read(native(c) + 4*i);
            last[i] = read(native(c) + NativeLast + 4*i);
        }
        check(total[0] == 2 && last[0] == 1, "CTA count or snapshot mismatch");
        check(total[1] == 1 && total[2] == 8 && total[3] == 4 && total[4] == 1 &&
              total[5] == 32 && !total[6] && total[7] == 16 && total[8] == 4 &&
              total[9] == 1 && total[10] == 512 && total[11] == 11 && !total[12] &&
              total[13] == 1 && total[14] == 10 && !total[15] && !total[16] && total[17] > 0,
              "Smoke native total counter mismatch");
        check(!last[1] && !last[2] && !last[3] && !last[4] && !last[5] && !last[6] &&
              !last[7] && last[8] == 1 && !last[9] && !last[10] && last[11] == 1 &&
              !last[12] && !last[13] && last[14] == 1 && !last[15] && !last[16] && !last[17],
              "Smoke native snapshot counter mismatch");
        if (!TEST_IDX) return;
        for (unsigned i = 0; i < IdxCounters; ++i)
            check(read64(idx(c) + 8*i) == (i == 8 ? total[5] : 0),
                  "Unexpected IDX total in smoke");
        for (unsigned i = 0; i < IdxSnapshotFields; ++i)
            check(!read64(idx(c) + IdxLast + 8*i), "Unexpected IDX snapshot in smoke");
    }

    void cache() {
        const unsigned hits = read(Hits), misses = read(Misses);
        const unsigned tma = read(TmaHits), l1d = read(L1dHits);
        check(misses == reads && !tma && hits == l1d && misses >= 16, "Smoke L2 counters");
        if (!TEST_IDX) return;
        std::array<uint64_t, L2Counters> p{};
        for (unsigned i = 0; i < p.size(); ++i) p[i] = read64(L2 + 8*i);
        // A single installation can also serve every coalesced client.
        // Each extra fill grant must serve at least one pending destination.
        check(p[0] == l1d && !p[1] && !p[2] && p[0] == hits &&
              p[3] + p[4] == misses && !p[5] && p[10] <= misses + p[6] + p[7] + p[8] &&
              p[9] == misses && p[11] == 64 * reads && p[12] == 64 * writes,
              "L2 totals or bus traffic");
        check(p[1] + p[4] + p[7] == 16 && p[2] + p[5] + p[8] == 0, "L2 source requests");
    }

public:
    Host() {
        d.ap_rst_n = 0;
        d.s_axi_control_awvalid = d.s_axi_control_wvalid = d.s_axi_control_arvalid = 0;
        d.s_axi_control_bready = d.s_axi_control_rready = 1;
        d.m_axi_gmem_rvalid = d.m_axi_gmem_rresp = d.m_axi_gmem_bresp = 0;
        d.m_axi_gmem_rlast = 1;
        cycle();
        cycle();
        d.ap_rst_n = 1;
    }
    ~Host() { d.final(); }

    void run(const std::string& dir, const std::string& out) {
        load(code, dir + "/code.bin");
        load(ddr, dir + "/ddr.bin");
        tick = preload = reads = writes = 0;
        const unsigned capability = read(Engines) & HasIdx;
        check(capability == (TEST_IDX ? HasIdx : 0), "IDX capability");
        configure(CodeBuffer, Code);
        configure(DataBuffer, Data);
        configure(DdrBytes, ddr.size());
        configure(Timeout, Limit);
        write(ExpectedCtas, 2);
        write(Control, Start);
        check(!read(Control) && !read(Releases), "Launch did not clear completion");
        while (read(Control) != (Done | Idle | Ready)) {}
        check(!aw && !w && !response && !d.m_axi_gmem_rvalid && preload == code.size(),
              "Incomplete preload or outstanding DDR traffic at done");
        check(!read(Error) && !read64(ErrorAddress) && read(Drain) == 0x30303 &&
              read(Engines) == (capability | 0x1f1f) && read(Releases) == 4, "XRT status");
        if (TEST_IDX) check(!read(FaultCookie) && !read(FaultDetail), "Stale IDX fault");
        const auto elapsed = read64(Elapsed);
        check(elapsed && elapsed < Limit, "Invalid elapsed cycles");
        check(writes > 0, "No DDR writes observed");
        for (unsigned c = 0; c < 2; ++c) {
            counters(c);
            uint64_t atomic_sum = 0;
            std::memcpy(&atomic_sum, &ddr.at(((c + 1) << 16) + 0x5800), sizeof(atomic_sum));
            check(atomic_sum == 0x100000123ULL, "Smoke DDR atomic output mismatch");
        }
        cache();
        std::ofstream dump(out, std::ios::binary);
        dump.write(reinterpret_cast<const char*>(ddr.data()), ddr.size());
        dump.close();
        check(dump.good(), "Failed to write DDR readback");
        std::cout << "PASS XRT smoke cycles " << elapsed << " DDR reads "
                  << reads << " writes " << writes << std::endl;
    }
};
} // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    try {
        check(argc == 3, "usage: Vopenbpu4_xrt IMAGE_DIR OUTPUT_DUMP");
        std::unique_ptr<Host> host(new Host);
        host->run(argv[1], argv[2]);
    } catch (const std::exception& e) {
        std::cerr << "XRT: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

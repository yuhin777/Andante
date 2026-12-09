// Boot both E14 arms through the packaged kernel's AXI pins, without a reset
// between images. The host checker consumes the entire drained DDR aperture.
#include "Vopenbpu4_xrt.h"
#include "../../integration/openbpu4/baseline/u250/registers.h"
#include <array>
#include <bitset>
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
    std::array<std::bitset<192>, 2> written;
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
                if (!(mask >> i & 1)) continue;
                const auto c = (address - 0x800000) >> 20;
                const auto pos = (address & 0xfffff) + i;
                check(c < 2 && pos < 192 && !written[c][pos], "Stray or repeated output byte");
                written[c].set(pos);
                ddr[address + i] = line[i];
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

    void counters(unsigned c, bool diag, uint64_t elapsed) {
        const unsigned baseline[] = {1,49,652,326,48,2048,3072,2560,33,16,41728,33,0,2,1};
        const unsigned diagnostic[] = {1,25,260,130,24,2048,0,1024,10,4,16640,10,0,3,1};
        for (unsigned i = 0; i < NativeWords; ++i) {
            const auto total = read(native(c) + 4*i);
            const auto last = read(native(c) + NativeLast + 4*i);
            if (i < 15) {
                const unsigned expected = diag ? diagnostic[i] : baseline[i];
                check(last == expected && total == 2 * expected, "Native field " + std::to_string(i));
            } else {
                check(diag && i != 17 ? !total && !last : total > last && last,
                      "Overlap or MMA-to-store interval");
            }
        }
        if (!TEST_IDX) return;
        const unsigned expected[] = {1,0,392,392,25088,25088,768,768,2048,0,0,24,0,1,1,1,1};
        std::array<uint64_t, IdxSnapshotFields> s{};
        for (unsigned i = 0; i < s.size(); ++i) {
            s[i] = read64(idx(c) + IdxLast + 8*i);
            if (i >= IdxCounters) {
                check(diag ? s[i] <= elapsed : !s[i], "Invalid timestamp");
                continue;
            }
            const auto total = read64(idx(c) + 8*i);
            if (diag && i >= 17) {
                check(s[i] <= total && total <= elapsed, "Invalid IDX stall count");
            } else {
                const unsigned count = diag ? expected[i] : (i == 8 ? 2048 : i == 9 ? 3072 : 0);
                check(s[i] == count && total == 2 * count, "IDX field " + std::to_string(i));
            }
        }
        if (diag)
            check(s[24] && s[24] < s[25] && s[25] < s[26] && s[25] < s[27] &&
                  s[26] < s[28] && s[27] < s[28] && s[28] < s[29] && s[29] < s[30] &&
                  s[30] < s[31] && s[31] + 1 == s[32] && (!s[33] || s[33] == s[32]),
                  "Invalid IDX timestamp sequence");
    }

    void cache(bool diag) {
        const unsigned hits = read(Hits), misses = read(Misses);
        const unsigned dxa = read(DxaHits), l1d = read(L1dHits);
        check(misses == reads && dxa && hits >= dxa + l1d, "Legacy L2 counters");
        if (!TEST_IDX) {
            check(hits == dxa + l1d, "Unexpected IDX hit");
            return;
        }
        std::array<uint64_t, L2Counters> p{};
        for (unsigned i = 0; i < p.size(); ++i) p[i] = read64(L2 + 8*i);
        // A single installation can also serve every coalesced client.
        // Each extra fill grant must serve at least one pending destination.
        check(p[0] == l1d && p[1] == dxa && p[0]+p[1]+p[2] == hits &&
              p[3]+p[4]+p[5] == misses && p[10] <= misses+p[6]+p[7]+p[8] && p[9] == misses &&
              p[11] == 64 * reads && p[12] == 64 * writes, "L2 totals or bus traffic");
        check(p[0]+p[3]+p[6] == 4 && p[1]+p[4]+p[7] == 4 * (diag ? 260 : 652) &&
              p[2]+p[5]+p[8] == 4 * (diag ? 392 : 0), "L2 source requests");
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

    void run(const std::string& images, const std::string& out, const std::string& name, bool diag) {
        const auto dir = images + "/" + name;
        load(code, dir + "/code.bin");
        load(ddr, dir + "/ddr.bin");
        tick = preload = reads = writes = 0;
        written = {};
        const unsigned capability = read(Engines) & HasIdx;
        check(capability == (TEST_IDX ? HasIdx : 0) && (!diag || capability), "IDX capability");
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
        for (unsigned c = 0; c < 2; ++c) {
            check(written[c].all(), "Missing output strobe");
            counters(c, diag, elapsed);
        }
        cache(diag);
        std::ofstream dump(out + "/" + name + ".bin", std::ios::binary);
        dump.write(reinterpret_cast<const char*>(ddr.data()), ddr.size());
        dump.close();
        check(dump.good(), "Failed to write DDR readback");
        std::cout << "PASS XRT " << name << " cycles " << elapsed << " DDR reads "
                  << reads << " writes " << writes << std::endl;
    }
};
} // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    try {
        check(argc == 3, "usage: Vopenbpu4_xrt IMAGE_ROOT OUTPUT_DIR");
        std::unique_ptr<Host> host(new Host);
        for (std::string mode : {"shared", "distinct"}) {
            host->run(argv[1], argv[2], mode, false);
            if (TEST_IDX) host->run(argv[1], argv[2], mode + "-idx", true);
        }
    } catch (const std::exception& e) {
        std::cerr << "XRT: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

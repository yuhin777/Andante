// One outstanding beat per direction. Exercise the same driver through the
// Verilated E12 model without using its PC, status or hierarchy probes.
#include "Vtb_folded.h"

class Transport {
    Vtb_folded d;
    Bytes code, data;
    uint64_t tick = 0, address = 0, mask = 0, response = 0;
    unsigned bid = 0, preload = 0;
    uint8_t line[64]{};
    bool aw = false, w = false;

    void step() {
        check(++tick < 500000000, "pin watchdog");
        d.ap_clk = 0;
        d.m_axi_gmem_arready = !d.m_axi_gmem_rvalid && tick % 5;
        d.m_axi_gmem_awready = !aw && !response && tick % 7;
        d.m_axi_gmem_wready = !w && !response && tick % 3;
        d.m_axi_gmem_bvalid = response && tick >= response;
        d.m_axi_gmem_bid = bid;
        d.eval();
        const bool ar = d.m_axi_gmem_arvalid && d.m_axi_gmem_arready;
        const bool r = d.m_axi_gmem_rvalid && d.m_axi_gmem_rready;
        const bool b = d.m_axi_gmem_bvalid && d.m_axi_gmem_bready;
        const auto ra = d.m_axi_gmem_araddr;
        const auto rid = d.m_axi_gmem_arid;
        if (d.m_axi_gmem_awvalid && d.m_axi_gmem_awready) {
            address = d.m_axi_gmem_awaddr - data_address();
            check(!d.m_axi_gmem_awlen && d.m_axi_gmem_awsize == 6 &&
                  !(address & 63) && address < data.size(), "AXI AW");
            bid = d.m_axi_gmem_awid;
            aw = true;
        }
        if (d.m_axi_gmem_wvalid && d.m_axi_gmem_wready) {
            mask = d.m_axi_gmem_wstrb;
            check(d.m_axi_gmem_wlast && mask, "AXI W");
            std::memcpy(line, &d.m_axi_gmem_wdata[0], 64);
            w = true;
        }
        if (aw && w) {
            for (unsigned i = 0; i < 64; ++i)
                if ((mask >> i) & 1) data[address+i] = line[i];
            aw = w = false;
            response = tick + 7;
        }
        const bool ca = d.s_axi_control_awvalid && d.s_axi_control_awready;
        const bool cw = d.s_axi_control_wvalid && d.s_axi_control_wready;
        const bool cr = d.s_axi_control_arvalid && d.s_axi_control_arready;
        d.ap_clk = 1;
        d.eval();
        if (ca) d.s_axi_control_awvalid = 0;
        if (cw) d.s_axi_control_wvalid = 0;
        if (cr) d.s_axi_control_arvalid = 0;
        if (b) response = 0;
        if (r) d.m_axi_gmem_rvalid = 0;
        if (ar) {
            check(!d.m_axi_gmem_arlen && d.m_axi_gmem_arsize == 6 && !(ra & 63), "AXI AR");
            const uint8_t* source;
            if (preload < code.size()) {
                check(!rid && ra == code_address()+preload, "IRAM preload");
                source = code.data()+preload;
                preload += 64;
            } else {
                check(ra-data_address() < data.size(), "AXI read out of range");
                source = data.data()+(ra-data_address());
            }
            std::memcpy(&d.m_axi_gmem_rdata[0], source, 64);
            d.m_axi_gmem_rid = rid;
            d.m_axi_gmem_rvalid = 1;
        }
    }
public:
    Transport() {
        std::cout << "TRANSPORT Verilator pins, no hardware timing\n";
        d.ap_rst_n = 0;
        d.s_axi_control_awvalid = d.s_axi_control_wvalid = d.s_axi_control_arvalid = 0;
        d.s_axi_control_bready = d.s_axi_control_rready = 1;
        d.m_axi_gmem_rvalid = d.m_axi_gmem_rresp = d.m_axi_gmem_bresp = 0;
        d.m_axi_gmem_rlast = 1;
        d.list_line_i = 0;
        for (int i = 0; i < 4; ++i) step();
        d.ap_rst_n = 1;
    }
    ~Transport() { d.final(); }
    uint64_t code_address() const { return 0x170000000ULL; }
    uint64_t data_address() const { return 0x240000000ULL; }
    void upload(const Bytes& bytes, bool program) {
        if (program) { code = bytes; preload = 0; }
        else data = bytes;
    }
    void download(Bytes& bytes) const { bytes = data; }
    void write(unsigned off, uint32_t val) {
        d.s_axi_control_awaddr = off;
        d.s_axi_control_wdata = val;
        d.s_axi_control_wstrb = 15;
        d.s_axi_control_awvalid = d.s_axi_control_wvalid = 1;
        do step(); while (!d.s_axi_control_bvalid);
        check(!d.s_axi_control_bresp, "CSR write");
        step();
    }
    uint32_t read(unsigned off) {
        d.s_axi_control_araddr = off;
        d.s_axi_control_arvalid = 1;
        do step(); while (!d.s_axi_control_rvalid);
        check(!d.s_axi_control_rresp, "CSR read");
        const auto result = d.s_axi_control_rdata;
        step();
        if (off == ob4_csr::Control && (result & 6) == 6)
            check(!aw && !w && !response && !d.m_axi_gmem_rvalid &&
                  preload == code.size(), "unretired traffic on join");
        return result;
    }
};

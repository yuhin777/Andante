// The simulation host owns the AXI slave pins. Service slots use absolute time.
// See absolute-service.md for the definition of the phase and sampled edges.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ob4 {
class AxiService {
    using Time = std::uint64_t;
    using Bytes = std::vector<std::uint8_t>;
    using Line = std::array<std::uint8_t, 64>;
    struct Response { unsigned id; Time due; Line data; bool error = false; };
    struct Address { unsigned id; std::size_t offset; };
    struct Payload { Line data; std::uint64_t mask; };
    std::deque<Response> r, b;
    std::deque<Address> aw;
    std::deque<Payload> w;
    Time now = 0;

    static Time period(const char* ps) {
        if (!ps || !std::strcmp(ps, "5000")) return 5000;
        if (!std::strcmp(ps, "3333")) return 3333;
        if (!std::strcmp(ps, "2500")) return 2500;
        if (!std::strcmp(ps, "2000")) return 2000;
        throw std::invalid_argument("OB4_CORE_PS must be 5000, 3333, 2500 or 2000");
    }
    static void require(bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    }
    static std::size_t offset(Time addr, std::size_t size) {
        require(size >= 64 && addr >= Data && addr - Data <= size - 64 && !(addr & 63),
                "DDR address");
        return addr - Data;
    }

public:
    static constexpr Time SlotPs = 5000;
    static constexpr Time Code = 0x170000000ULL, Data = 0x240000000ULL;
    const Time core_ps;
    explicit AxiService(const char* ps) : core_ps(period(ps)) {}

    // Reset only the counters at a launch boundary. The timebase is the
    // continuous arm tick, including all configuration and status reads.
    struct Counters {
        Time reads = 0, writes = 0, preload = 0, ar_wait = 0, aw_wait = 0, w_wait = 0;
        Time payload = 0, r_wait = 0, b_wait = 0, r_pending = 0, b_pending = 0;
    } counts;

    // Called once per low phase before combinational evaluation. Only the
    // first core edge on or after an epoch can admit a new beat. A stalled
    // response occupies the pins until transfer, even between epochs.
    template<class Pins>
    void drive(Pins& d, Time tick) {
        constexpr Time last = std::numeric_limits<Time>::max() - 27 * SlotPs;
        require(tick <= last / core_ps, "AXI time overflow");
        now = tick * core_ps;
        const Time s = now / SlotPs;
        const bool strobe = now % SlotPs < core_ps;
        d.m_axi_gmem_arready = strobe && s % 5 != 0;
        d.m_axi_gmem_awready = strobe && s % 7 != 1;
        d.m_axi_gmem_wready = strobe && s % 3 != 2;
        if (!strobe) return;
        const auto eligible = [this](const Response& x) { return x.due <= now; };
        if (!d.m_axi_gmem_rvalid && !r.empty()) {
            auto it = std::find_if(r.begin(), r.end(), eligible);
            if (it != r.end()) {
                d.m_axi_gmem_rvalid = 1;
                d.m_axi_gmem_rid = it->id;
                d.m_axi_gmem_rresp = it->error ? 2 : 0;
                std::memcpy(&d.m_axi_gmem_rdata[0], it->data.data(), 64);
                r.erase(it);
            }
        }
        if (!d.m_axi_gmem_bvalid && !b.empty()) {
            auto it = std::find_if(b.begin(), b.end(), eligible);
            if (it != b.end()) {
                d.m_axi_gmem_bvalid = 1;
                d.m_axi_gmem_bid = it->id;
                d.m_axi_gmem_bresp = it->error ? 2 : 0;
                b.erase(it);
            }
        }
    }

    // Sample READY before the rising edge. Only clear a transferred response
    // after the DUT has sampled that same edge.
    struct Transfers {
        bool read, resp;
        template<class Pins>
        void release(Pins& d) const {
            if (read) d.m_axi_gmem_rvalid = 0;
            if (resp) d.m_axi_gmem_bvalid = 0;
        }
    };

    template<class Pins>
    Transfers sample(const Pins& d, const Bytes& code, Bytes& mem) {
        const bool read = d.m_axi_gmem_rvalid && d.m_axi_gmem_rready;
        const bool resp = d.m_axi_gmem_bvalid && d.m_axi_gmem_bready;
        counts.ar_wait += d.m_axi_gmem_arvalid && !d.m_axi_gmem_arready;
        counts.aw_wait += d.m_axi_gmem_awvalid && !d.m_axi_gmem_awready;
        counts.w_wait += d.m_axi_gmem_wvalid && !d.m_axi_gmem_wready;
        counts.r_pending += !r.empty() || d.m_axi_gmem_rvalid;
        counts.b_pending += !b.empty() || d.m_axi_gmem_bvalid;
        counts.r_wait += d.m_axi_gmem_rvalid && !read;
        counts.b_wait += d.m_axi_gmem_bvalid && !resp;

        // Read snapshots precede a write paired on the same edge.
        if (d.m_axi_gmem_arvalid && d.m_axi_gmem_arready) {
            const Time a = d.m_axi_gmem_araddr;
            const unsigned id = d.m_axi_gmem_arid;
            require(!d.m_axi_gmem_arlen && d.m_axi_gmem_arsize == 6 &&
                    d.m_axi_gmem_arburst == 1 && !(a & 63), "AXI AR");
            Response entry{id, now + SlotPs * (3 + (id*7)%11), {}};
            if (a >= Code && a - Code < code.size()) {
                require(a == Code + counts.preload && code.size() - counts.preload >= 64,
                        "Unexpected IRAM preload");
                std::memcpy(entry.data.data(), code.data() + counts.preload, 64);
                counts.preload += 64;
            } else {
                std::memcpy(entry.data.data(), mem.data() + offset(a, mem.size()), 64);
                counts.reads += 64;
            }
            r.push_back(entry);
        }
        if (d.m_axi_gmem_awvalid && d.m_axi_gmem_awready) {
            require(!d.m_axi_gmem_awlen && d.m_axi_gmem_awsize == 6 &&
                    d.m_axi_gmem_awburst == 1, "AXI AW");
            aw.push_back({d.m_axi_gmem_awid, offset(d.m_axi_gmem_awaddr, mem.size())});
        }
        if (d.m_axi_gmem_wvalid && d.m_axi_gmem_wready) {
            require(d.m_axi_gmem_wlast && d.m_axi_gmem_wstrb, "AXI W");
            Payload entry{{}, d.m_axi_gmem_wstrb};
            std::memcpy(entry.data.data(), &d.m_axi_gmem_wdata[0], 64);
            w.push_back(entry);
            counts.writes += 64;
            counts.payload += __builtin_popcountll(entry.mask);
        }
        // Independent FIFO heads pair at the later of the two handshakes.
        if (!aw.empty() && !w.empty()) {
            const auto a = aw.front();
            for (unsigned i = 0; i < 64; ++i)
                if ((w.front().mask >> i) & 1) mem[a.offset + i] = w.front().data[i];
            b.push_back({a.id, now + SlotPs * (5 + (a.id*11)%23), {}});
            aw.pop_front();
            w.pop_front();
        }
        return {read, resp};
    }

    template<class Pins>
    bool drained(const Pins& d) const {
        return aw.empty() && w.empty() && r.empty() && b.empty() &&
               !d.m_axi_gmem_rvalid && !d.m_axi_gmem_bvalid;
    }
};
} // namespace ob4

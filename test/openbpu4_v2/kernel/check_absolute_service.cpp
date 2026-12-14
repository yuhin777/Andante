// Standalone pin-level test for the E12 AXI slave. No Verilator dependencies.
#include "../../../experiments/level3-rtl/e12-kernel-performance/v2/absolute_service.h"
#include <iostream>
#include <optional>
#include <random>
#include <string>

namespace {
using ob4::AxiService;
using Time = std::uint64_t;
using Bytes = std::vector<std::uint8_t>;
using Line = std::array<std::uint8_t, 64>;
struct Pins {
    bool m_axi_gmem_arvalid = false, m_axi_gmem_arready = false;
    bool m_axi_gmem_awvalid = false, m_axi_gmem_awready = false;
    bool m_axi_gmem_wvalid = false, m_axi_gmem_wready = false, m_axi_gmem_wlast = true;
    bool m_axi_gmem_rvalid = false, m_axi_gmem_rready = false;
    bool m_axi_gmem_bvalid = false, m_axi_gmem_bready = false;
    unsigned m_axi_gmem_arid = 0, m_axi_gmem_awid = 0, m_axi_gmem_rid = 0, m_axi_gmem_bid = 0;
    unsigned m_axi_gmem_arlen = 0, m_axi_gmem_awlen = 0, m_axi_gmem_rresp = 0, m_axi_gmem_bresp = 0;
    unsigned m_axi_gmem_arsize = 6, m_axi_gmem_awsize = 6;
    unsigned m_axi_gmem_arburst = 1, m_axi_gmem_awburst = 1;
    Time m_axi_gmem_araddr = AxiService::Data, m_axi_gmem_awaddr = AxiService::Data;
    Time m_axi_gmem_wstrb = ~Time{0};
    Line m_axi_gmem_rdata{}, m_axi_gmem_wdata{};
};

void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

void calendar(const char* period) {
    AxiService bus(period);
    Pins d;
    check(bus.core_ps == (period ? std::stoull(period) : 5000), "Configuration mismatch");
    unsigned ar = 0, aw = 0, w = 0;
    Time tick = 0;
    // Generate the sampling edges directly from the external slot index.
    for (Time slot = 0; slot < 210; ++slot) {
        const auto open = (slot * 5000 + bus.core_ps - 1) / bus.core_ps;
        for (; tick <= open; ++tick) {
            if (tick == 73) bus.counts = {};
            bus.drive(d, tick);
            check(d.m_axi_gmem_arready == (tick == open && slot%5 != 0), "AR phase");
            check(d.m_axi_gmem_awready == (tick == open && slot%7 != 1), "AW phase");
            check(d.m_axi_gmem_wready == (tick == open && slot%3 != 2), "W phase");
            ar += d.m_axi_gmem_arready;
            aw += d.m_axi_gmem_awready;
            w += d.m_axi_gmem_wready;
        }
    }
    check(ar == 168 && aw == 180 && w == 140, "Saturated service budget");
}

// A cycle oracle uses the original tick formulas at the reference clock.
// At faster clocks it uses the ceiling of each ideal epoch and compares due
// times in rounded-up core ticks. No next-slot prediction uses DUT outputs.
struct Beat {
    unsigned id;
    Time due;
    Line data{};
};
struct Channel {
    std::deque<Beat> queued;
    std::optional<Beat> pins;
    std::array<bool,16> live{};
    unsigned sent = 0, received = 0;
    void post(Time tick) {
        if (pins) return;
        for (auto i = queued.begin(); i != queued.end(); ++i)
            if (i->due <= tick) {
                pins = *i;
                queued.erase(i);
                break;
            }
    }
    void accept() {
        check(pins && live[pins->id], "Unowned response");
        live[pins->id] = false;
        ++received;
        pins.reset();
    }
};
Line pattern(unsigned n) {
    Line result;
    for (unsigned i = 0; i < 64; ++i) result[i] = std::uint8_t(n*31 + i);
    return result;
}
Time strobes(unsigned n) { return 0x0101010101010101ULL << (n % 8); }

void differential(const char* period) {
    AxiService bus(period);
    Pins d;
    Bytes code(32768), memory(8*64, 0xcc), golden = memory;
    for (unsigned i = 0; i < code.size(); ++i) code[i] = std::uint8_t(i/64 + i);
    Channel r, b;
    constexpr unsigned requests = 2048, preload = 512;
    unsigned w_sent = 0, paired = 0, aw_first = 0, w_first = 0, concurrent = 0;
    unsigned r_held = 0, b_held = 0, r_drain_between = 0, b_drain_between = 0;
    std::mt19937 random(123);
    Time slot = 0;
    auto latency = [&](unsigned delay) {
        return (delay * 5000 + bus.core_ps - 1) / bus.core_ps;
    };
    for (Time t = 0; t < 100000; ++t) {
        const bool epoch = t == (slot * 5000 + bus.core_ps - 1) / bus.core_ps;
        // Offers persist through denial. Limit the experiment to the 16 RTL IDs.
        if (!d.m_axi_gmem_arvalid && r.sent < requests && !r.live[r.sent%16] && random()%3) {
            d.m_axi_gmem_arvalid = true;
            d.m_axi_gmem_arid = r.sent % 16;
            d.m_axi_gmem_araddr = r.sent < preload ? AxiService::Code + 64*r.sent :
                                                   AxiService::Data + 64*(r.sent%8);
        }
        if (!d.m_axi_gmem_awvalid && b.sent < requests && !b.live[b.sent%16] && random()%3) {
            d.m_axi_gmem_awvalid = true;
            d.m_axi_gmem_awid = b.sent % 16;
            d.m_axi_gmem_awaddr = AxiService::Data + 64*(b.sent%8);
        }
        if (!d.m_axi_gmem_wvalid && w_sent < requests && w_sent < b.received + 16 && random()%3) {
            d.m_axi_gmem_wvalid = true;
            d.m_axi_gmem_wdata = pattern(w_sent);
            d.m_axi_gmem_wstrb = strobes(w_sent);
        }
        d.m_axi_gmem_rready = random()%3 != 0;
        d.m_axi_gmem_bready = random()%4 != 0;
        bus.drive(d, t);
        if (epoch) {
            r.post(t);
            b.post(t);
            ++slot;
        }
        check(d.m_axi_gmem_rvalid == bool(r.pins) && d.m_axi_gmem_bvalid == bool(b.pins),
              "Response timing or double booking");
        if (r.pins)
            check(d.m_axi_gmem_rid == r.pins->id && d.m_axi_gmem_rdata == r.pins->data &&
                  !d.m_axi_gmem_rresp, "Read ordering, payload or stability");
        if (b.pins)
            check(d.m_axi_gmem_bid == b.pins->id && !d.m_axi_gmem_bresp,
                  "Write response ordering or stability");
        const auto transfers = bus.sample(d, code, memory);
        if (d.m_axi_gmem_arvalid && d.m_axi_gmem_arready) {
            const auto id = r.sent % 16;
            Beat beat{id, t + latency(3 + (id*7)%11)};
            const auto* src = r.sent < preload ? code.data() + 64*r.sent :
                                                 golden.data() + 64*(r.sent%8);
            std::copy_n(src, 64, beat.data.begin());
            r.queued.push_back(beat);
            r.live[id] = true;
            concurrent += r.sent >= preload && r.sent%8 == paired%8 &&
                          (d.m_axi_gmem_awvalid && d.m_axi_gmem_awready) &&
                          (d.m_axi_gmem_wvalid && d.m_axi_gmem_wready);
            ++r.sent;
            d.m_axi_gmem_arvalid = false;
        }
        if (d.m_axi_gmem_awvalid && d.m_axi_gmem_awready) {
            b.live[b.sent++%16] = true;
            d.m_axi_gmem_awvalid = false;
        }
        if (d.m_axi_gmem_wvalid && d.m_axi_gmem_wready) {
            ++w_sent;
            d.m_axi_gmem_wvalid = false;
        }
        aw_first += b.sent > w_sent;
        w_first += b.sent < w_sent;
        if (paired < std::min(b.sent, w_sent)) {
            const auto id = paired % 16;
            b.queued.push_back({id, t + latency(5 + (id*11)%23)});
            const auto data = pattern(paired);
            for (unsigned i = paired%8; i < 64; i += 8)
                golden[64*(paired%8) + i] = data[i];
            ++paired;
        }
        check(golden == memory, "AW/W pairing or byte enable");
        if (r.pins && d.m_axi_gmem_rready) {
            r.accept();
            r_drain_between += !epoch;
        } else if (r.pins) ++r_held;
        if (b.pins && d.m_axi_gmem_bready) {
            b.accept();
            b_drain_between += !epoch;
        } else if (b.pins) ++b_held;
        transfers.release(d);
        const bool completed = r.received == r.sent && b.received == b.sent && b.sent == w_sent;
        check(bus.drained(d) == completed, "Drain with partial address, payload or reply");
        if (r.received == requests && b.received == requests) break;
    }
    check(bus.drained(d) && r.received == requests && b.received == requests, "Missing response");
    check(concurrent && aw_first && w_first && r_held && b_held, "Insufficient contention coverage");
    if (bus.core_ps < 5000) check(r_drain_between && b_drain_between, "Missing mid-slot transfer");
    check(bus.counts.preload == code.size() && bus.counts.reads == 64*(requests-preload) &&
          bus.counts.writes == 64*requests && bus.counts.payload == 8*requests &&
          bus.counts.r_wait == r_held && bus.counts.b_wait == b_held, "Bus counters");
}

void fractional() {
    AxiService bus("2000");
    Bytes code(64), memory(64);
    Pins d;
    // RID zero at 6 ns is due at 21 ns, BID zero paired at 6 ns at 31 ns.
    // The strobe at 20 or 30 ns would be early. No deferred slot can be used.
    for (Time tick = 0; tick <= 18; ++tick) {
        d.m_axi_gmem_arvalid = tick == 3;
        d.m_axi_gmem_awvalid = tick == 0;
        d.m_axi_gmem_wvalid = tick == 3;
        d.m_axi_gmem_rready = d.m_axi_gmem_bready = true;
        bus.drive(d, tick);
        check(d.m_axi_gmem_rvalid == (tick == 13), "Fractional R delay");
        check(d.m_axi_gmem_bvalid == (tick == 18), "Fractional B delay");
        bus.sample(d, code, memory).release(d);
    }
    check(bus.drained(d), "Fractional test drain");
}

template<class F>
void rejects(F test) {
    try { test(); } catch (const std::exception&) { return; }
    throw std::runtime_error("Accepted invalid configuration or transfer");
}
void invalid() {
    for (const auto* p : {"", "0", "1", "2ns", "2000ps", "5000 ", "-2000", "3333.333", "3334", "5001"})
        rejects([&] { AxiService bus(p); });
    for (unsigned i = 0; i < 6; ++i) {
        AxiService bus("5000");
        Pins d;
        Bytes code(128), memory(64);
        switch (i) {
            case 0: d.m_axi_gmem_arvalid = true; d.m_axi_gmem_arlen = 1; break;
            case 1: d.m_axi_gmem_arvalid = true; d.m_axi_gmem_araddr = AxiService::Code + 64; break;
            case 2: d.m_axi_gmem_awvalid = true; d.m_axi_gmem_awaddr = AxiService::Data + 64; break;
            case 3: d.m_axi_gmem_wvalid = true; d.m_axi_gmem_wlast = false; break;
            case 4: d.m_axi_gmem_wvalid = true; d.m_axi_gmem_wstrb = 0; break;
            case 5: d.m_axi_gmem_awvalid = true; d.m_axi_gmem_awsize = 5; break;
        }
        bus.drive(d, 3);
        rejects([&] { bus.sample(d, code, memory); });
    }
    AxiService bus(nullptr);
    Pins d;
    rejects([&] { bus.drive(d, ~Time{0}); });
}
} // namespace

int main() {
    for (const auto* ps : std::array<const char*,5>{nullptr, "5000", "3333", "2500", "2000"}) {
        calendar(ps);
        differential(ps);
        std::cout << "PASS AXI epoch and ordering " << (ps ? ps : "default") << '\n';
    }
    fractional();
    invalid();
    std::cout << "PASS fractional eligibility and error checks\n";
}

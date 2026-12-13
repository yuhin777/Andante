// The same CSR, launch and readback checks run over XRT and the E12 pins.
#include "../../../../integration/openbpu4/baseline/u250/registers.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
constexpr unsigned Program = 32768, Aperture = 32u << 20;
void check(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}
double since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

#ifdef PIN_TEST
#include "pins.h"
#else
#include <experimental/xrt_ip.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <sstream>

// XRT 2.16 user PF. This extra check cannot detect an external reservation.
void check_kds(std::istream& input) {
    bool contexts = false, commands = false;
    for (std::string line; std::getline(input, line);) {
        const auto pos = line.find(':');
        const auto key = line.substr(0, pos);
        if (key != "contexts" && key != "outstanding execs") continue;
        bool& seen = key == "contexts" ? contexts : commands;
        std::istringstream fields(line.substr(pos+1));
        std::string value, extra;
        check(!seen && (fields >> value) && value == "0" && !(fields >> extra),
              "device busy or ambiguous " + key);
        seen = true;
    }
    check(input.eof() && contexts && commands, "incomplete kdsstat");
}

class Transport {
    xrt::device device;
    xrt::ip ip;
    xrt::bo code, data;
public:
    Transport(const std::string& bdf, const std::string& file) : device(bdf) {
        const xrt::xclbin image(file);
        const auto shell = device.get_info<xrt::info::device::name>();
        const auto interface = device.get_info<xrt::info::device::interface_uuid>();
        check(shell == "xilinx_u250_gen3x16_xdma_shell_4_1" &&
              interface && interface == image.get_interface_uuid(), "incompatible platform");
        const std::string cu = "openbpu4_xrt:{openbpu4_xrt_1}";
        check(image.get_target_type() == xrt::xclbin::target_type::hw &&
              image.get_ips(cu).size() == 1, "wrong target or compute unit");
        int group = -1;
        for (const auto& m : image.get_mems()) {
            if (m.get_used() && (m.get_tag() == "bank0" || m.get_tag() == "DDR[0]")) {
                check(group < 0, "ambiguous DDR[0]");
                group = m.get_index();
            }
        }
        check(group >= 0, "missing DDR[0]");
        check(bdf == device.get_info<xrt::info::device::bdf>(), "use the canonical PCI BDF");
        std::ifstream kds("/sys/bus/pci/devices/" + bdf + "/kdsstat");
        check_kds(kds);
        const auto id = device.load_xclbin(image);
        check(id == image.get_uuid() && id == device.get_xclbin_uuid(), "xclbin UUID");
        ip = xrt::ip(device, id, cu);
        code = xrt::bo(device, Program, group);
        data = xrt::bo(device, Aperture, group);
        std::cout << "TRANSPORT XRT device=" << bdf << " shell=" << shell
                  << " image=" << id.to_string() << " bank=" << group << '\n';
    }
    uint64_t code_address() const { return code.address(); }
    uint64_t data_address() const { return data.address(); }
    uint32_t read(unsigned off) { return ip.read_register(off); }
    void write(unsigned off, uint32_t value) { ip.write_register(off, value); }
    void upload(const Bytes& bytes, bool program) {
        auto& bo = program ? code : data;
        bo.write(bytes.data(), bytes.size(), 0);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }
    void download(Bytes& bytes) {
        data.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        data.read(bytes.data(), bytes.size(), 0);
    }
};
#endif

namespace {
using namespace ob4_csr;
Bytes load(const fs::path& path, size_t size) {
    Bytes bytes(size);
    std::ifstream in(path, std::ios::binary);
    check(in.read(reinterpret_cast<char*>(bytes.data()), size) && in.peek() == EOF,
          "missing or wrong size " + path.string());
    return bytes;
}

class Driver {
    Transport& bus;
    bool folded;
    uint64_t read64(unsigned off) {
        const auto lo = bus.read(off);
        return lo | (uint64_t(bus.read(off+4)) << 32);
    }
    void set64(unsigned off, uint64_t value) {
        bus.write(off, uint32_t(value));
        bus.write(off+4, uint32_t(value >> 32));
        check(read64(off) == value, "64-bit register readback");
    }
public:
    Driver(Transport& bus, bool folded) : bus(bus), folded(folded) {
        check((bus.read(Engines) & (HasFold | HasIdx)) == (folded ? HasFold : 0),
              "wrong capability");
        check(bus.read(Control) & Idle, "device busy");
        check(!((bus.code_address() | bus.data_address()) & 63), "unaligned device BO");
        set64(CodeBuffer, bus.code_address());
        set64(DataBuffer, bus.data_address());
        set64(DdrBytes, Aperture);
    }
    void init(const Bytes& bytes) {
        check(bytes.size() == Aperture && (bus.read(Control) & Idle), "unsafe data transfer");
        const auto start = Clock::now();
        bus.upload(bytes, false);
        std::cout << "H2D bytes=" << bytes.size() << " seconds=" << since(start) << '\n';
    }
    void compare(const Bytes& expected, const fs::path& path = {}) {
        Bytes actual(Aperture);
        const auto start = Clock::now();
        bus.download(actual);
        std::cout << "D2H bytes=" << actual.size() << " seconds=" << since(start) << '\n';
        if (!path.empty()) {
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(actual.data()), actual.size());
            file.close();
            check(file.good(), "DDR dump write failed");
        }
        const auto bad = std::mismatch(actual.begin(), actual.end(), expected.begin(), expected.end());
        check(bad.first == actual.end(), "DDR mismatch at byte " +
              std::to_string(bad.first-actual.begin()));
    }
    void run(const fs::path& file, unsigned rows, unsigned ctas,
             unsigned expected_error = 0, unsigned expected_bytes = 0) {
        check(bus.read(Control) & Idle, "busy at launch");
        const auto code = load(file, Program);
        const auto start = Clock::now();
        bus.upload(code, true);
        const auto transfer = since(start);
        set64(Timeout, expected_error == 7 ? 1000 : 50000000);
        bus.write(ExpectedCtas, ctas);
        check(bus.read(ExpectedCtas) == ctas, "CTA readback");
        if (folded) {
            bus.write(ScanRows, rows);
            check(bus.read(ScanRows) == rows, "scan rows readback");
        }
        const auto launch = Clock::now();
        bus.write(Control, Start);
        // Hardware handles execution timeouts. Do not free either BO until
        // the controller retires all pending AXI traffic, including on error.
        while ((bus.read(Control) & (Done | Idle)) != (Done | Idle)) {}
        const double wall = since(launch);
        const auto err = bus.read(Error), drain = bus.read(Drain);
        const auto cycles = read64(Elapsed);
        const auto address = read64(ErrorAddress);
        std::cout << "LAUNCH " << file.string() << " rows=" << rows << " error=" << err
                  << " addr=" << address << " drain=" << drain << " cycles=" << cycles
                  << " code_h2d_s=" << transfer << " start_to_idle_s=" << wall
                  << " misses=" << bus.read(Misses) << " hits=" << bus.read(Hits);
        uint64_t writes = 0;
        if (folded) {
            writes = read64(L2+12*8);
            std::cout << " read_bytes=" << read64(L2+11*8) << " write_bytes=" << writes;
        }
        std::cout << std::endl;
        const unsigned required = err ? 0x30300 : 0x30303;
        check((drain & required) == required && cycles && err == expected_error, "status or drain");
        if (err) {
            if (err == 8 || err == 9) check(address == 0x0800ff80, "fault address");
            if (err == 8)
                check(bus.read(FaultTileRow) == 0 && bus.read(FaultIdHead) == 5, "fault detail");
            return;
        }
        check(!address && bus.read(Releases) == 2*ctas &&
              (bus.read(Engines) & 0x1f1f) == 0x1f1f, "incomplete launch");
        for (unsigned core : {0u, 1u}) {
            check(bus.read(native(core)) == ctas, "per-core CTA count");
            std::cout << "CORE " << core;
            for (unsigned i = 0; i < NativeWords; ++i)
                std::cout << ' ' << bus.read(native(core)+4*i);
            std::cout << '\n';
        }
        if (folded) {
            check(!bus.read(FaultTileRow) && !bus.read(FaultIdHead), "stale fault detail");
            if (expected_bytes) check(writes == expected_bytes, "writer byte count");
        }
    }
};

// Equal finite scores select the highest IDs. Expected memory is formed
// independently by interval arithmetic, including all padding and guard bytes.
void probes(Driver& host, const fs::path& dir) {
    constexpr uint64_t base = 0x100000000ULL;
    constexpr unsigned q = 0x1000, key = 0x20000, ids = 0x100000;
    for (unsigned n : {1024u, 1025u, 2561u}) {
        const bool large = n == 2561;
        const unsigned k = large ? 2048 : 512, h = large ? 64 : 32;
        std::vector<unsigned> bounds = {n, n};
        if (large) bounds = {2561, 2561, 2561, 2561, 0, 0, 1, 15, 16, 17, 31, 32,
                             2047, 2048, 2049, 2560};
        const unsigned rows = bounds.size(), groups = (n+15)/16;
        Bytes input(Aperture, 0xa5);
        std::fill_n(input.begin()+q, rows*72*h, 0);
        std::fill_n(input.begin()+key, groups*1088, 0);
        for (unsigned i = 0; i < rows*h/16; ++i)
            std::fill_n(input.begin()+q+i*1152+1024, 64, 127);
        for (unsigned i = 0; i < groups; ++i)
            std::fill_n(input.begin()+key+i*1088+1024, 64, 127);
        for (unsigned t = 0; t < rows/2; ++t) {
            uint64_t desc[16] = {base+q+144*h*t, base+key, base+ids+8*k*t,
                groups | (uint64_t(large ? 11 : 8) << 32),
                bounds[2*t] | (uint64_t(bounds[2*t+1]) << 32)};
            std::memcpy(input.data()+128*t, desc, sizeof desc);
        }
        const auto code = dir / (large ? "submit8.bin" : "submit1.bin");
        if (n == 1025) {
            input[40] = 1;
            host.init(input);
            host.run(code, rows, 1, 9);
            input[40] = 0;
            input[q+1024+5*4] = 255;
            host.init(input);
            host.run(code, rows, 1, 8);
            input[q+1024+5*4] = 127;
            host.init(input);
            host.run(code, rows, 1, 7);
        }
        host.init(input);
        host.run(code, rows, 1, 0, 4*rows*k);
        for (unsigned r = 0; r < rows; ++r) {
            const auto live = std::min(k, bounds[r]);
            for (unsigned j = 0; j < k; ++j) {
                const uint32_t id = j < live ? bounds[r]-live+j : UINT32_MAX;
                std::memcpy(input.data()+ids+4*(k*r+j), &id, 4);
            }
        }
        host.compare(input);
        std::cout << "PASS tie rows=" << rows << " k=" << k << " max=" << n << std::endl;
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
#ifdef PIN_TEST
        Verilated::commandArgs(argc, argv);
        check(argc == 3 || argc == 4, "usage: pins MODE BUNDLE [DUMP]");
#else
        check(argc == 5 || argc == 6, "usage: board MODE BUNDLE [DUMP] BDF XCLBIN");
#endif
        const std::string mode = argv[1];
        const fs::path dir = argv[2];
        const bool directed = mode == "probes";
        check(directed || mode == "native" || mode == "idle" || mode == "serial" ||
              mode == "mixed", "unknown mode");
#ifdef PIN_TEST
        check(argc == (directed ? 3 : 4), "wrong argument count");
#else
        check(argc == (directed ? 5 : 6), "wrong argument count");
#endif
        if (!directed) check(!fs::exists(argv[3]), "dump already exists");
        const auto init = Clock::now();
#ifdef PIN_TEST
        auto bus = std::make_unique<Transport>();
#else
        auto bus = std::make_unique<Transport>(argv[argc-2], argv[argc-1]);
#endif
        Driver host(*bus, mode != "native");
        std::cout << "INIT seconds=" << since(init) << '\n';
        if (directed) probes(host, dir);
        else {
            host.init(load(dir/"input.bin", Aperture));
            auto run = [&](const char* name, unsigned rows, unsigned ctas = 1) {
                host.run(dir/name/"code.bin", rows, ctas);
            };
            if (mode == "native" || mode == "idle") {
                run("nativeA", 0, 2);
                run("nativeB", 0, 2);
            } else {
                run("scanA", 4);
                if (mode == "mixed") run("mixed", 4);
                else { run("attendA", 0); run("scanB", 4); }
                run("attendB", 0);
            }
            host.compare(load(dir/(mode+".expected.bin"), Aperture), argv[3]);
            std::cout << "PASS " << mode << " full DDR\n";
        }
    } catch (const std::exception& ex) {
        std::cerr << "E14: " << ex.what() << '\n';
        return 1;
    }
}

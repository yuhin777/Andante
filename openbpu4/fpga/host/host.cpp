// One XRT transport for paired diagnostics and generated stream layouts.
#include "../u250/registers.h"
#include <iomanip>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifndef OB4_HOST_TEST
#include <experimental/xrt_ip.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <sstream>
#endif

using Bytes = std::vector<uint8_t>;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
#ifdef OB4_STREAM
#include "layout.h"
constexpr bool Stream = true;
#else
#define CSA (!DOTS3)
#if DOTS3
#include "../../kernels/dots3/layout.h"
#else
#include "../../kernels/csa/layout.h"
#endif
constexpr bool Stream = false;
static_assert(REQUEST_COUNT == 2);
#endif
constexpr unsigned Program = 32768;
constexpr size_t Aperture = size_t(REQUEST_COUNT) * REQUEST_BYTES;
static_assert(Aperture >= (1ull << 24) && Aperture <= (1ull << 32));
static_assert(REQUEST_COUNT >= 1 && REQUEST_COUNT <= 26);
constexpr uint64_t Watchdog = Stream ? 2000000000ull : 80000000ull;
// Bound the single command by the previous longest schedule's aggregate
// timeout (two launches per request). Both hardware CSRs are 64-bit.
constexpr uint64_t watchdog(bool one) {
    return one ? Watchdog * 2 * REQUEST_COUNT : Watchdog;
}
void check(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}
bool one_enabled() {
    const char* value = std::getenv("OB4_ONE");
    if (!value || std::string(value) == "0") return false;
    check(std::string(value) == "1" && Stream, "OB4_ONE=1 requires a stream host, otherwise use 0");
    return true;
}
double since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

#ifndef OB4_HOST_TEST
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
    static constexpr size_t chunk = 256ull << 20;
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
        for (size_t off = 0; off < bytes.size(); off += chunk)
            bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, std::min(chunk, bytes.size()-off), off);
    }
    void download(Bytes& bytes) {
        for (size_t off = 0; off < bytes.size(); off += chunk)
            data.sync(XCL_BO_SYNC_BO_FROM_DEVICE, std::min(chunk, bytes.size()-off), off);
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

template<class Bus> class Driver {
    Bus& bus;
    bool folded, one;
    Clock::time_point stream_begin;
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
    Driver(Bus& bus, bool folded, bool one = false) : bus(bus), folded(folded), one(one) {
        check((bus.read(Engines) & 0xc0000000u) == (folded ? HasFold : 0),
              "wrong capability");
        check(bus.read(Control) & Idle, "device busy");
        check(!((bus.code_address() | bus.data_address()) & 63), "unaligned device BO");
        const auto code = bus.code_address(), data = bus.data_address();
        check(code < data ? data - code >= Program : code - data >= Aperture, "overlapping BOs");
        set64(CodeBuffer, code);
        set64(DataBuffer, data);
        set64(DdrBytes, Aperture);
    }
    void init(const Bytes& bytes) {
        stream_begin = Clock::now();
        check(bytes.size() == Aperture && (bus.read(Control) & Idle), "unsafe data transfer");
        const auto start = Clock::now();
        bus.upload(bytes, false);
        std::cout << "H2D bytes=" << bytes.size() << " seconds=" << since(start) << '\n';
    }
    double compare(const Bytes& expected, const fs::path& path = {}) {
        check(expected.size() == Aperture && (bus.read(Control) & Idle), "unsafe readback");
        Bytes actual(Aperture);
        const auto start = Clock::now();
        bus.download(actual);
        const auto end = Clock::now();
        const double last_transfer_end = std::chrono::duration<double>(end-stream_begin).count();
        std::cout << "D2H bytes=" << actual.size() << " seconds=" << std::chrono::duration<double>(end-start).count() << '\n';
        if (!path.empty()) {
            std::ofstream file(path, std::ios::binary);
            file.write(reinterpret_cast<const char*>(actual.data()), actual.size());
            file.close();
            check(file.good(), "DDR dump write failed");
        }
        const auto bad = std::mismatch(actual.begin(), actual.end(), expected.begin(), expected.end());
        check(bad.first == actual.end(), "DDR mismatch at byte " +
              std::to_string(bad.first-actual.begin()));
        return last_transfer_end;
    }
    void run(const std::string& name, const Bytes& code, unsigned rows, unsigned ctas) {
        check(bus.read(Control) & Idle, "busy at launch");
        check(code.size() == Program && (folded || rows == 0), "invalid launch");
        const auto start = Clock::now();
        bus.upload(code, true);
        const auto transfer = since(start);
        set64(Timeout, watchdog(one));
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
        const auto observed = Clock::now();
        const double wall = std::chrono::duration<double>(observed-launch).count();
        const double done = std::chrono::duration<double>(observed-stream_begin).count();
        const auto err = bus.read(Error), drain = bus.read(Drain);
        const auto cycles = read64(Elapsed);
        const auto address = read64(ErrorAddress);
        const auto releases = bus.read(Releases);
        const auto cta0 = bus.read(native(0)), cta1 = bus.read(native(1));
        std::cout << "LAUNCH " << name << " rows=" << rows << " error=" << err
                  << " addr=" << address << " drain=" << drain << " cycles=" << cycles
                  << " code_h2d_s=" << transfer << " start_to_idle_s=" << wall
                  << " completed_s=" << done << " misses=" << bus.read(Misses) << " hits=" << bus.read(Hits);
        if (folded)
            std::cout << " tile_row=" << bus.read(FaultTileRow) << " id_head=" << bus.read(FaultIdHead)
                      << " read_bytes=" << read64(L2+11*8) << " write_bytes=" << read64(L2+12*8);
        if (one)
            std::cout << " ctas=" << ctas << " releases=" << releases
                      << " cta0=" << cta0 << " cta1=" << cta1;
        std::cout << std::endl;
        const unsigned required = err ? 0x30300 : 0x30303;
        check((drain & required) == required, "undrained launch");
        check(!err && cycles && cycles <= watchdog(one), "device error or missing elapsed count");
        check(!address && releases == 2*ctas &&
              (bus.read(Engines) & 0x1f1f) == 0x1f1f, "incomplete launch");
        check(cta0 == ctas && cta1 == ctas, "per-core CTA count");
        if (folded)
            check(!bus.read(FaultTileRow) && !bus.read(FaultIdHead), "stale fault detail");
    }
};

// Patch only the bytes defined by the selected program. Full-image comparison
// then checks inactive heads, map pages, guard bytes and untouched scratch.
Bytes expected_ddr(const fs::path& dir, const Bytes& input, bool native_arm, bool joins = false) {
    constexpr unsigned rows = SUFFIX_ROWS, output = HEAD_BATCHES * 8192;
    constexpr unsigned elements = INDEX_KEYS(HISTORY);
    constexpr unsigned score_row = 4*elements, ids_row = 4*INDEX_TOPK;
    static_assert(rows == 4 && output <= ROW_STRIDE);
    check(input.size() == Aperture, "wrong input size");
    // one_join uses one word per hart in disjoint cache lines. It restores
    // both words to the input pattern, so the full readback checks them too.
    if (joins) {
        static_assert(INDEX_Q >= 640);
        for (unsigned q = 0; q+1 < REQUEST_COUNT; ++q)
            for (unsigned line : {512u, 576u}) {
                const auto word = input.begin()+size_t(q)*REQUEST_BYTES+line;
                check(std::all_of(word, word+4, [](uint8_t x) { return x == 0xa5; }),
                      "stale request rendezvous word");
            }
    }
    Bytes expected = input;
    auto patch = [&](size_t offset, const uint8_t* bytes, size_t count) {
        check(offset+count <= input.size(), "invalid oracle range");
        check(std::all_of(input.begin()+offset, input.begin()+offset+count,
                          [](uint8_t x) { return x == 0xa5; }), "input contains stale results");
        check(!std::equal(bytes, bytes+count, input.begin()+offset), "empty oracle row");
        std::copy_n(bytes, count, expected.begin()+offset);
    };
#if !CSA
    const auto reference = dir/"expected";
    const auto attention = load(reference/"attention.bin", Aperture);
    for (unsigned q = 0; q < REQUEST_COUNT; ++q)
        for (unsigned r = 0; r < rows; ++r) {
            const auto off = size_t(q)*REQUEST_BYTES + OUTPUT + r*ROW_STRIDE;
            patch(off, attention.data()+off, output);
        }
    check(expected == attention, "attention oracle changed input or inactive bytes");
    const auto index = load(reference/(native_arm ? "scores.bin" : "ids.bin"),
                            REQUEST_COUNT*rows*(native_arm ? score_row : ids_row));
#else
    static_assert(HEAD_BATCHES * 32 <= 256);
#endif
    for (unsigned q = 0; q < REQUEST_COUNT; ++q) {
        const size_t base = size_t(q)*REQUEST_BYTES;
#if CSA
        const auto suffix = std::to_string(q)+".bin";
        if (!Stream || fs::exists(dir/("input"+suffix))) {
            const auto request = load(dir/("input"+suffix), REQUEST_BYTES);
            check(std::equal(request.begin(), request.end(), input.begin()+base), "CSA request mismatch");
        }
        const auto attention = load(dir/("expected_output"+suffix), rows*ROW_STRIDE);
        const auto logsum = load(dir/("expected_lse"+suffix), rows*256);
        const auto index = load(dir/((native_arm ? "scores" : "expected_ids")+suffix),
                                rows*(native_arm ? score_row : ids_row));
#endif
        for (unsigned r = 0; r < rows; ++r) {
#if !CSA
            const size_t row = q*rows+r;
#else
            const unsigned row = r;
            for (unsigned b = 0; b < HEAD_BATCHES; ++b) {
                const auto off = r*ROW_STRIDE + 8192*b;
                const auto lse = r*256 + 32*b;
                patch(base+OUTPUT+off, attention.data()+off, 8192);
                patch(base+LSE+lse, logsum.data()+lse, 32);
            }
#endif
#if defined(OB4_STREAM) && defined(LOCAL_SCORE_OFFSET)
            if (native_arm) continue;  // The score row never leaves SMEM.
#endif
            if (native_arm)
                patch(base+SCORES+(r << SCORE_LOG2), index.data()+row*score_row, score_row);
            else
                patch(base+INDEX_IDS+r*ids_row, index.data()+row*ids_row, ids_row);
        }
#if CSA
        check(std::equal(attention.begin(), attention.end(), expected.begin()+base+OUTPUT) &&
              std::equal(logsum.begin(), logsum.end(), expected.begin()+base+LSE),
              "CSA inactive-head oracle mismatch");
#endif
    }
    return expected;
}

struct Launch {
    std::string name;
    Bytes code;
    unsigned rows, ctas;
};

std::vector<Launch> images(const fs::path& dir, const std::string& mode, bool one = false) {
    check(mode == "native" || mode == "mixed" || mode == "serial", "unknown mode");
    check(one ? Stream : REQUEST_COUNT == 1 || REQUEST_COUNT == 2 || REQUEST_COUNT == 6,
          "unsupported launch configuration");
    // Inspect both arms before opening a device. Keep the validated bytes
    // in memory so launch selection never reopens a potentially changed file.
    constexpr unsigned main_offset = 0x4004;  // The .done word precedes .attention.
    const auto size = fs::file_size(dir/"nativeA/main.bin");
    check(size && size <= Program-main_offset, "invalid Main extent");
    const auto main = load(dir/"nativeA/main.bin", size);
    check(std::any_of(main.begin(),main.end(),[](uint8_t x){ return x != 0; }), "missing Main");
    std::map<std::string, Bytes> programs;
    const auto label = [](unsigned j) { return std::string(1, char('A'+j)); };
    const auto validate = [&](const std::string& name) {
        auto& code = programs[name];
        code = load(dir/name/"code.bin", Program);
        if (name.rfind("scan",0) == 0) return;
        const auto start = code.begin()+main_offset;
        check(load(dir/name/"main.bin", size) == main &&
              std::equal(main.begin(), main.end(), start) &&
              std::all_of(start+size, code.end(), [](uint8_t x){ return x == 0; }),
              "inconsistent linked Main in " + name);
    };
    const auto mixed = [&](unsigned j) {
        return Stream ? "mixed"+label(j) : std::string("mixed");
    };
    std::vector<Launch> result;
    auto add = [&](const std::string& name, unsigned rows, unsigned ctas = 1) {
        result.push_back({name, std::move(programs.at(name)), rows, ctas});
    };
    if (one) {
        for (const auto name : {"one_native", "one_serial", "one_mixed"}) validate(name);
        // The CSA R-B producer shares a CTA across both Native rows.
#ifdef STREAM_RB
        constexpr unsigned native_ctas = 1;
#else
        constexpr unsigned native_ctas = SUFFIX_ROWS/2;
#endif
        constexpr unsigned joins = REQUEST_COUNT-1;
        if (mode == "native")
            add("one_native", 0, native_ctas*REQUEST_COUNT + joins);
        else if (mode == "serial")
            add("one_serial", SUFFIX_ROWS*REQUEST_COUNT, 2*REQUEST_COUNT + joins);
        else
            add("one_mixed", SUFFIX_ROWS*REQUEST_COUNT, REQUEST_COUNT+1);
        return result;
    }
    for (unsigned j=0; j<REQUEST_COUNT; ++j) {
        validate("native"+label(j));
        validate("scan"+label(j));
        validate("attend"+label(j));
        if (j+1 < REQUEST_COUNT) validate(mixed(j));
    }
    if (mode == "native") {
        for (unsigned j=0; j<REQUEST_COUNT; ++j) add("native"+label(j), 0, SUFFIX_ROWS/2);
    } else if (mode == "serial") {
        for (unsigned j=0; j<REQUEST_COUNT; ++j) {
            add("scan"+label(j), SUFFIX_ROWS);
            add("attend"+label(j), 0);
        }
    } else {
        add("scanA", SUFFIX_ROWS);
        for (unsigned j=0; j+1<REQUEST_COUNT; ++j) add(mixed(j), SUFFIX_ROWS);
        add("attend"+label(REQUEST_COUNT-1), 0);
    }
    return result;
}
} // namespace

#ifndef OB4_HOST_TEST
int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "Usage: board MODE INPUT {--check | NEW_OUTPUT_DIR BDF XCLBIN}\n"
                      << "Modes: native, serial, mixed\n"
                      << "Set OB4_ONE=1 for a single-command stream image.\n";
            return 0;
        }
        std::cout << std::setprecision(12);
        check(argc == 4 || argc == 6, "MODE INPUT --check | MODE INPUT NEW_OUTPUT BDF XCLBIN");
        const std::string mode = argv[1];
        const fs::path input = argv[2], output = argv[3];
        const bool one = one_enabled();
        const auto launches = images(input, mode, one);
        const auto arena = load(input/"input.bin", Aperture);
        const auto expected = expected_ddr(input, arena, mode == "native", one && mode != "mixed");
        std::cout << "CASE requests=" << REQUEST_COUNT << " history=" << HISTORY
                  << " heads=" << HEAD_BATCHES*8 << " index=" << INDEX_HEADS
                  << " k=" << INDEX_TOPK << " rows=" << SUFFIX_ROWS
                  << " bytes=" << Aperture << " watchdog=" << watchdog(one) << std::endl;
        if (one)
            std::cout << "PLAN " << launches.front().name << " rows=" << launches.front().rows
                      << " ctas=" << launches.front().ctas << std::endl;
        if (argc == 4) {
            check(output == "--check", "unknown check option");
            std::cout << "CHECK " << mode << " programs and DDR oracle" << std::endl;
            return 0;
        }
        check(fs::create_directory(output), "output directory must be new");
        const auto setup = Clock::now();
        Transport bus(argv[4],argv[5]);
        Driver<Transport> driver(bus,mode != "native",one);
        std::cout << "SETUP seconds=" << since(setup) << std::endl;
        driver.init(arena);
        const auto before = Clock::now();
        for (const auto& l : launches) driver.run(l.name,l.code,l.rows,l.ctas);
        const double commands = since(before);
        const auto last_transfer_end = driver.compare(expected,output/"output.bin");
        std::cout << "WALL commands_s=" << commands << " data_to_data_s=" << last_transfer_end << '\n';
        std::cout << "PASS " << mode << (Stream ? " complete stream" : " complete paired") << " DDR image\n";
    } catch (const std::exception& ex) {
        std::cerr << "OpenBPU4: " << ex.what() << '\n';
        return 1;
    }
}
#endif

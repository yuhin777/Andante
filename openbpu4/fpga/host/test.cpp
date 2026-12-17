// Exercise the launch and readback contract on the CPU without touching XRT.
// This model checks transactions only. It does not execute the device code.
#define OB4_HOST_TEST
#include "host.cpp"
#include <array>

namespace {
template<class F> void reject(F&& f) {
    try { f(); }
    catch (const std::runtime_error&) { return; }
    throw std::logic_error("bad input, capability, status or DDR bytes accepted");
}

// Work on private copies. Each corruption is outside the requested mode.
void check_bundle(const fs::path& input, const fs::path& copy) {
    for (const std::string name : {"nativeA", "nativeB", "attendA", "attendB", "mixed", "scanA", "scanB"}) {
        fs::create_directories(copy/name);
        fs::copy_file(input/name/"code.bin", copy/name/"code.bin");
        if (name != "scanA" && name != "scanB")
            fs::copy_file(input/name/"main.bin", copy/name/"main.bin");
    }
    auto flip = [](const fs::path& path, unsigned offset) {
        // Archived program images may be read-only. Only mutate the private copy.
        fs::permissions(path, fs::perms::owner_write, fs::perm_options::add);
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        file.seekg(offset);
        const int value = file.get();
        check(value != EOF, "short test input");
        file.seekp(offset);
        file.put(static_cast<char>(value ^ 1));
        file.close();
        check(file.good(), "test mutation failed");
    };
    images(copy, "native");
    flip(copy/"attendA/code.bin", 0x4004);
    reject([&] { images(copy, "native"); });
    flip(copy/"attendA/code.bin", 0x4004);
    images(copy, "serial");
    flip(copy/"mixed/main.bin", 0);
    reject([&] { images(copy, "serial"); });
    flip(copy/"mixed/main.bin", 0);
    images(copy, "mixed");
    for (const std::string name : {"nativeA", "nativeB"}) {
        flip(copy/name/"code.bin", 0x4004);
        flip(copy/name/"main.bin", 0);
    }
    reject([&] { images(copy, "mixed"); });
    fs::remove_all(copy);
    std::cout << "PASS cross-arm Main and off-path section guards\n";
}

struct Mock {
    std::array<uint32_t,1024> words{};
    Bytes data;
    unsigned starts = 0;
    bool corrupted = false;
    Mock(bool folded) {
        words[Engines/4] = (folded ? HasFold : 0) | 0x1f1f;
        words[Control/4] = Idle;
        words[Drain/4] = 0x30303;
        words[Elapsed/4] = 1;
    }
    uint64_t data_address() const { return 0x240000000ull; }
    uint64_t code_address() const { return 0x170000000ull; }
    uint32_t read(unsigned reg) {
        if (!(words[Engines/4] & HasFold) &&
            (reg == ScanRows || reg == FaultTileRow || reg == FaultIdHead || reg >= L2))
            throw std::logic_error("Native accessed Folded register");
        return words.at(reg/4);
    }
    void write(unsigned reg, unsigned value) {
        read(reg);
        if (reg == Control) {
            check(value == Start, "invalid launch");
            ++starts;
            const auto ctas = read(ExpectedCtas);
            words[native(0)/4] = words[native(1)/4] = ctas;
            words[Releases/4] = 2*ctas;
            value = Idle | Done;
        }
        words.at(reg/4) = value;
    }
    void upload(const Bytes& bytes, bool program) {
        if (!program) data = bytes;
    }
    void download(Bytes& bytes) {
        bytes = data;
        if (corrupted) bytes.back() ^= 1;
    }
};
} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 3, "test INPUT NEW_OUTPUT_DIR");
        const fs::path input = argv[1], out = argv[2];
        check(fs::create_directory(out), "output directory must be new");
        check_bundle(input, out/"bundle-copy");
        auto arena = load(input/"input.bin", Aperture);
        for (const std::string mode : {"native", "mixed", "serial"}) {
            const bool fold = mode != "native";
            const auto plan = images(input, mode);
            std::string commands;
            for (const auto& image : plan) commands += image.name + " ";
            check(commands == (fold ? (mode == "serial" ? "scanA attendA scanB attendB "
                                                        : "scanA mixed attendB ")
                                    : "nativeA nativeB "), "launch sequence");
            Mock bus(fold);
            reject([&] { Driver<Mock> bad(bus, !fold); });
            Driver<Mock> host(bus, fold);
            host.init(arena);
            check(bus.data == arena && bus.read(DdrBytes) == Aperture, "upload or aperture");
            for (const auto& image : plan) {
                host.run(image.name, image.code, image.rows, image.ctas);
                check(bus.read(ExpectedCtas) == (fold ? 1u : 2u), "CTA count");
                if (fold) check(bus.read(ScanRows) == (image.name[0] == 'a' ? 0u : 4u), "rows");
            }
            check(plan.size() == bus.starts, "wrong number of launches");
            const auto& first = plan.at(0);
            for (const unsigned reg : {Error, Drain}) {
                const auto old = bus.words[reg/4];
                bus.words[reg/4] = reg == Error ? 0x108 : 0x10303;
                reject([&] { host.run(first.name,first.code,first.rows,first.ctas); });
                bus.words[reg/4] = old;
            }
            auto expected = expected_ddr(input, arena, !fold);
            bus.data = expected;
            host.compare(expected, out/(mode+".bin"));
            bus.corrupted = true;
            reject([&] { host.compare(expected); });
            arena[OUTPUT] ^= 1;
            reject([&] { expected_ddr(input, arena, !fold); });
            arena[OUTPUT] ^= 1;
        }
        std::cout << "PASS host contract and negative checks\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

// The generated header supplies the production XRT transport and launch driver.
#include "driver.h"

namespace {
Bytes program(const fs::path &input, const std::string &mode) {
    constexpr size_t main_start = 0x4004;
    const auto size = fs::file_size(input / "one_serial/main.bin");
    check(size && size <= Program - main_start, "Main overflow");
    const auto main = load(input / "one_serial/main.bin", size);
    check(main == load(input / "one_mixed/main.bin", size) &&
              std::any_of(main.begin(), main.end(), [](uint8_t x) { return x != 0; }),
          "Main mismatch");
    Bytes selected;
    for (const std::string name : {"serial", "mixed"}) {
        auto code = load(input / ("one_" + name) / "code.bin", Program);
        const auto start = code.begin() + main_start;
        check(std::equal(main.begin(), main.end(), start) &&
                  std::all_of(start + size, code.end(), [](uint8_t b) { return b == 0; }),
              "Main placement");
        if (name == mode)
            selected = std::move(code);
    }
    check(!selected.empty(), "expected serial or mixed");
    return selected;
}
} // namespace

int main(int argc, char **argv) try {
    check(argc == 4 || argc == 6, "MODE INPUT --check | MODE INPUT NEW_OUTPUT BDF XCLBIN");
    const std::string mode = argv[1];
    const fs::path input = argv[2], output = argv[3];
    const auto code = program(input, mode);
    const auto ctas = q1k::ctas(mode == "mixed");
    const auto arena = load(input / "input.bin", Aperture);
    const auto expected = load(input / "expected.bin", Aperture);
    check(arena != expected, "empty oracle");
    std::cout << std::setprecision(12) << "CASE requests=1 history=" << HISTORY
              << " heads=" << MAIN_HEADS << " index=" << INDEX_HEADS << " k=" << INDEX_TOPK
              << " rows=" << Q_ROWS << " groups=" << REQUEST_COUNT << " bytes=" << Aperture
              << " watchdog=" << q1k::deadline << "\nPLAN one_" << mode << " rows=" << Q_ROWS
              << " ctas=" << ctas << std::endl;
    if (argc == 4) {
        check(output == "--check", "unknown check option");
        std::cout << "CHECK " << mode << " programs and DDR oracle\n";
        return 0;
    }
#ifdef OB4_HOST_TEST
    throw std::runtime_error("offline checker, no device support");
#else
    check(fs::create_directory(output), "output directory must be new");
    const auto setup = Clock::now();
    Transport bus(argv[4], argv[5]);
    Driver<Transport> driver(bus, true, true);
    std::cout << "SETUP seconds=" << since(setup) << std::endl;
    driver.init(arena);
    const auto before = Clock::now();
    driver.run("one_" + mode, code, Q_ROWS, ctas);
    const auto commands = since(before);
    const auto end = driver.compare(expected, output / "output.bin");
    std::cout << "WALL commands_s=" << commands << " data_to_data_s=" << end << '\n'
              << "PASS " << mode << " complete Q1K DDR image\n";
    return 0;
#endif
} catch (const std::exception &ex) {
    std::cerr << "OpenBPU4: " << ex.what() << '\n';
    return 1;
}

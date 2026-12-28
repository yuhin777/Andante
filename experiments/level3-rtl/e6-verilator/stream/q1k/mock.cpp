// Use the same register mock as the standalone XRT driver tests.
#include "driver.h"
#include "mock.h"
int main(int argc, char **argv) {
    using namespace ob4_csr;
    check(argc == 2, "expected case directory");
    static_assert(q1k::fault_id(0x03ffffff) == 1048575 && q1k::fault_head(0x03ffffff) == 63);
    for (bool mixed : {false, true}) {
        Mock bus(true);
        Driver<Mock> driver(bus, true, true);
        auto &words = bus.words;
        const auto read64 = [&](unsigned off) {
            return bus.read(off) | (uint64_t(bus.read(off + 4)) << 32);
        };
        words[Elapsed / 4 + 1] = q1k::deadline >> 32;
        words[Elapsed / 4] = uint32_t(q1k::deadline);
        words[L2 / 4 + 1] = 1; // Include one wrap in the 32-bit hit aggregate.
        words[L2 / 4 + 4] = words[Hits / 4] = uint32_t(q1k::index_reads());
        const auto file = fs::path(argv[1]) / (mixed ? "one_mixed" : "one_serial") / "code.bin";
        const auto code = fs::exists(file) ? load(file, Program) : Bytes(Program);
        const unsigned ctas = q1k::ctas(mixed);
        const auto run = [&] { driver.run(mixed ? "one_mixed" : "one_serial", code, Q_ROWS, ctas); };
        run();
        check(bus.starts == 1 && bus.read(ScanRows) == Q_ROWS, "one scan command");
        check(read64(DdrBytes) == IMAGE_BYTES && read64(Timeout) == q1k::deadline, "64-bit CSR");
        check(bus.read(ExpectedCtas) == (mixed ? Q_ROWS / 4 + 1 : 3 * Q_ROWS / 4 - 1), "CTAs");
        --words[L2 / 4 + 4];
        --words[Hits / 4];
        reject(run); // Totals agree but one index line is missing.
        ++words[L2 / 4 + 4];
        ++words[Hits / 4];
        ++words[Elapsed / 4];
        reject(run);
    }
    std::cout << "PASS mock command, 64-bit watchdog, CSR and scan coverage\n";
}

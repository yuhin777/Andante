"""Specialize the production transport and cycle harness for one folded command."""

import argparse
from pathlib import Path

from source import OB4, edit, section


def board():
    # Keep the XRT platform, BO, launch, drain and full-image checks in one place.
    base = (OB4 / 'fpga/host/host.cpp').read_text()
    src = section(base, '#include "../u250/registers.h"', '#ifdef OB4_STREAM')
    src += section(base, 'void check(bool ok', 'bool one_enabled()')
    src += """#include "monitor.h"
constexpr unsigned Program = 32768;
constexpr size_t Aperture = IMAGE_BYTES;
constexpr uint64_t watchdog(bool) { return q1k::deadline; }
"""
    src += section(base, 'double since(', '// Patch only the bytes')
    src += '} // namespace\n'
    src = edit(src, '#include "../u250/registers.h"', '#include "registers.h"')
    src = edit(
        src,
        'while ((bus.read(Control) & (Done | Idle)) != (Done | Idle)) {}',
        """q1k::Progress progress;
        while ((bus.read(Control) & (Done | Idle)) != (Done | Idle)) progress.observe(bus);""",
    )
    return edit(
        src,
        '        const unsigned required = err ?',
        """        progress.report(bus, name == "one_mixed", err != 0);
        const unsigned required = err ?""",
    )


def simulator():
    src = (OB4 / 'sim/sim.cpp').read_text()

    # Keep the pin driver, request service, group timing checks and counter collection.
    # A full run cannot buffer a trace proportional to queries * keys * heads.
    def splice(begin, end, replacement=''):
        nonlocal src
        src = edit(src, section(src, begin, end), replacement)

    splice('#ifdef DOTS3', '#include <algorithm>', '#include "plan.h"\n')
    src = edit(src, 'Memory = REQUEST_COUNT * REQUEST_BYTES', 'Memory = IMAGE_BYTES')
    splice('struct Trace {', 'struct Counters {')
    src = edit(src, '    std::array<Trace,2> trace;\n', '')
    src = edit(
        src,
        'unsigned rows = SUFFIX_ROWS, k = INDEX_TOPK, requests = REQUEST_COUNT;',
        'unsigned rows = Q_ROWS;',
    )
    src = edit(src, ', copy = d.copy_o[c]', '')
    src = edit(src, '            auto& t = trace[c];\n', '')
    splice('            if (dot & 0x8000)', '            if (dot & 1) {')
    splice('                // Cycle-free observation', '            }\n        }\n    }\n    void cycle()')
    src = edit(
        src, 'write_reg(0x28,native ? this->rows/2 : 1);', 'write_reg(0x28,q1k::ctas(name == "one_mixed"));'
    )
    src = edit(
        src,
        '            throw std::runtime_error("Failed launch");',
        r"""            const auto hi = read_reg(0x6c);
            std::cerr << "Fault key_id=" << q1k::fault_id(hi) << " head=" << q1k::fault_head(hi) << '\n';
            throw std::runtime_error("Failed launch");""",
    )
    splice(
        '        // A fresh reset',
        '        if (std::getenv("OB4_SCHEDULE_TRACE"))',
        """        native = index_only = false;
        require(!scan_only && (mode == "serial" || mode == "mixed"), "expected serial or mixed full");
""",
    )
    splice(
        '        if (native) {\n            const std::string prefix',
        '        const double seconds =',
        """        launch("one_" + mode, rows);
        const auto ctas = q1k::ctas(mode == "mixed");
        require(read_reg(0x60) == 2*ctas && read_reg(0x100) == ctas && read_reg(0x200) == ctas,
                "CTA count");
        for (const auto& h : counts) {
            require(h.inflight.empty(), "unfinished group");
            require((mode == "mixed") == (h.concurrent > 0), "same-hart overlap");
        }
        uint64_t reads = 0;
        for (unsigned i : {2u, 5u, 8u}) {
            const auto lo = read_reg(0x800 + 8*i);
            reads += lo | (uint64_t(read_reg(0x804 + 8*i)) << 32);
        }
        require(reads == q1k::index_reads(), "index traffic mismatch");
""",
    )
    splice(
        '        save(output/"output.bin",mem);',
        '        activity.finish(',
        r"""        const auto expected = read_image(input/"expected.bin", Memory);
        if (mem != expected) {
            const auto mismatch = std::mismatch(mem.begin(), mem.end(), expected.begin());
            save(output/"mismatch.bin", mem);
            throw std::runtime_error("DDR mismatch at " + std::to_string(mismatch.first-mem.begin()));
        }
        std::cout << "PASS full DDR, index traffic and same-hart overlap\n";
""",
    )
    return edit(src, ': 500000000ULL;', ': q1k::deadline;')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    parser.add_argument('kind', choices=['board', 'sim', 'mock'])
    args = parser.parse_args()
    if args.kind == 'mock':
        src = (OB4 / 'fpga/host/test.cpp').read_text()
        mock = section(src, 'template<class F> void reject', '// Work on private copies.')
        mock += section(src, 'struct Mock {', '} // namespace')
        (args.case / 'mock.h').write_text('namespace {\n' + mock + '} // namespace\n')
    elif args.kind == 'board':
        (args.case / 'driver.h').write_text(board())
    else:
        (args.case / 'sim.cpp').write_text(simulator())

#!/usr/bin/env python3
"""Adapt the E12 AXI responder only. Keep both cores and all counters intact."""
from pathlib import Path
import sys


def adapt(src):
    def edit(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError(f"Review E12 marker {old}")
        src = src.replace(old, new)

    edit('    void cycle() {', '''    // p/q is core frequency divided by the shared service frequency.
    // Issue at most one new offer per reference slot. Outstanding responses
    // stay valid until consumed, including on intervening core edges.
    const Tick p = std::stoull(std::getenv("CORE_NUM"));
    const Tick q = std::stoull(std::getenv("CORE_DEN"));
    Tick next_r = 0, next_b = 0;
    Tick slot(Tick cycle) const { return cycle * q / p; }
    Tick after(Tick slots) const { return tick + (slots * p + q - 1) / q; }
    void cycle() {''')
    edit('        d.m_axi_gmem_arready = tick % 5 != 0;', '''        const Tick service = slot(tick);
        const bool offer = tick == 0 || slot(tick - 1) != service;
        d.m_axi_gmem_arready = offer && service % 5 != 0;''')
    edit('= tick % 7 != 1;', '= offer && service % 7 != 1;')
    edit('= tick % 3 != 2;', '= offer && service % 3 != 2;')
    for channel in 'rb':
        marker = f'if (!d.m_axi_gmem_{channel}valid && !{channel}.empty())'
        edit(marker, marker.replace('if (', f'if (service >= next_{channel} && '))
        launch = f'd.m_axi_gmem_{channel}valid = 1;'
        edit(launch, f'next_{channel} = service + 1;\n                {launch}')
    edit('tick + 3 + (id*7)%11', 'after(3 + (id*7)%11)')
    edit('a.id,tick + delay', 'a.id,after(delay)')
    edit('        Verilated::commandArgs(argc,argv);', '''        Verilated::commandArgs(argc,argv);
        for (auto key : {"CORE_NUM", "CORE_DEN"})
            require(std::getenv(key) != nullptr, "Missing service ratio");
        auto p = std::stoull(std::getenv("CORE_NUM"));
        auto q = std::stoull(std::getenv("CORE_DEN"));
        require(p >= q && q > 0 && p <= 1000000, "Invalid service ratio");''')
    return '#include <cstdlib>\n' + src


if __name__ == '__main__':
    Path(sys.argv[2]).write_text(adapt(Path(sys.argv[1]).read_text()))

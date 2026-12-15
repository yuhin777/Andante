// Tile packs the descriptor and lines, evaluates the independent exact
// sign/scale oracle and selects the final IDs by full software sort.
#include "oracle.inc"
#include <deque>
#include <fstream>
#include <string>

template <size_t N>
void hex_field(std::ostream &stream, const VlWide<N> &field, char end) {
    static constexpr char digit[] = "0123456789abcdef";
    char data[N * 8 + 1];
    size_t used = 0;
    for (size_t j = N; j > 0; --j)
        for (int bit = 28; bit >= 0; bit -= 4) {
            unsigned n = (field[j-1] >> bit) & 15u;
            if (n || used) data[used++] = digit[n];
        }
    if (!used) data[used++] = '0';
    data[used++] = end;
    stream.write(data, used);
}

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    if (argc != 2) return 2;
    const std::string name = argv[1];
    const bool archived = name == "csa" || name == "dots3" || name == "full-csa";
    if (name != "tiny" && name != "merge" && !archived) return 2;
    const bool tiny = name == "tiny";
    std::mt19937 rng(0xb1ed1a5u);
    unsigned v0 = tiny ? 33 : 1048, v1 = tiny ? 29 : 1050;
    std::ifstream panel;
    if (archived) {
        panel.open(name + ".panel");
        if (!(panel >> v0 >> v1) || v0 < 512 || v1 < 512 ||
            v0 > 131072 || v1 > 131072) return 2;
    }
    Tile tile(64, 512, v0, v1, 2, Mode::Normal, rng);
    if (archived) {
        // Keep the address and service generator. Replace every operand
        // and every expected result with the checked archival data.
        for (auto &r : tile.reads)
            for (auto &word : r.data) panel >> word;
        for (auto &row : tile.ranks)
            for (auto &rank : row) panel >> rank;
        for (auto &id : tile.ids) panel >> id;
        std::string extra;
        if (!panel || (panel >> extra)) return 2;
    }
    Vtb_fold_engine d;
    std::ofstream trace(name + ".hex"), events(name + ".events");
    unsigned t = 0, reads = 0, writes = 0, due = 0, ranked[2]{};
    std::deque<unsigned> retire;
    auto require = [&](bool ok, const char *why) {
        if (!ok) {
            std::fprintf(stderr, "%s edge %u: %s\n", argv[1], t, why);
            std::exit(1);
        }
    };
    auto rise = [&]() {
        d.eval();
        hex_field(trace, d.drive, ' ');
        hex_field(trace, d.expected, ' ');
        hex_field(trace, d.mask, '\n');
        events << (d.rst_n ? d.events : 0) << '\n';
        require(!d.rst_n || !d.fault_o, "numeric error");
        d.clk = 1;
        d.eval();
        d.clk = 0;
        ++t;
    };
    d.clk = d.rst_n = d.probe_i = d.start_i = 0;
    d.smem_ready_i = d.smem_rsp_valid_i = d.rsp_valid_i = 0;
    d.rd_ready_i = d.wr_ready_i = d.wr_retire_i = 0;
    std::fill_n(&d.rsp_data[0], 16, 0);
    std::fill_n(&d.descriptor[0], 16, 0);
    rise();
    d.rst_n = 1;
    for (unsigned i = 0; i < 4; ++i) rise();

    d.probe_i = 1;
    rise();
    d.probe_i = 0;
    for (unsigned i = 0; i < 3; ++i) {
        d.smem_ready_i = i == 2;
        d.eval();
        require(d.smem_intent_o && !d.done_o, "descriptor request");
        rise();
    }
    d.smem_ready_i = 0;
    d.smem_rsp_valid_i = 1;
    std::copy(tile.desc.begin(), tile.desc.end(), &d.descriptor[0]);
    rise();
    d.smem_rsp_valid_i = 0;
    rise();
    d.eval();
    require(d.done_o && d.ok_o && !d.busy_o && !d.complete_o, "descriptor validation");
    d.start_i = 1;
    rise();
    d.start_i = 0;
    unsigned stalls = 0;
    while (writes < tile.ids.size()/16 || !retire.empty()) {
        require(t < 300000 + 4096 * tile.groups, "timeout");
        d.rd_ready_i = t % 7 != 0;
        d.rsp_valid_i = due == t;
        if (d.rsp_valid_i) {
            const auto &data = tile.reads.at(reads - 1).data;
            std::copy(data.begin(), data.end(), &d.rsp_data[0]);
        }
        d.wr_ready_i = stalls == 2;
        d.wr_retire_i = !retire.empty() && t == retire.front();
        d.eval();
        require(d.busy_o && d.complete_o && !d.done_o, "engine ownership");
        if (d.wr_retire_i) retire.pop_front();
        if (d.rsp_valid_i) require(d.rsp_ready_o, "response acceptance");
        if (d.rd_valid_o) {
            const auto &r = tile.reads.at(reads);
            require(d.rd_addr == r.addr && due < t, "ordered read and slot");
            if (d.rd_ready_i) {
                ++reads;
                due = t + 8;
                // A finite late K line exercises a stalled group boundary.
                if (tiny && !r.writes && r.block == 1 && r.line == 16) due += 2170;
            }
        }
        if (d.rank_valid) {
            const unsigned r = d.rank_row;
            require(d.rank_id == ranked[r] &&
                    d.rank_value == tile.ranks[r].at(ranked[r]), "rank owner/value");
            ++ranked[r];
        }
        if (d.wr_valid_o) {
            require(d.wr_addr_o == OUT + 64 * writes, "output address");
            for (unsigned i = 0; i < 16; ++i)
                require(d.wr_data_o[i] == tile.ids.at(16*writes+i), "ordered output ID");
            if (d.wr_ready_i) {
                stalls = 0;
                ++writes;
                retire.push_back(t + 24);
            } else ++stalls;
        } else require(!stalls, "write dropped under backpressure");
        rise();
    }
    require(reads == tile.reads.size() && ranked[0] == tile.v[0] && ranked[1] == tile.v[1],
            "all ordered reads and ranks");
    d.wr_retire_i = d.wr_ready_i = d.rd_ready_i = d.rsp_valid_i = 0;
    for (unsigned i = 0; i < 8; ++i) {
        d.eval();
        require(d.complete_o && !d.busy_o && !d.rd_valid_o && !d.wr_valid_o, "idle after B");
        rise();
    }
    require(trace.flush() && events.flush(), "write traces");
    std::printf("PASS %s bounds=%u,%u samples=%u reads=%u writes=%u ranks=%u\n",
                argv[1], tile.v[0], tile.v[1], t, reads, writes, ranked[0]+ranked[1]);
}

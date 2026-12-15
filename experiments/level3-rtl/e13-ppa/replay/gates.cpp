// Synchronous, pre-edge settled simulation for one mapped Folded projection.
// A single output per cell is required. Clock power is priced by the caller.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bit = uint8_t;
using Bus = std::vector<int>;
void require(bool b, const std::string& message) {
    if (!b) throw std::runtime_error(message);
}
struct Gate {
    uint64_t lut;
    int out, a[6]{};
};

struct Bank {
    std::string role;
    int depth, width, re, we;
    Bus ra, wa, mask, wd, rd;
    std::vector<Bit> mem, held;
    unsigned reads = 0, writes = 0, written = 0, concurrent = 0;
    void sample(const std::vector<Bit>& state, int edge, bool count) {
        const bool r = state[re], w = state[we];
        if (!r && !w) return;
        auto address = [&](const Bus& bus) {
            int n = 0;
            for (auto i = bus.rbegin(); i != bus.rend(); ++i) n = n * 2 + state[*i];
            return n;
        };
        const int a = address(ra), b = address(wa);
        if ((r && a >= depth) || (w && b >= depth) ||
            (r && w && (role != "masks" || a == b))) {
            throw std::runtime_error(role + " illegal bank access on sample " + std::to_string(edge));
        }
        if (r) std::copy_n(mem.data() + width * a, width, held.begin());
        unsigned bits = 0;
        if (w) {
            for (int i = 0; i < width; ++i) {
                if (!state[mask[i / 8]]) continue;
                mem[width * b + i] = state[wd[i]];
                ++bits;
            }
            require(bits == unsigned(role == "metadata" ? 32 : width), "unexpected mask on " + role);
        }
        if (count) {
            reads += r;
            writes += w;
            written += bits;
            concurrent += r && w;
        }
    }
};

void unpack(const std::string& text, std::vector<Bit>& data) {
    std::fill(data.begin(), data.end(), 0);
    size_t n = 0;
    for (auto it = text.rbegin(); it != text.rend(); ++it) {
        auto c = *it;
        int v = c >= '0' && c <= '9' ? c-'0' : c >= 'a' && c <= 'f' ? c-'a'+10 :
                c >= 'A' && c <= 'F' ? c-'A'+10 : -1;
        if (v < 0) throw std::runtime_error("invalid hex");
        for (int j = 0; j < 4; ++j, ++n, v >>= 1) {
            if (n < data.size()) data[n] = v & 1;
            else if (v) throw std::runtime_error("trace field too wide");
        }
    }
}
} // namespace

int main(int argc, char** argv) try {
    require(argc == 9, "replay graph trace result seed samples begin end bank_events");
    const int seed = std::stoi(argv[4]), samples = std::stoi(argv[5]);
    const int begin = std::stoi(argv[6]), end = std::stoi(argv[7]);
    require((seed == 0 || seed == 1) && begin > 0 && begin < end && end <= samples, "invalid window");
    std::ifstream g(argv[1]), trace(argv[2]);
    std::ofstream output(argv[3]), events(argv[8]);
    int nn, ni, no, nf, ng, nb;
    require((g >> nn >> ni >> no >> nf >> ng >> nb) && nn > 2 && ni == 1626 && no == 691 &&
            nf > 0 && ng > 0 && nb == 16 && trace && output && events, "invalid header or paths");
    auto pin = [&]() {
        int p;
        require((g >> p) && p >= 0 && p < nn, "invalid net");
        return p;
    };
    auto bus = [&](int size) {
        Bus b(size);
        for (int& p : b) p = pin();
        return b;
    };
    const Bus pi = bus(ni), po = bus(no);
    Bus d(nf), q(nf);
    for (int i = 0; i < nf; ++i) {
        d[i] = pin();
        q[i] = pin();
    }
    std::vector<Gate> gates(ng);
    for (auto& cell : gates) {
        cell.out = pin();
        int n;
        require((g >> cell.lut >> n) && n >= 1 && n <= 6, "bad gate");
        for (int i = 0; i < n; ++i) cell.a[i] = pin();
    }
    std::vector<Bit> cur(nn), old(nn), next(nf), input(ni), target(no), mask(no);
    std::vector<unsigned> tc(nn), high(nn);
    cur[1] = 1;
    for (int p : q) cur[p] = seed;
    std::vector<Bank> banks(nb);
    for (auto& ram : banks) {
        int aw;
        require((g >> ram.role >> ram.depth >> ram.width >> aw) && aw > 0 && aw <= 10 &&
                ram.depth > 0 && ram.depth <= (1 << aw) && ram.width > 0 && ram.width <= 512,
                "bad bank");
        ram.re = pin();
        ram.we = pin();
        ram.ra = bus(aw);
        ram.wa = bus(aw);
        ram.mask = bus((ram.width + 7)/8);
        ram.wd = bus(ram.width);
        ram.rd = bus(ram.width);
        ram.mem.assign(ram.depth * ram.width, seed);
        ram.held.assign(ram.width, seed);
        for (int p : ram.rd) cur[p] = seed;
    }
    std::string x, y, m;
    require(!(g >> x), "unused graph input");
    uint64_t checked = 0;
    for (int e = 0; e < samples; ++e) {
        require(bool(trace >> x >> y >> m), "short trace");
        unpack(x, input);
        unpack(y, target);
        unpack(m, mask);
        for (int i = 0; i < ni; ++i) cur[pi[i]] = input[i];
        for (const auto& cell : gates) {
            const int* a = cell.a;
            unsigned idx = cur[a[0]] | (cur[a[1]] << 1) | (cur[a[2]] << 2) |
                           (cur[a[3]] << 3) | (cur[a[4]] << 4) | (cur[a[5]] << 5);
            cur[cell.out] = (cell.lut >> idx) & 1u;
        }
        for (int i = 0; i < no; ++i) {
            if ((cur[po[i]] & mask[i]) != target[i]) {
                std::cerr << "mismatch sample " << e << " bit " << i << " net " << po[i]
                          << " actual " << int(cur[po[i]]) << " expected " << int(target[i]) << '\n';
                return 2;
            }
            checked += mask[i];
        }
        bool count = e >= begin && e < end;
        if (count) {
            for (int i = 0; i < nn; ++i) {
                tc[i] += cur[i] ^ old[i];
                high[i] += cur[i];
            }
        }
        if (e+1 >= begin && e < end) old = cur;
        for (int i = 0; i < nf; ++i) next[i] = 1 - cur[d[i]];
        // No legal transaction is accepted before the first reset edge.
        if (e != 0) for (auto& ram : banks) ram.sample(cur, e, count);
        for (int i = 0; i < nf; ++i) cur[q[i]] = next[i];
        for (const auto& ram : banks)
            for (int i = 0; i < ram.width; ++i) cur[ram.rd[i]] = ram.held[i];
    }
    require(!(trace >> x) && checked, "extra samples or no observations");
    for (int i = 0; i < nn; ++i) output << tc[i] << ' ' << high[i] << '\n';
    for (const auto& b : banks)
        events << b.role << ' ' << b.reads << ' ' << b.writes << ' ' << b.written << ' ' << b.concurrent << '\n';
    require(output.flush() && events.flush(), "trace output failure");
    std::cout << "PASS " << samples << " samples, " << checked << " checked bits, "
              << end-begin << " priced intervals, seed " << seed << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

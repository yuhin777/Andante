// Settled pre-edge replay for one Folded boundary or a complete two-core cluster.
// Match gates.cpp's graph, hexadecimal trace and two output tables. The external
// clock is priced separately. The only sequential cell is DFFHQNx1 (QN = !D).
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bit = std::uint8_t;
using Id = std::uint32_t;
using Bus = std::vector<Id>;

void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

enum Source : Bit { Missing, AwaitRam, Constant, Input, InvertedQ, Comb, Ram };

// Keep the LUT and hot propagation data in one record. The fanout span stores
// pin-tagged net numbers. An input transition toggles that pin's LUT address
// bit, even if another changing pin has already put this node on the queue.
struct alignas(32) Node {
    std::uint64_t lut = 0;
    Id first = 0, stop = 0;
    std::uint32_t transitions = 0, high = 0, level = 0;
    Bit index = 0, value = 0;
    Source source = Missing;
};
static_assert(sizeof(Node) == 32, "check event record packing");
constexpr Bit Queued = 128;
constexpr Id Dpin = 7;
struct Gate {
    Id out, n, input[6];
};

struct Bank {
    std::string role;
    int depth, width;
    Id re, we;
    bool dual, tag;
    Bus ra, wa, mask, wd, rd;
    std::vector<Bit> mem;
    std::uint64_t reads = 0, writes = 0, written = 0, concurrent = 0;

    void sample(const std::vector<Node>& cells, int edge, bool count, Bus& pending) {
        const bool r = cells[re].value, w = cells[we].value;
        if (!r && !w) return;
        auto address = [&](const Bus& bus) {
            int n = 0;
            for (auto it = bus.rbegin(); it != bus.rend(); ++it) n = n*2 + cells[*it].value;
            return n;
        };
        const int a = r ? address(ra) : 0;
        const int b = w ? address(wa) : 0;
        if (a >= depth || b >= depth || (r && w && (!dual || a == b)))
            throw std::runtime_error(role + " illegal bank access on sample " + std::to_string(edge));

        // The settled read pins hold the previous response. Do not publish
        // the pending response until every bank has sampled this edge.
        if (r) {
            const Bit *row = mem.data() + a*width;
            for (int j = 0; j < width; ++j)
                if (row[j] != cells[rd[j]].value) pending.push_back(rd[j]);
        }
        unsigned bits = 0;
        if (w) {
            Bit *row = mem.data() + b*width;
            for (int j = 0; j < width; ++j) {
                if (!cells[mask[tag ? j/49 : j/8]].value) continue;
                row[j] = cells[wd[j]].value;
                ++bits;  // Count only installed bits in each enabled group.
            }
            // Byte pins do not imply arbitrary byte writes. Each metadata
            // transaction selects one aligned half, and TMEM uses 32-bit cells.
            bool legal = bits != 0;
            if (tag) legal = bits == 49;
            else if (role == "metadata") {
                const int select = address(mask);
                legal = select == 0x0f || select == 0xf0;
            } else if (role == "tmem") {
                for (unsigned i = 0; i < mask.size(); ++i)
                    legal &= cells[mask[i]].value == cells[mask[i - i%4]].value;
            } else if (role != "l1d" && role != "l2" && role != "smem")
                legal = bits == unsigned(width);
            if (!legal)
                throw std::runtime_error(role + " invalid write mask on sample " + std::to_string(edge));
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
    std::size_t n = 0;
    for (auto it = text.rbegin(); it != text.rend(); ++it) {
        const char c = *it;
        int v = c >= '0' && c <= '9' ? c-'0' : c >= 'a' && c <= 'f' ? c-'a'+10 :
                c >= 'A' && c <= 'F' ? c-'A'+10 : -1;
        require(v >= 0, "invalid hex");
        for (int j = 0; j < 4; ++j, ++n, v >>= 1) {
            if (n < data.size()) data[n] = v & 1;
            else require(!v, "trace field too wide");
        }
    }
    if (n < data.size()) std::fill(data.begin()+n, data.end(), 0);
}

class Engine {
    std::vector<Node> cells;
    Bus pi, po, pins;
    Bus pending, arriving;
    std::vector<Bus> queue;
    std::vector<Bank> banks;
    Id last = 0;
    std::uint32_t remaining = 0, charge = 0;
    std::uint64_t checked = 0;

    // Every source changes at most once per sample. All fanouts are strictly
    // deeper, so each scheduled LUT sees its final address before evaluation.
    // A rise contributes all remaining priced samples until revoked by a fall.
    // Thus high time also works for a clipped window and a long unchanged net.
    void flip(Id p) {
        Node& n = cells[p];
        n.value ^= 1;
        n.transitions += charge;
        if (n.value) n.high += remaining;
        else n.high -= remaining;
        for (Id j = n.first; j < n.stop; ++j) {
            const Id event = pins[j], id = event >> 3, pin = event & 7;
            if (pin == Dpin) {
                // After bootstrap Q already equals !D(previous). Exactly one
                // D transition implies exactly one Q transition next edge.
                pending.push_back(id);
                continue;
            }
            Node& dst = cells[id];
            dst.index ^= Bit(1u << pin);
            if (!(dst.index & Queued)) {
                dst.index |= Queued;
                queue[dst.level].push_back(id);
                last = std::max(last, dst.level);
            }
        }
    }

    void settle(const std::vector<Bit>& input) {
        arriving.swap(pending);
        last = 0;
        for (Id p : arriving) flip(p);
        arriving.clear();
        for (Id i = 0; i < pi.size(); ++i)
            if (cells[pi[i]].value != input[i]) flip(pi[i]);
        for (Id level = 1; level <= last; ++level) {
            auto& todo = queue[level];
            for (Id id : todo) {
                Node& n = cells[id];
                n.index ^= Queued;
                if (((n.lut >> n.index) & 1u) != n.value) flip(id);
            }
            todo.clear();
        }
    }

public:
    // Bootstrap with sample zero. This sample never accepts a bank access
    // and never belongs to the priced window. Drop the dense temporary graph
    // after constructing the compact fanout lists and first pending edges.
    void build(std::istream& g, std::istream& trace, int seed, int intervals) {
        int nn, ni, no, nf, ng, nb;
        require(bool(g >> nn >> ni >> no >> nf >> ng >> nb), "missing graph header");
        const bool sync_tag = nb == 111 || nb == 143;
        const bool cluster = ni == 975 && no == 4214 && (nb == 110 || nb == 142 || sync_tag);
        const bool folded = ni == 1626 && no == 691 && nb == 16;
        require((cluster || folded) && nn > 2 && nn <= (1<<29) && nf > 0 && ng > 0 &&
                std::int64_t(ni) + nf + ng + 2 <= nn, "invalid graph geometry");
        cells.resize(nn);
        cells[0].source = cells[1].source = Constant;
        cells[1].value = 1;
        auto pin = [&]() {
            int p;
            require((g >> p) && p >= 0 && p < nn, "invalid net");
            return Id(p);
        };
        auto bus = [&](int size) {
            Bus b(size);
            for (Id& p : b) p = pin();
            return b;
        };
        auto drive = [&](Id p, Source kind, Bit value) {
            Node& n = cells[p];
            require(n.source == Missing || (n.source == AwaitRam && kind == Ram),
                    "multiple drivers or non-topological graph");
            n.source = kind;
            n.value = value;
        };
        std::string x;
        require(bool(trace >> x), "missing first sample");
        std::vector<Bit> initial(ni);
        unpack(x, initial);
        pi = bus(ni);
        po = bus(no);
        for (int i = 0; i < ni; ++i) drive(pi[i], Input, initial[i]);
        Bus d(nf), q(nf);
        for (int i = 0; i < nf; ++i) {
            d[i] = pin();
            q[i] = pin();
            drive(q[i], InvertedQ, Bit(seed));
            ++cells[d[i]].stop;
        }

        Id max_level = 0;
        std::vector<Gate> gates(ng);
        for (Gate& gate : gates) {
            gate.out = pin();
            drive(gate.out, Comb, 0);
            Node& n = cells[gate.out];
            require((g >> n.lut >> gate.n) && gate.n && gate.n <= 6, "invalid LUT");
            for (Id i = 0; i < gate.n; ++i) {
                const Id src = gate.input[i] = pin();
                require(src != gate.out, "combinational self-loop");
                Node& parent = cells[src];
                if (parent.source == Missing) parent.source = AwaitRam;
                n.level = std::max(n.level, parent.level + 1);
                ++parent.stop;
            }
            max_level = std::max(max_level, n.level);
        }
        queue.resize(max_level+1);
        // Both cluster arms share the physical L2. Only the synchronous
        // variant adds a tag bank. Folded unit fixtures have their own layout.
        std::map<std::string, int> inventory;
        if (cluster) {
            inventory = {{"iram",2}, {"l1d",8}, {"l2",4}, {"tmem",32}, {"smem",64}};
            if (sync_tag) inventory["l2tag"] = 1;
            if (nb >= 142)
                inventory.insert({{"key",4}, {"candidate",16}, {"metadata",2}, {"masks",2}, {"query",8}});
        }
        banks.resize(nb);
        for (auto& ram : banks) {
            int aw;
            require((g >> ram.role >> ram.depth >> ram.width >> aw) && aw > 0 && aw <= 12 &&
                    ram.depth > 0 && ram.depth <= (1 << aw) && ram.width > 0 && ram.width <= 512,
                    "invalid bank geometry");
            const auto& k = ram.role;
            ram.dual = k == "masks" || k == "smem" || k == "tmem";
            ram.tag = k == "l2tag";
            if (cluster) require(--inventory[k] >= 0, "unexpected bank role or count");
            else require(k == "masks" || k == "key" || k == "candidate" || k == "metadata" ||
                         k == "query", "unexpected bank role");
            if (ram.tag) require(ram.depth == 512 && ram.width == 196 && aw == 9,
                                 "bad l2tag geometry");
            if (k == "metadata") require(ram.width == 64, "bad metadata geometry");
            ram.re = pin();
            ram.we = pin();
            ram.ra = bus(aw);
            ram.wa = bus(aw);
            if (!ram.dual) require(ram.ra == ram.wa, "different addresses on 1RW SRAM");
            ram.mask = bus(ram.tag ? 4 : (ram.width+7)/8);
            ram.wd = bus(ram.width);
            ram.rd = bus(ram.width);
            ram.mem.assign(ram.depth * ram.width, Bit(seed));
            for (Id p : ram.rd) drive(p, Ram, Bit(seed));
        }
        require(!(g >> x), "unused graph input");
        auto bound = [&](Id p) {
            const Source s = cells[p].source;
            require(s != Missing && s != AwaitRam, "undriven net");
        };
        for (Id p : po) bound(p);
        for (const auto& ram : banks) {
            bound(ram.re);
            bound(ram.we);
            for (const Bus *b : {&ram.ra, &ram.wa, &ram.mask, &ram.wd})
                for (Id p : *b) bound(p);
        }

        std::uint64_t edges = 0;
        for (Node& n : cells) {
            require(n.source != AwaitRam, "undriven LUT input");
            edges += n.stop;
            require(edges <= std::numeric_limits<Id>::max(), "too many gate connections");
            n.stop = n.first = Id(edges);
        }
        pins.resize(edges);
        for (const Gate& gate : gates) {
            Node& n = cells[gate.out];
            for (Id j = 0; j < gate.n; ++j) {
                Node& src = cells[gate.input[j]];
                n.index |= Bit(src.value << j);
                pins[--src.first] = (gate.out << 3) | j;
            }
            n.value = Bit((n.lut >> n.index) & 1u);
        }
        for (int i = 0; i < nf; ++i) {
            bound(d[i]);
            Node& src = cells[d[i]];
            pins[--src.first] = (q[i] << 3) | Dpin;
            if (cells[q[i]].value == src.value) pending.push_back(q[i]);
        }
        for (Node& n : cells) n.high = n.value ? intervals : 0;
    }

    bool run(std::istream& trace, int samples, int begin, int end) {
        std::vector<Bit> input(pi.size()), target(po.size()), mask(po.size());
        std::string x, y, m;
        for (int e = 0; e < samples; ++e) {
            if (e) {
                require(bool(trace >> x), "short trace");
                unpack(x, input);
                remaining = std::max(0, end-std::max(begin,e));
                charge = e >= begin && e < end;
                settle(input);
            }
            require(bool(trace >> y >> m), "missing observation");
            unpack(y, target);
            unpack(m, mask);
            for (Id i = 0; i < po.size(); ++i) {
                const Bit bit = cells[po[i]].value;
                if ((bit & mask[i]) != target[i]) {
                    std::cerr << "mismatch sample " << e << " bit " << i << " net " << po[i]
                              << " actual " << int(bit) << " expected " << int(target[i]) << '\n';
                    return false;
                }
                checked += mask[i];
            }
            if (e) for (Bank& ram : banks) ram.sample(cells, e, charge, pending);
        }
        require(!(trace >> x) && checked, "extra samples or no observations");
        return true;
    }

    void write(std::ostream& output, std::ostream& events, int intervals, int samples, int seed) const {
        for (const Node& n : cells) {
            require(n.transitions <= unsigned(intervals) && n.high <= unsigned(intervals),
                    "impossible transition or high count");
            output << n.transitions << ' ' << n.high << '\n';
        }
        for (const auto& b : banks)
            events << b.role << ' ' << b.reads << ' ' << b.writes << ' ' << b.written << ' ' << b.concurrent << '\n';
        require(output.flush() && events.flush(), "trace output failure");
        std::cout << "PASS " << samples << " samples, " << checked << " checked bits, "
                  << intervals << " priced intervals, seed " << seed << '\n';
    }
};
} // namespace

int main(int argc, char** argv) try {
    std::ios::sync_with_stdio(false);
    require(argc == 9, "replay graph trace result seed samples begin end bank_events");
    const int seed = std::stoi(argv[4]), samples = std::stoi(argv[5]);
    const int begin = std::stoi(argv[6]), end = std::stoi(argv[7]);
    require((seed == 0 || seed == 1) && begin > 0 && begin < end && end <= samples, "invalid window");
    std::ifstream graph(argv[1]), trace(argv[2]);
    std::ofstream output(argv[3]), events(argv[8]);
    require(graph && trace && output && events, "invalid path");
    Engine sim;
    sim.build(graph, trace, seed, end-begin);
    if (!sim.run(trace, samples, begin, end)) return 2;
    sim.write(output, events, end-begin, samples, seed);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

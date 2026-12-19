// Settled pre-edge replay for one Folded boundary or a complete two-core cluster.
// Accept gates.cpp's hexadecimal trace or the cluster's sparse XOR capture. The
// clock is priced separately. The only sequential cell is DFFHQNx1 (QN = !D).
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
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

struct Options {
    bool packed = false;
    int first = 0, limit = 0, reset = 0, warm = 0, span = 0;
    fs::path stage, idle;
};

// Each XOR field starts at a word boundary. Retain raw observations even
// while masked off, since a subsequent sample may change only the mask.
struct Frame {
    std::vector<Bit> input, expected, mask;

    static Id little(std::istream& f, int bytes) {
        Id v = 0;
        for (int j = 0; j < bytes; ++j) {
            int c = f.get();
            require(c != EOF, "short XOR trace");
            v |= Id(c) << (8*j);
        }
        return v;
    }

    void read(std::istream& f, bool packed, int sample) {
        if (!packed) {
            std::string x, y, m;
            require(bool(f >> x), "short trace");
            require(bool(f >> y >> m), "missing observation");
            unpack(x, input);
            unpack(y, expected);
            unpack(m, mask);
            return;
        }
        const Id wi = (input.size()+31)/32, wo = (expected.size()+31)/32;
        Id next = 0;
        for (Id n = little(f, 2); n; --n) {
            Id index = little(f, 2), diff = little(f, 4);
            require(index >= next && index < wi+2*wo && diff, "invalid XOR index or delta");
            next = index+1;
            auto& field = index < wi ? input : index < wi+wo ? expected : mask;
            const Id base = index < wi ? 0 : index < wi+wo ? wi : wi+wo;
            while (diff) {
                const Id bit = 32*(index-base) + __builtin_ctz(diff);
                require(bit < field.size(), "nonzero XOR padding");
                field[bit] ^= 1;
                diff &= diff-1;
            }
        }
        if (!sample) require(std::count(mask.begin(), mask.end(), 1) == 0, "unmasked XOR reset");
    }
};

struct Activity {
    std::vector<std::array<Id, 2>> nets;
    std::vector<std::array<std::uint64_t, 4>> events;
};

class Engine {
    Frame frame;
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
    void build(std::istream& g, std::istream& trace, int seed, int intervals, const Options& opt) {
        int nn, ni, no, nf, ng, nb;
        require(bool(g >> nn >> ni >> no >> nf >> ng >> nb), "missing graph header");
        const bool sync_tag = nb == 111 || nb == 143;
        const bool cluster = ni == 975 && no == 4214 && (nb == 110 || nb == 142 || sync_tag);
        const bool folded = ni == 1626 && no == 691 && nb == 16;
        require((cluster || folded) && nn > 2 && nn <= (1<<29) && nf > 0 && ng > 0 &&
                std::int64_t(ni) + nf + ng + 2 <= nn, "invalid graph geometry");
        require(cluster || (!opt.packed && opt.idle.empty()), "XOR and idle require a cluster");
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
        frame.input.resize(ni);
        frame.expected.resize(no);
        frame.mask.resize(no);
        frame.read(trace, opt.packed, 0);
        pi = bus(ni);
        po = bus(no);
        for (int i = 0; i < ni; ++i) drive(pi[i], Input, frame.input[i]);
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

    // The high counter includes the remaining priced samples at the present
    // level. Remove that tail at each cut before subtracting the prefix.
    Activity capture(Id tail = 0, const Activity* prefix = nullptr) const {
        Activity a;
        a.nets.reserve(cells.size());
        for (Id i = 0; i < cells.size(); ++i) {
            const auto& n = cells[i];
            const Id tc = prefix ? prefix->nets[i][0] : 0;
            const Id high = (prefix ? prefix->nets[i][1] : 0) + n.value*tail;
            require(tc <= n.transitions && high <= n.high, "invalid counter cut");
            a.nets.push_back({n.transitions-tc, n.high-high});
        }
        for (Id i = 0; i < banks.size(); ++i) {
            const Bank& b = banks[i];
            a.events.push_back({b.reads, b.writes, b.written, b.concurrent});
            if (prefix) for (Id j = 0; j < 4; ++j) {
                require(a.events.back()[j] >= prefix->events[i][j], "invalid bank cut");
                a.events.back()[j] -= prefix->events[i][j];
            }
        }
        return a;
    }

    void write(const Activity& a, const fs::path& result, const fs::path& events, Id steps) const {
        std::ofstream out(result), ram(events);
        require(out && ram, "invalid output path");
        for (auto [tc, high] : a.nets) {
            require(tc <= steps && high <= steps && tc <= 2*std::min(high, steps-high)+1,
                    "impossible transition or high count");
            out << tc << ' ' << high << '\n';
        }
        for (Id i = 0; i < banks.size(); ++i) {
            ram << banks[i].role;
            for (auto v : a.events[i]) ram << ' ' << v;
            ram << '\n';
        }
        require(out.flush() && ram.flush(), "trace output failure");
    }

    bool run(std::istream& trace, int samples, int begin, int end, const Options& opt, Activity& stage) {
        int reads = 0, addresses = 0, writes = 0;
        std::vector<std::array<Id, 2>> full(pi.size()), part(pi.size());
        for (int e = 0; e < samples; ++e) {
            if (e) {
                frame.read(trace, opt.packed, e);
                remaining = std::max(0, end-std::max(begin,e));
                charge = e >= begin && e < end;
                // Independently sum sampled PI levels and incoming transitions
                // to check the event engine and the two counter cuts.
                if (charge) for (Id i = 0; i < pi.size(); ++i) {
                    const Bit value = frame.input[i], delta = value != cells[pi[i]].value;
                    full[i][0] += delta;
                    full[i][1] += value;
                    if (e >= opt.first && e < opt.limit) {
                        part[i][0] += delta;
                        part[i][1] += value;
                    }
                }
                settle(frame.input);
            }
            for (Id i = 0; i < po.size(); ++i) {
                const Bit bit = cells[po[i]].value;
                const Bit mask = frame.mask[i], want = frame.expected[i] & (opt.packed ? mask : 1);
                if ((bit & mask) != want) {
                    std::cerr << "mismatch sample " << e << " bit " << i << " net " << po[i]
                              << " actual " << int(bit) << " expected " << int(want) << '\n';
                    return false;
                }
                checked += mask;
            }
            if (opt.reset) {
                const auto& x = frame.input;
                require(x[0] == (e >= opt.reset), "cluster reset timing");
                if (opt.packed && !x[0]) require(!checked, "unmasked XOR reset");
                // Single-beat AXI on the cluster side of the preload mux.
                if (x[0]) {
                    reads += (x[445] && cells[po[3470]].value) - (x[446] && cells[po[3552]].value);
                    addresses += x[966] && cells[po[3553]].value;
                    writes += x[967] && cells[po[3635]].value;
                    if (x[968] && cells[po[4213]].value) { --addresses; --writes; }
                    require(reads >= 0 && addresses >= 0 && writes >= 0, "unexpected AXI response");
                }
            }
            if (e) for (Bank& ram : banks) ram.sample(cells, e, charge, pending);
            // Cut after sampling the banks and before applying any pending responses.
            if (e+1 == opt.first) stage = capture(end-opt.first);
            if (e+1 == opt.limit) stage = capture(end-opt.limit, &stage);
        }
        if (!opt.packed) trace >> std::ws;
        require(trace.peek() == EOF && trace.eof() && !trace.bad() && checked,
                "extra samples or no observations");
        require(!reads && !addresses && !writes, "outstanding AXI traffic");
        for (Id i = 0; i < pi.size(); ++i) {
            const auto& n = cells[pi[i]];
            require(n.transitions == full[i][0] && n.high == full[i][1], "input accounting");
            if (opt.first) require(stage.nets[pi[i]] == part[i], "stage input accounting");
        }
        return true;
    }

    void parked() const {
        const auto& in = frame.input;
        require(in[0] && !in[1] && !in[2] && in[3] && !in[4] && !in[368] &&
                !in[446] && !in[968], "cluster not parked or AXI response valid");
        auto all = [&](Id first, Id count, Bit v) {
            for (Id i = first; i < first+count; ++i)
                require(cells[po[i]].value == v, "cluster exit status");
        };
        all(889, 1, 1);     // DONE
        all(890, 4, 0);     // first error
        all(3327, 15, 1);   // cores, L1Ds, engines and L2
        for (Id i : {3470, 3553, 3635}) all(i, 1, 0);  // AR, AW and W valid
        for (const auto& b : banks)
            require(cells[b.re].value == (b.role == "iram") && !cells[b.we].value,
                    "unexpected idle bank command");
    }

    void idle(int samples, const Options& opt) {
        // The last captured edge has already sampled every bank. Keep its
        // pending updates, the entire data image and all invalid bus payloads.
        parked();
        Id qualified = 0;
        for (Id i = 0; i < po.size(); ++i) {
            if (i <= 3470 || i == 3552 || i == 3553 || i == 3635 || i == 4213)
                require(frame.mask[i], "incomplete parked output mask");
            qualified += frame.mask[i];
        }
        // Empty-queue READY equations from openbpu4/sim/absolute_service.h.
        constexpr std::array<Id, 3> ready{445, 966, 967};
        auto service = [](std::uint64_t tick) {
            const auto ps = tick*3333, slot = ps/5000;
            const bool strobe = ps%5000 < 3333;
            return std::array<Bit, 3>{strobe && slot%5 != 0, strobe && slot%7 != 1,
                                      strobe && slot%3 != 2};
        };
        int tick = samples-opt.reset;
        for (Id j = 0; j < ready.size(); ++j)
            require(frame.input[ready[j]] == service(tick-1)[j], "wrong AXI service phase");
        std::ofstream log(opt.idle/"stability.tsv");
        log << "block\tstart\tlimit\tsteps\tnets\ttoggling\ttransitions\thigh\tff_transitions"
               "\tbank_reads\tbank_writes\tqualified_end_bits\tstatus_checks\tpending_end\n";
        Activity first;
        for (int block = 0; block < 4; ++block) {
            const int start = tick, steps = block ? opt.span : opt.warm;
            for (auto& n : cells) { n.transitions = 0; n.high = n.value*steps; }
            for (auto& b : banks) b.reads = b.writes = b.written = b.concurrent = 0;
            std::array<Id, 3> tc{}, hi{};
            for (int i = 0; i < steps; ++i, ++tick) {
                const auto value = service(tick);
                for (Id j = 0; j < ready.size(); ++j) {
                    tc[j] += frame.input[ready[j]] != value[j];
                    hi[j] += value[j];
                    frame.input[ready[j]] = value[j];
                }
                charge = 1;
                remaining = steps-i;
                settle(frame.input);
                parked();
                for (auto& b : banks) b.sample(cells, tick, true, pending);
            }
            for (Id j = 0; j < ready.size(); ++j) {
                const auto& n = cells[pi[ready[j]]];
                require(n.transitions == tc[j] && n.high == hi[j], "READY accounting");
            }
            // Every qualified bit matched on entry and must remain stable.
            for (Id i = 0; i < po.size(); ++i)
                require(!frame.mask[i] || !cells[po[i]].transitions, "idle output changed");
            std::uint64_t toggling = 0, transitions = 0, high = 0, ff = 0, reads = 0, writes = 0;
            for (const auto& n : cells) {
                toggling += n.transitions != 0;
                transitions += n.transitions;
                high += n.high;
                if (n.source == InvertedQ) ff += n.transitions;
            }
            for (const auto& b : banks) { reads += b.reads; writes += b.writes; }
            require(reads == 2ull*steps && !writes && pending.empty() && (!block || !ff),
                    "idle state not settled");
            log << block << '\t' << start << '\t' << tick << '\t' << steps << '\t' << cells.size()
                << '\t' << toggling << '\t' << transitions << '\t' << high << '\t' << ff << '\t'
                << reads << '\t' << writes << '\t' << qualified << '\t' << steps << '\t' << pending.size() << '\n';
            if (block == 1) first = capture();
            if (block > 1) {
                const auto next = capture();
                require(next.nets == first.nets && next.events == first.events, "unequal idle windows");
            }
        }
        require(bool(log.flush()), "idle stability output failure");
        write(first, opt.idle/"activity.tc", opt.idle/"banks.tsv", opt.span);
    }

    void report(int intervals, int samples, int seed) const {
        std::cout << "PASS " << samples << " samples, " << checked << " checked bits, "
                  << intervals << " priced intervals, seed " << seed << '\n';
    }
};
} // namespace

int main(int argc, char** argv) try {
    std::ios::sync_with_stdio(false);
    require(argc >= 9, "replay graph trace result seed samples begin end bank_events "
            "[--xor] [--stage FIRST LIMIT DIR] [--idle RESET_SAMPLES WARMUP SPAN DIR]");
    auto number = [](std::string s) {
        std::size_t used;
        const int n = std::stoi(s, &used);
        require(used == s.size(), "invalid integer");
        return n;
    };
    const int seed = number(argv[4]), samples = number(argv[5]);
    const int begin = number(argv[6]), end = number(argv[7]);
    require((seed == 0 || seed == 1) && begin > 0 && begin < end && end <= samples, "invalid window");
    Options opt;
    for (int i = 9; i < argc;) {
        const std::string flag = argv[i++];
        if (flag == "--xor" && !opt.packed) opt.packed = true;
        else if (flag == "--stage" && !opt.first && i+3 <= argc) {
            opt.first = number(argv[i++]);
            opt.limit = number(argv[i++]);
            opt.stage = argv[i++];
            require(begin <= opt.first && opt.first < opt.limit && opt.limit <= end &&
                    fs::is_directory(opt.stage), "invalid stage");
        } else if (flag == "--idle" && !opt.reset && i+4 <= argc) {
            opt.reset = number(argv[i++]);
            opt.warm = number(argv[i++]);
            opt.span = number(argv[i++]);
            opt.idle = argv[i++];
            // 175000 core ticks span 116655 service slots, a whole number
            // of 5 x 7 x 3 mask periods, and restore the strobe phase.
            require(opt.reset == begin && end == samples && opt.warm > 0 &&
                    opt.span > 0 && opt.span%175000 == 0 && fs::is_directory(opt.idle) &&
                    samples+std::int64_t(opt.warm)+3LL*opt.span <= std::numeric_limits<int>::max(),
                    "invalid idle window");
        } else throw std::runtime_error("unknown, repeated or incomplete option");
    }
    std::set<fs::path> files;
    auto reserve = [&](const fs::path& p) {
        require(files.insert(fs::weakly_canonical(fs::absolute(p))).second, "overlapping paths");
    };
    for (int i : {1, 2, 3, 8}) reserve(argv[i]);
    for (const auto& dir : {opt.stage, opt.idle}) if (!dir.empty()) {
        reserve(dir/"activity.tc");
        reserve(dir/"banks.tsv");
    }
    if (opt.reset) reserve(opt.idle/"stability.tsv");
    std::ifstream graph(argv[1]), trace(argv[2], std::ios::binary);
    require(graph && trace, "invalid path");
    Engine sim;
    sim.build(graph, trace, seed, end-begin, opt);
    Activity stage;
    if (!sim.run(trace, samples, begin, end, opt, stage)) return 2;
    const auto full = sim.capture();
    if (opt.reset) sim.idle(samples, opt);
    if (opt.first) sim.write(stage, opt.stage/"activity.tc", opt.stage/"banks.tsv", opt.limit-opt.first);
    sim.write(full, argv[3], argv[8], end-begin);
    sim.report(end-begin, samples, seed);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}

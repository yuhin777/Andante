#include "Vtb_score.h"
#include "arithmetic.h"
#include <vector>

struct Expected {
    int line = -1, address = -1;
    int key = -1, row = -1;
    bool read = false, live = false, partial = false, lo = false, hi = false;
    bool mf = false, add = false, rank = false;
    int sums[8] = {};
    unsigned active = 0;
    uint32_t low = 0, high = 0, product = 0, sum = 0, ordered = 0;
};

struct Group {
    int heads = 64;
    int group = 0;
    int bounds[2] = {16,16};
    Vector q[2][64], k[16];
    int interval() const { return 2*heads; }
    int pairs(int row) const { return (std::clamp(bounds[row] - group*16, 0, 16) + 1)/2; }
    int phases() const { return pairs(0) + pairs(1); }
    int length() const { return phases()*interval() + 56; }
    int release() const {
        const int last_rows = pairs(0) == pairs(1) ? 2 : 1;
        return (phases() - last_rows)*interval() + 7;
    }
    void fill(std::mt19937 &rng) {
        for (auto &row : q) for (auto &v : row) v.randomize(rng);
        for (auto &v : k) v.randomize(rng);
    }
    std::vector<Expected> oracle() const {
        std::vector<Expected> events(length());
        for (int t = 0; t < 16; ++t) {
            for (int r = 0; r < 2; ++r) {
                // One half-plane line holds two keys. The second row uses
                // both retained halves and the same two scale words.
                int pair_index = t / 2;
                if (pair_index >= pairs(r)) continue;
                bool first = r == 0 || pair_index >= pairs(0);
                int phase = std::min(pairs(0), pair_index) + std::min(pairs(1), pair_index);
                int base = (phase + !first)*interval();
                if (!(t & 1) && first) {
                    events[base].line = 16;
                    events[base+1].line = t/2;
                    events[base+6].line = 8+t/2;
                }
                bool live = group*16 + t < bounds[r];
                float lanes[4] = {};
                for (int h = 0; h < heads; h += 2) {
                    int lane = h/2%4;
                    // Reverse adjacent key order on alternate lanes. Odd
                    // and even heads for a key remain eight cycles apart.
                    int odd = base + 2 + 16*(h/8) + 2*lane + ((lane ^ t) & 1);
                    float pair = 0;
                    for (int j = 1; j >= 0; --j) {
                        int edge = odd + 8*(1-j);
                        events[edge].address = r*64 + h+j;
                        events[edge].live = live;
                        if (!live) continue;
                        // Any live consumer requires one read at the first
                        // slot, even if that slot's own key is masked.
                        events[edge & ~1].read = true;
                        auto &v = q[r][h+j];
                        Terms a(v,k[t]);
                        auto &p = events[edge+8];
                        p.partial = true;
                        for (int i = 0; i < 8; ++i) p.sums[i] = a.sum[i];
                        for (int i = 0; i < 4; ++i) p.active |= int(a.active[i]) << i;
                        // The scanner saturates finite overflow before feedback and ReLU.
                        auto saturate = [](uint32_t x) { return (x & 0x7fffffff) == 0x7f800000 ? x-1 : x; };
                        uint32_t low = saturate(a.half(0,0)), high = saturate(a.half(1,low));
                        events[edge+12].lo = events[edge+20].hi = true;
                        events[edge+12].low = low;
                        events[edge+20].high = high;
                        float relu = std::max(0.0f,fp32(high));
                        pair = j ? relu*v.weight : std::fma(relu,v.weight,pair);
                        events[edge+28].mf = true;
                        events[edge+28].product = bits(pair);
                    }
                    if (live) {
                        lanes[lane] += pair;
                        events[odd+44].add = true;
                        events[odd+44].sum = bits(lanes[lane]);
                    }
                }
                if (!live) continue;
                float a = lanes[0]+lanes[1], b = lanes[2]+lanes[3];
                int last = base + interval() + 22;  // First final-batch lane ADD
                int sibling = last + 18 + (1 - (t & 1));
                events[sibling].add = events[sibling+4].add = true;
                events[sibling].sum = bits(a);
                events[sibling+4].sum = bits(b);
                auto &e = events[last+32+(t & 1)];
                e.add = e.rank = true;
                e.key = group*16 + t;
                e.row = r;
                e.sum = bits(a + b);
                e.ordered = (a + b == 0.f) ? 0x80000000u :
                            (e.sum >> 31) ? ~e.sum : (e.sum ^ 0x80000000u);
            }
        }
        return events;
    }
};

struct Bench {
    Vtb_score dut;
    int dots = 0, ranks = 0, groups = 0;
    void tick() {
        dut.clk = 1; dut.eval();
        dut.clk = 0; dut.eval();
    }
    Bench() {
        dut.clk = dut.rst_n = dut.clear_i = dut.start_i = 0;
        dut.q_wr_i = dut.scale_wr_i = dut.weight_wr_i = 0;
        tick();
        dut.rst_n = 1;
    }
    void program(const Group &g) {
        for (int r = 0; r < 2; ++r)
            for (int h = 0; h < g.heads; ++h) {
                auto &v = g.q[r][h];
                dut.q_addr_i = r*64+h;
                dut.q_wr_i = 1;
                for (int s = 0; s < 4; ++s) {
                    dut.q_slice_i = s;
                    for (int j = 0; j < 4; ++j) dut.q_data_i[j] = v.word(4*s+j);
                    tick();
                }
                dut.q_wr_i = 0;
                dut.scale_wr_i = 1;
                dut.q_data_i[0] = v.scales();
                tick();
                dut.scale_wr_i = 0;
                dut.weight_wr_i = 1;
                dut.q_data_i[0] = bits(v.weight);
                tick();
                dut.weight_wr_i = 0;
            }
    }
    void respond(const Group &g, int line) {
        for (int i = 0; i < 16; ++i) {
            if (line < 0) dut.key_data_i[i] = 0xdeadbeef;
            else if (line == 16) dut.key_data_i[i] = g.k[i].scales();
            else dut.key_data_i[i] = g.k[(line%8)*2+i/8].word((line/8)*8+i%8);
        }
    }
    // Poison the input on every edge without an outstanding line read,
    // including the full arithmetic tail after slot release.
    void run(const Group &g, int fault = -1, int head = 0, int row = 0,
             int key = 0, int abort_edge = -1) {
        dut.group_i = g.group;
        dut.h64_i = g.heads == 64;
        dut.bounds_i = uint64_t(g.bounds[0]) | (uint64_t(g.bounds[1]) << 21);
        auto events = g.oracle();
        int line = -1;
        int reads[4] = {}, meta_reads = 0, key_reads = 0;
        for (int edge = 0; edge < g.length(); ++edge) {
            auto &e = events[edge];
            dut.start_i = edge == 0;
            respond(g,line);
            dut.eval();
            check("fault",edge,dut.fault_o,edge == fault);
            // The high pair of Q banks still owes reads after slot release.
            const bool high_read = edge >= 5 && events[edge-5].read;
            check("Q bank reads",edge,dut.q_rd,(e.read ? 3 : 0) | (high_read ? 12 : 0));
            check("metadata read",edge,dut.meta_rd,e.read);
            for (int s = 0; s < 4; ++s) reads[s] += (dut.q_rd >> s) & 1;
            meta_reads += dut.meta_rd;
            key_reads += dut.key_rd_o;
            if (edge == fault || edge == abort_edge) {
                dut.clear_i = 1;
                dut.eval();
                if (edge == fault) {
                    check("fault before clear",edge,dut.fault_o,1);
                    check("fault head",edge,dut.fault_head_o,head);
                    check("fault row",edge,dut.fault_row_o,row);
                    check("fault owner",edge,dut.fault_id_o,16*g.group + key);
                }
                tick();
                dut.clear_i = 0;
                check("fault clear",edge,dut.fault_o,0);
                check("no stale rank",edge,dut.rank_valid_o,0);
                check("no stale Q reads",edge,dut.q_rd,0);
                check("no stale metadata read",edge,dut.meta_rd,0);
                return;
            }
            check("request",edge,dut.key_rd_o,e.line >= 0);
            line = dut.key_rd_o ? dut.key_line_o : -1;
            check("key line",edge,line,e.line);
            check("issue",edge,dut.issue_o,e.address >= 0);
            check("live",edge,dut.live_o,e.live);
            if (dut.issue_o) check("Q address",edge,dut.addr,e.address);
            check("release",edge,dut.release_o,edge == g.release());
            check("done",edge,dut.done_o,edge == g.length()-1);
            check("partial valid",edge,dut.partial_live,e.partial);
            if (e.partial) {
                check("activity",edge,dut.active,e.active);
                for (int i = 0; i < 8; ++i)
                    check("quarter sum",edge,int16_t(dut.partial[i/2] >> (16*(i%2))),e.sums[i]);
            }
            check("low valid",edge,dut.low_live,e.lo);
            check("high valid",edge,dut.high_live,e.hi);
            if (e.lo) check("low",edge,dut.low_dot,e.low);
            if (e.hi) { check("high",edge,dut.high_dot,e.high); ++dots; }
            check("MUL/FMA valid",edge,dut.mf_live,e.mf);
            check("ADD valid",edge,dut.add_live,e.add);
            if (e.mf) check("MUL/FMA",edge,dut.mf,e.product);
            if (e.add) check("ADD",edge,dut.add,e.sum);
            check("rank valid",edge,dut.rank_valid_o,e.rank);
            if (e.rank) {
                ++ranks;
                check("rank",edge,dut.rank_o,e.ordered);
                check("rank row",edge,dut.rank_row_o,e.row);
                check("rank ID",edge,dut.rank_id_o,e.key);
            }
            tick();
        }
        int wanted = 0;
        for (int bound : g.bounds) {
            int count = std::clamp(bound - 16*g.group, 0, 16);
            wanted += ((count + 1) / 2) * g.heads;
        }
        for (int s = 0; s < 4; ++s) check("Q reads per bank",s,reads[s],wanted);
        check("metadata reads",g.group,meta_reads,wanted);
        check("key line reads",g.group,key_reads,3*std::max(g.pairs(0),g.pairs(1)));
        ++groups;
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc,argv);
    Bench b;
    std::mt19937 rng(64715);
    for (int h : {32,64}) {
        for (int n = 1; n <= 16; ++n) {
            Group g;
            g.heads = h;
            g.group = n == 16 ? 65535 : 2*n;
            g.bounds[0] = g.group*16 + n;
            g.bounds[1] = n == 16 ? 0 : g.group*16 + 16-n;
            g.fill(rng);
            // Keep the extreme scale-254 key finite on every other head.
            if (n == 3) for (auto &row : g.q) for (auto &v : row) v.scale[2] = 64;
            if (n <= 9) witness(n-1,g.q[0][1],g.k[0]);
            if (n == 16) g.q[1][0].weight = INFINITY;
            for (int i = std::max(n,16-n); i < 16; ++i) g.k[i].scale[3] = 255;
            b.program(g);
            b.run(g);
            // Start a following group on the first legal decision edge.
            g.group = 0;
            // Cover every phase count, including row 1 as the only
            // live row. The n=16 group keeps a poisoned second row.
            g.bounds[0] = n == 1 ? 0 : 2*std::min(n, 8);
            g.bounds[1] = n == 1 ? 2 : n == 16 ? 0 : 2*std::max(0, n-8);
            for (auto &v : g.k) v.randomize(rng);
            b.run(g);
            if (n == 15) {
                g.bounds[1] = 16;
                b.run(g);
            }
        }
        std::printf("PASS H%d, all tail lengths and active phase counts\n",h);
    }

    Group fused;
    fused.q[0][0].x[0] = fused.q[0][1].x[1] = 2;
    fused.q[0][0].weight = 1.f + 0x1p-23f;
    fused.q[0][1].weight = -0x1p-100f;
    fused.k[0].x[0] = fused.k[1].x[0] = 3;
    fused.k[1].x[1] = 2;
    const auto events = fused.oracle();
    check("fused 0",0,events[fused.interval()+54].sum,0x3fc00002);
    check("fused 1",1,events[fused.interval()+55].sum,0x3fc00001);
    b.program(fused);
    b.run(fused);

    // Gradual underflow must survive both multiplication and addition.
    Group tiny;
    tiny.q[0][0].x[0] = tiny.q[0][1].x[1] = 2;
    tiny.q[0][0].weight = fp32(1);
    tiny.q[0][1].weight = fp32(2);
    tiny.k[0].x[0] = tiny.k[0].x[1] = 2;
    check("tiny",0,tiny.oracle()[tiny.interval()+54].sum,3);
    b.program(tiny);
    b.run(tiny);

    // A saturated finite dot at the end of row 0 must not displace a
    // nonfinite weight on row 1, even if their check edges coincide.
    Group clash;
    clash.heads = 32;
    clash.q[0][30].x[0] = clash.k[0].x[0] = 2;
    clash.q[0][30].scale[0] = clash.k[0].scale[0] = 254;
    clash.q[1][0].weight = INFINITY;
    b.program(clash);
    b.run(clash,75,0,1);
    clash.q[1][0].weight = 1.f;
    clash.q[1][2].weight = INFINITY;
    b.program(clash);
    // Lane 1 issues key 1 first.
    b.run(clash,77,2,1,1);

    // Both members of a key pair can raise a scale fault.
    Group g;
    g.group = 7;
    g.bounds[0] = g.bounds[1] = 128;
    g.k[0].scale[0] = 255;
    b.program(g);
    b.run(g,3,1);
    g.k[0].scale[0] = 127;
    g.k[1].scale[0] = 255;
    b.program(g);
    b.run(g,4,1,0,1);
    g.k[1].scale[0] = 127;
    g.q[1][1].weight = INFINITY;
    b.program(g);
    b.run(g,g.interval()+3,1,1);
    g.q[1][1].weight = 0;

    // Negative low and high overflow both saturate before ReLU.
    // A later multiplication overflow must survive both K reloads.
    const int next_pair = 2*g.interval()+2;
    g.q[1][62].x[0] = 2;
    g.k[0].x[0] = 10;
    g.q[1][62].scale[0] = g.k[0].scale[0] = 254;
    b.program(g);
    b.run(g);
    g.q[1][62].scale[0] = g.k[0].scale[0] = 127;
    g.q[1][62].x[64] = 2;
    g.k[0].x[64] = 10;
    g.q[1][62].scale[2] = g.k[0].scale[2] = 254;
    b.program(g);
    b.run(g);
    g.q[1][62].x[64] = g.k[0].x[64] = 0;
    g.q[1][62].scale[2] = g.k[0].scale[2] = 127;
    g.q[1][62].weight = 0x1p127f;
    g.k[0].x[0] = 4;
    b.program(g);
    b.run(g,next_pair-1+28,62,1);
    g.q[1][62].weight = 0x1p126f;
    g.q[1][60].weight = 0x1p126f;
    g.q[1][60].x[0] = 2;
    b.program(g);
    b.run(g,next_pair+43,63,1);
    g.q[1][60].x[0] = 0;
    g.q[1][56] = g.q[1][62];
    b.program(g);
    b.run(g,next_pair+52,63,1);
    b.run(fused,-1,0,0,0,2);
    b.program(fused);
    b.run(fused,-1,0,0,0,53);
    b.run(fused,-1,0,0,0,fused.length()-2);
    b.run(fused);
    b.dut.final();
    std::printf("PASS %d complete groups, %d low/high checks, %d score/rank checks, "
                "paired reads, fused ordering, eight live faults and reset/restart\n",b.groups,b.dots,b.ranks);
}

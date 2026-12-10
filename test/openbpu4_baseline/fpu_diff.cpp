// Compare the SIMT adapter with the RISC-V specialization of Berkeley SoftFloat.
// Random and directed warps share the same issue, mask and flag checks.
#include "Vopenbpu4_simt_fpu.h"
#include "verilated.h"
#include <algorithm>
#include <array>
#include <iterator>
#include <vector>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <random>
extern "C" {
#include "softfloat.h"
}

using U = uint64_t;
using Dut = Vopenbpu4_simt_fpu;
constexpr U box = 0xffffffff00000000ULL;
constexpr U sx(U x) {
    return (x & 0x80000000) ? box | x : uint32_t(x);
}
struct Lane {
    U a, b, c;
};
using Warp = std::array<Lane, 8>;
struct Response {
    U data[8];
    unsigned flags;
};
enum Kind { ADD, SUB, MUL, MADD, MSUB, NMSUB, NMADD, DIV, SQRT, F2I, I2F, F2F, LE, LT, EQ, MIN, MAX };
struct Op {
    const char *name;
    Kind kind;
    unsigned fn, rs2, f3 = 0;
};
const Op ops[] = {{"FADD", ADD, 0, 2},        {"FSUB", SUB, 1, 2},        {"FMUL", MUL, 2, 2},
                  {"FMADD", MADD, 0x43, 2},   {"FMSUB", MSUB, 0x47, 2},   {"FNMSUB", NMSUB, 0x4b, 2},
                  {"FNMADD", NMADD, 0x4f, 2}, {"FDIV", DIV, 3, 2},        {"FSQRT", SQRT, 11, 0},
                  {"FCVT.W.fp", F2I, 24, 0},  {"FCVT.WU.fp", F2I, 24, 1}, {"FCVT.L.fp", F2I, 24, 2},
                  {"FCVT.LU.fp", F2I, 24, 3}, {"FCVT.fp.W", I2F, 26, 0},  {"FCVT.fp.WU", I2F, 26, 1},
                  {"FCVT.fp.L", I2F, 26, 2},  {"FCVT.fp.LU", I2F, 26, 3}, {"FCVT.fp.other", F2F, 8, 0},
                  {"FLE", LE, 20, 2, 0},      {"FLT", LT, 20, 2, 1},      {"FEQ", EQ, 20, 2, 2},
                  {"FMIN", MIN, 5, 2, 0},     {"FMAX", MAX, 5, 2, 1}};

struct Format {
    const unsigned m, bias;
    const U sign, inf, quiet, one, minnorm, mask;
    explicit Format(bool d)
        : m(d ? 52 : 23), bias(d ? 1023 : 127), sign(U(1) << (d ? 63 : 31)), inf(sign - (U(1) << m)),
          quiet(U(1) << (m - 1)), one(U(bias) << m), minnorm(U(1) << m), mask(sign | (sign - 1)) {}
    U pow2(int e) const { return U(int(bias) + e) << m; }
    U pack(U x) const { return x | ~mask; }
    U unbox(U x) const { return (x & ~mask) == ~mask ? x & mask : inf | quiet; }
    bool nan(U x) const { return (x & ~sign) > inf; }
    U canonical(U x) const { return pack(nan(x) ? inf | quiet : x); }
};

U reference(Op op, bool d, unsigned rm, Lane in) {
    softfloat_roundingMode = rm;
    softfloat_exceptionFlags = 0;
    Format f(d), src(op.kind == F2F ? !d : d);
    U a = src.unbox(in.a), b = f.unbox(in.b), c = f.unbox(in.c);
    if (op.kind == NMSUB || op.kind == NMADD)
        a ^= f.sign;
    if (op.kind == MSUB || op.kind == NMADD)
        c ^= f.sign;
    float32_t as{uint32_t(a)}, bs{uint32_t(b)}, cs{uint32_t(c)};
    float64_t ad{a}, bd{b}, cd{c};
    switch (op.kind) {
    case ADD: return f.canonical(d ? f64_add(ad, bd).v : f32_add(as, bs).v);
    case SUB: return f.canonical(d ? f64_sub(ad, bd).v : f32_sub(as, bs).v);
    case MUL: return f.canonical(d ? f64_mul(ad, bd).v : f32_mul(as, bs).v);
    case MADD:
    case MSUB:
    case NMSUB:
    case NMADD: return f.canonical(d ? f64_mulAdd(ad, bd, cd).v : f32_mulAdd(as, bs, cs).v);
    case DIV: return f.canonical(d ? f64_div(ad, bd).v : f32_div(as, bs).v);
    case SQRT: return f.canonical(d ? f64_sqrt(ad).v : f32_sqrt(as).v);
    case F2F: return f.canonical(d ? f32_to_f64(as).v : f64_to_f32(ad).v);
    case F2I:
        switch (op.rs2) {
        case 0: return sx(d ? f64_to_i32(ad, rm, true) : f32_to_i32(as, rm, true));
        case 1: return sx(d ? f64_to_ui32(ad, rm, true) : f32_to_ui32(as, rm, true));
        case 2: return d ? f64_to_i64(ad, rm, true) : f32_to_i64(as, rm, true);
        default: return d ? f64_to_ui64(ad, rm, true) : f32_to_ui64(as, rm, true);
        }
    case I2F:
        switch (op.rs2) {
        case 0: return f.pack(d ? i32_to_f64(int32_t(in.a)).v : i32_to_f32(int32_t(in.a)).v);
        case 1: return f.pack(d ? ui32_to_f64(uint32_t(in.a)).v : ui32_to_f32(uint32_t(in.a)).v);
        case 2: return f.pack(d ? i64_to_f64(int64_t(in.a)).v : i64_to_f32(int64_t(in.a)).v);
        default: return f.pack(d ? ui64_to_f64(in.a).v : ui64_to_f32(in.a).v);
        }
    case LE: return d ? f64_le(ad, bd) : f32_le(as, bs);
    case LT: return d ? f64_lt(ad, bd) : f32_lt(as, bs);
    case EQ: return d ? f64_eq(ad, bd) : f32_eq(as, bs);
    case MIN:
    case MAX:
        if (f.nan(a) || f.nan(b)) {
            if ((f.nan(a) && !(a & f.quiet)) || (f.nan(b) && !(b & f.quiet)))
                softfloat_exceptionFlags = softfloat_flag_invalid;
            return f.canonical(f.nan(a) ? b : a);
        }
        if (((a | b) & ~f.sign) == 0)
            return f.pack(op.kind == MIN ? a | b : a & b);
        return f.pack(((d ? f64_lt(ad, bd) : f32_lt(as, bs)) == (op.kind == MIN)) ? a : b);
    }
    std::abort();
}

void tick(Dut &t) {
    t.clk = 1;
    t.eval();
    t.clk = 0;
    t.eval();
}
Response issue(Dut &t, uint32_t insn, unsigned rm, unsigned mask, const Warp &w) {
    auto fail = [&](const char *s) {
        std::fprintf(stderr, "Protocol failure: %s insn=%08x mask=%02x frm=%u\n", s, insn, mask, rm);
        std::exit(2);
    };
    t.instr_i = insn;
    t.frm_i = rm;
    t.mask_i = mask;
    t.start_i = 1;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 2; ++j) {
            t.a_i[2 * i + j] = uint32_t(w[i].a >> (32 * j));
            t.b_i[2 * i + j] = uint32_t(w[i].b >> (32 * j));
            t.c_i[2 * i + j] = uint32_t(w[i].c >> (32 * j));
        }
    }
    t.eval();
    if (!t.legal_o || t.busy_o || t.done_o)
        fail("rejected issue");
    tick(t);
    t.start_i = 0;
    t.instr_i = 0;
    t.frm_i = 0;
    t.mask_i = 0;
    t.eval();
    for (int n = 0; !t.done_o; ++n) {
        if (!t.busy_o || n >= 1024)
            fail("lost response or timeout");
        tick(t);
    }
    Response r{};
    r.flags = t.flags_o;
    for (int i = 0; i < 8; ++i)
        r.data[i] = U(t.result_o[2 * i]) | (U(t.result_o[2 * i + 1]) << 32);
    t.accept_i = 1;
    tick(t);
    t.accept_i = 0;
    t.eval();
    if (t.busy_o || t.done_o)
        fail("response did not retire");
    return r;
}

std::mt19937_64 rng(0x5eedf00d);
Lane vector_for(Op op, bool d, unsigned n) {
    Format f(op.kind == F2F ? !d : d);
    U z = 0, s = f.sign, x = f.one, y = f.pow2(1), h = f.pow2(-1), i = f.inf, q = i | f.quiet | 13,
      sn = i | 7, m = f.minnorm;
    const Lane directed[] = {{z, s, z},
                             {s, z, s},
                             {s, s, z},
                             {z, z, s},
                             {x, s, x},
                             {s, x, s},
                             {s, s, s},
                             {x, x, x | s},
                             {i, z, q},
                             {z, i, x},
                             {i, x, i | s},
                             {i | s, x, i},
                             {q, i, i | s},
                             {sn, q, s},
                             {q | s, sn | s, x},
                             {x, q, sn},
                             {m, h, m},
                             {m, x - 1, s | m},
                             {m - 1, x + 1, s | m},
                             {1, h, 1},
                             {s | 1, h, s},
                             {m + 1, m - 1, 1},
                             {s | m, m, s},
                             {i - 1, i - 1, i - 1},
                             {i - 1, y, s | (i - 1)},
                             {i - 1, x, 1},
                             {s | (i - 1), s | (i - 1), x},
                             {x + 1, x - 2, s | x},
                             {x - 1, x + 1, s | x},
                             {x, s | x, x},
                             {x, x, x},
                             {x, s | x, s | x},
                             {h, x, x},
                             {h | s, x, x},
                             {x | f.quiet, x, x},
                             {x | f.quiet | s, x, x},
                             {h - 1, x, x},
                             {s | (h + 1), x, x},
                             {x, f.pow2(-int(f.m) - 1), x},
                             {x | s, f.pow2(-int(f.m) - 1), s | x},
                             {i, i, x},
                             {s | i, i, s | x},
                             {q, q | s, sn},
                             {x, sn, x},
                             {q, x, x},
                             {x, q, x},
                             {sn, x, x},
                             {x, x, sn}};
    if (op.kind == I2F) {
        const U ints[] = {0,
                          1,
                          ~U(0),
                          0x80000000,
                          0x7fffffff,
                          0xffffffff,
                          0x100000000,
                          0x8000000000000000ULL,
                          0x7fffffffffffffffULL,
                          0x8000000000000001ULL,
                          0x1000001,
                          0x1000003,
                          0x20000000000001ULL,
                          0x20000000000003ULL,
                          0xffffffff00000001ULL,
                          0xdeadbeef80000000ULL};
        return {n < 16 ? ints[n] : rng(), 0, 0};
    }
    Lane v{};
    if (n < 48)
        v = directed[n];
    else if (n < 72) {
        const int boundary[] = {31, 32, 63, 64};
        U p = f.pow2(boundary[(n - 48) / 6]) + (n % 3) - 1;
        v = {p | ((n / 3) % 2 ? s : 0), x, p | s};
    } else if (op.kind == F2F && !d && n < 96) {
        const int boundary[] = {-150, -149, -127, -126, 127, 128, -24, 0};
        v.a = f.pow2(boundary[(n - 72) / 3]) + (n % 3) - 1;
    } else if (op.kind >= MADD && op.kind <= NMADD && n < 80) {
        // The shifted product exceeds an integral number of subnormal ULPs
        // by just one discarded bit. Check both sides of cancellation.
        U units = d ? 0x1aaaaaaaaaaabULL : 0xb7172;
        U sub[] = {1, units - 1, units, units + 1};
        v = {d ? 0x0010000000000003ULL : 0x0080004f,
             d ? 0x3fbaaaaaaaaaaaabULL : 0x3db716af,
             sub[n % 4] | (n >= 76 ? s : 0)};
    } else if (n < 112 && n >= 96) {
        // Some of these results round to the minimum normal but remain tiny
        // at full precision. Others lose only a sticky bit to the aligner.
        const Lane limits[] = {
            {m, s | 1, m},     {m, x - 1, 0},          {m, x - 1, 1},         {m, 1, m | s},
            {m + 1, x - 1, 0}, {2 * m - 1, y, 0},      {m, x + 1, 0},         {s | m, x - 1, 0},
            {x, x + 1, s | x}, {x + 1, x - 1, s | x},  {x + 1, x - 2, s | x}, {i - 1, x + 1, 0},
            {f.pow2(2), 0, 0}, {x + 9 * m / 16, 0, 0}, {y + m / 8, 0, 0},     {s | f.pow2(64), x, 0}};
        v = limits[n - 96];
        if (op.kind == F2F && !d) {
            const U edge[] = {0x380fffffdfffffffULL, 0x380fffffe0000000ULL, 0x380fffffe0000001ULL,
                              0x380fffffefffffffULL, 0x380ffffff0000000ULL, 0x380ffffff0000001ULL,
                              0x47efffffefffffffULL, 0x47effffff0000000ULL};
            v.a = edge[n % 8] | (n >= 104 ? s : 0);
        }
    } else {
        auto sample = [&]() -> U {
            U r = rng() & f.mask;
            switch (rng() % 5) {
            case 0: return (r & (s | (m - 1))) | f.pow2(int(rng() % 141) - 70);
            case 1: return (r & (s | (m - 1))) | ((rng() % 3) * m);
            case 2: return (r & (s | (m - 1))) | (i - (1 + rng() % 3) * m);
            default: return r;
            }
        };
        v = {sample(), sample(), sample()};
        if (n % 8 == 0)
            v.b = v.a ^ s;
        if (n % 8 == 1) {
            v.b = x;
            v.c = v.a ^ s;
        }
        if (n % 8 == 2)
            v.b = (v.a & ~(m - 1)) | (v.b & (m - 1));
    }
    v = {f.pack(v.a), f.pack(v.b), f.pack(v.c)};
    if (f.m == 23 && n >= 112) {
        if (n % 101 == 0)
            v.a ^= U(1) << 32;
        if (n % 103 == 0)
            v.b ^= U(1) << 45;
        if (n % 107 == 0)
            v.c ^= U(1) << 63;
    }
    return v;
}

// Drive the adapter faster than the two-cycle SIMT scheduler. Associate each
// response by architectural identity, independently of the DUT's tag allocator.
void concurrent(Dut &t) {
    struct Pending {
        unsigned wid, rd, mask, serial;
        bool fp;
        Response want;
    };
    std::vector<Pending> pending;
    unsigned issued = 0, retired = 0, canceled = 0, overtakes = 0, simultaneous = 0;
    bool full = false, blocked = false, blocked_reset = false;
    constexpr unsigned count = 16000;
    for (unsigned cycle = 0; cycle < 500000; ++cycle) {
        auto check = [&](bool ok, const char *why) {
            if (ok) return;
            std::fprintf(stderr, "Concurrent FP failure at cycle %u, issued=%u retired=%u: %s\n",
                         cycle, issued, retired, why);
            std::exit(2);
        };
        // Fill the pool, stall the shared return for longer than a divider,
        // then reset a full machine. Repeat shorter holds during random traffic.
        const bool reset = cycle == 52 || cycle == 1021 || cycle == 8191;
        t.rst_n = !reset;
        t.accept_i = !reset && cycle > 52 && cycle % 97 >= 14 && rng() % 4 != 0;
        t.start_i = 0;
        t.wid_i = rng() % 8;
        t.eval();
        uint32_t x = 0, f = 0;
        bool warp = false;
        for (const auto &p : pending) {
            if (p.wid != t.wid_i) continue;
            warp = true;
            if (p.fp || p.rd) (p.fp ? f : x) |= 1u << p.rd;
        }
        check(t.x_busy_o == x && t.f_busy_o == f && t.warp_busy_o == warp, "scoreboard");
        check(t.busy_o == !pending.empty() && pending.size() <= 8, "occupancy");
        if (pending.size() == 8) {
            check(!t.ready_o, "same-edge reuse of a full pool");
            full = true;
        }
        if (reset) {
            blocked_reset |= t.done_o && pending.size() == 8;
            canceled += pending.size();
            pending.clear();
            tick(t);
            continue;
        }
        Pending next{};
        if (issued < count && t.ready_o && (issued < 8 || rng() % 5)) {
            // Eight independent FADDs fill both lane configurations before
            // the reset, with a blocked response at the head of the queue.
            Op op = issued < 8 ? ops[0] : ops[rng() % std::size(ops)];
            unsigned d = rng() & 1, rm = rng() % 5;
            unsigned rs2 = op.kind == F2F ? 1 - d : op.rs2;
            unsigned f3 = op.kind <= F2F ? (rng() & 1 ? rm : 7) : op.f3;
            next.wid = t.wid_i;
            next.fp = !(op.kind == F2I || op.kind == LE || op.kind == LT || op.kind == EQ);
            next.rd = rng() % 32;
            // Do not make two outstanding responses indistinguishable, even for x0.
            for (unsigned probe = 0; probe < 8; ++probe) {
                bool clash = false;
                for (const auto &p : pending)
                    clash |= p.wid == next.wid && p.fp == next.fp && p.rd == next.rd;
                if (!clash) break;
                next.rd = (next.rd + 1) % 32;
            }
            next.mask = 1 + rng() % 255;
            next.serial = issued++;
            t.start_i = 1;
            t.instr_i = (op.fn >= 0x40 ? (3u << 27) | op.fn : (op.fn << 27) | 0x53u) |
                        (d << 25) | (rs2 << 20) | (1u << 15) | (f3 << 12) | (next.rd << 7);
            t.frm_i = rm;
            t.mask_i = next.mask;
            for (int i = 0; i < 8; ++i) {
                Lane v = vector_for(op, d, rng() % 1024);
                for (int j = 0; j < 2; ++j) {
                    t.a_i[2*i+j] = uint32_t(v.a >> (32*j));
                    t.b_i[2*i+j] = uint32_t(v.b >> (32*j));
                    t.c_i[2*i+j] = uint32_t(v.c >> (32*j));
                }
                if (next.mask & (1u << i)) {
                    next.want.data[i] = reference(op, d, rm, v);
                    next.want.flags |= softfloat_exceptionFlags;
                }
            }
            t.eval();
            check(t.legal_o && t.ready_o && t.dst_int_o == !next.fp, "issue contract");
        }
        if (t.done_o) {
            auto it = std::find_if(pending.begin(), pending.end(), [&](const Pending &p) {
                return p.wid == t.wb_wid_o && p.rd == t.wb_rd_o && p.fp == t.wb_fp_o;
            });
            check(it != pending.end(), "orphan or duplicate result");
            check(t.wb_mask_o == it->mask && t.flags_o == it->want.flags, "mask or flags");
            for (int i = 0; i < 8; ++i) {
                U got = U(t.result_o[2*i]) | (U(t.result_o[2*i+1]) << 32);
                if (it->mask & (1u << i)) check(got == it->want.data[i], "lane result");
            }
            if (t.accept_i) {
                overtakes += it->serial != pending.front().serial;
                simultaneous += t.start_i;
                pending.erase(it);
                ++retired;
            } else {
                blocked = true;
            }
        }
        if (t.start_i) pending.push_back(next);
        tick(t);
        if (issued == count && pending.empty()) {
            check(!t.busy_o && !t.done_o && retired + canceled == count, "drain");
            check(full && blocked, "full pool and stalled writeback");
            check(blocked_reset, "reset with a blocked response and eight live tags");
            check(overtakes && simultaneous, "overtake and simultaneous issue/writeback");
            std::printf("PASS concurrent FP issued=%u retired=%u canceled=%u out_of_order=%u "
                        "simultaneous_issue_write=%u\n", issued, retired, canceled, overtakes, simultaneous);
            return;
        }
    }
    std::fprintf(stderr, "Concurrent FP timeout\n");
    std::exit(2);
}

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    softfloat_detectTininess = softfloat_tininess_afterRounding;
    float32_t nan32{0xffc12345};
    if (f32_add(nan32, nan32).v != 0x7fc00000 || f32_to_i32(nan32, 0, true) != INT32_MAX ||
        uint32_t(f32_to_ui32(nan32, 0, true)) != UINT32_MAX) {
        std::fprintf(stderr, "Expected a SoftFloat library built with SPECIALIZE_TYPE=RISCV\n");
        return 2;
    }
    Dut t;
    t.clk = 0;
    t.wid_i = 0;
    t.rst_n = 0;
    t.start_i = 0;
    t.accept_i = 0;
    t.instr_i = 0;
    t.frm_i = 0;
    t.mask_i = 0;
    t.eval();
    for (int i = 0; i < 4; ++i)
        tick(t);
    t.rst_n = 1;
    t.eval();
    unsigned total = 0, failures = 0, active = 0, bad_lanes = 0, bad_flags = 0, replays = 0;
    for (Op op : ops)
        for (unsigned d = 0; d < 2; ++d) {
            unsigned warps = 0, lanes = 0, errors = 0, data_errors = 0, flag_errors = 0, examples = 0;
            bool round = op.kind <= F2F;
            unsigned rs2 = op.kind == F2F ? 1 - d : op.rs2;
            for (unsigned rm = 0; rm < (round ? 5u : 1u); ++rm)
                for (unsigned k = 0; k < 208; ++k) {
                    unsigned f3 = round ? (k % 2 ? 7 : rm) : op.f3;
                    uint32_t insn = (op.fn >= 0x40 ? (3u << 27) | op.fn : (op.fn << 27) | 0x53u) |
                                    (d << 25) | (rs2 << 20) | (1u << 15) | (f3 << 12) | (4u << 7);
                    unsigned mask = (k < 12 || k % 3 == 0) ? 255
                                    : k % 3 == 1           ? 1u << ((k / 3) % 8)
                                                           : 1 + rng() % 255;
                    // Repeat every directed input in a one-lane warp. Accrued flags
                    // from unrelated lanes could otherwise hide an incorrect flag.
                    if (k >= 96)
                        mask = 1u << (k % 8);
                    Warp w{};
                    unsigned flags = 0, lane_flags[8] = {};
                    U want[8] = {};
                    for (unsigned j = 0; j < 8; ++j) {
                        w[j] = vector_for(op, d, k >= 96 ? k - 96 : k * 8 + j);
                        if (mask & (1u << j)) {
                            ++lanes;
                            want[j] = reference(op, d, rm, w[j]);
                            lane_flags[j] = softfloat_exceptionFlags;
                            flags |= lane_flags[j];
                        }
                    }
                    Response r = issue(t, insn, rm, mask, w);
                    ++warps;
                    unsigned bad = 0;
                    for (unsigned j = 0; j < 8; ++j)
                        if ((mask & (1u << j)) && want[j] != r.data[j]) {
                            bad |= 1u << j;
                            ++data_errors;
                        }
                    flag_errors += flags != r.flags;
                    if (!bad && flags == r.flags)
                        continue;
                    ++errors;
                    if (examples >= 3)
                        continue;
                    ++examples;
                    std::printf("FAIL %s fmt=%c rs2=%u rm=%u f3=%u insn=%08x batch=%u mask=%02x bad=%02x "
                                "warp_flags=%02x/%02x (got/want)\n",
                                op.name, d ? 'D' : 'S', rs2, rm, f3, insn, k, mask, bad, r.flags, flags);
                    bool found = false;
                    for (unsigned j = 0; j < 8; ++j)
                        if ((bad ? bad : mask) & (1u << j)) {
                            Response one = issue(t, insn, rm, 1u << j, w);
                            ++replays;
                            if (!bad && one.flags == lane_flags[j])
                                continue;
                            std::printf("  lane=%u a=%016" PRIx64 " b=%016" PRIx64 " c=%016" PRIx64
                                        " got=%016" PRIx64 " want=%016" PRIx64 " replay=%016" PRIx64
                                        " lane_flags=%02x/%02x\n",
                                        j, w[j].a, w[j].b, w[j].c, r.data[j], want[j], one.data[j],
                                        one.flags, lane_flags[j]);
                            found = true;
                            break;
                        }
                    if (!found)
                        std::puts("  Isolated lane flags matched. Check mask reduction or cross-lane "
                                  "behavior.");
                }
            std::printf(
                "%-15s fmt=%c warps=%u failed=%u active_lanes=%u wrong_data=%u wrong_warp_flags=%u\n",
                op.name, d ? 'D' : 'S', warps, errors, lanes, data_errors, flag_errors);
            std::fflush(stdout);
            total += warps;
            failures += errors;
            active += lanes;
            bad_lanes += data_errors;
            bad_flags += flag_errors;
        }
    concurrent(t);
    t.final();
    std::printf("%s seed=5eedf00d warps=%u failed=%u active_lanes=%u wrong_data=%u wrong_warp_flags=%u "
                "extra_replays=%u\n",
                failures ? "FAIL" : "PASS", total, failures, active, bad_lanes, bad_flags, replays);
    return failures != 0;
}

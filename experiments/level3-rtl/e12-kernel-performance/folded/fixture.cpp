// Host-only generator and oracle. Neither ranks nor results enter the input arena.
#include "layout.h"
#ifndef SINK_ONLY
#define SINK_ONLY 0
#endif
#ifndef TIES
#define TIES 0
#endif
#include "../csa/attention_ref.h"
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {
using namespace csa_attn::detail;
using Bytes = std::vector<uint8_t>;
using Vector = std::array<int8_t, 128>;
using Scores = std::vector<float>;
using Ids = std::vector<unsigned>;
constexpr size_t size = 2 * REQUEST_BYTES;
constexpr unsigned heads = INDEX_HEADS, k = INDEX_TOPK, rows = SUFFIX_ROWS;
constexpr unsigned requests = REQUEST_COUNT, batches = HEAD_BATCHES;
constexpr unsigned max_keys = INDEX_KEYS(rows == 4 ? 49152u : 32768u);
constexpr unsigned score_stride = 1u << SCORE_LOG2;
static_assert(max_keys >= k && (batches == 1 || batches == 8));
static_assert(requests == 1 || requests == 2);
static_assert(rows/2*128 <= INDEX_Q && INDEX_Q + rows*heads*72 <= INDEX_K);
static_assert(INDEX_K + (max_keys/16) * 1088 <= SCORES && 4*max_keys <= score_stride);
static_assert(SCORES + rows*score_stride <= INDEX_IDS);
static_assert(INDEX_IDS + 4*rows*k <= LOCAL_MAP);
static_assert(LOCAL_MAP + 4*768 <= GLOBAL_MAP && GLOBAL_MAP + 4*GLOBAL_PAGES <= SINK);
static_assert(SINK + 32*batches <= LOCAL_KV);
static_assert(LOCAL_KV + LOCAL_BYTES <= GLOBAL_KV);
static_assert(GLOBAL_KV + GLOBAL_BYTES <= QUERY);
static_assert(QUERY + rows * ROW_STRIDE <= OUTPUT);
static_assert(OUTPUT + rows * ROW_STRIDE <= LSE);
static_assert(LSE + rows * 256 <= REQUEST_BYTES);

void check(bool condition, const std::string& why) {
    if (!condition) throw std::runtime_error(why);
}

void match(unsigned got, unsigned want, unsigned r, unsigned i, const std::string& what) {
    if (got != want)
        throw std::runtime_error(what + " mismatch row " + std::to_string(r)
            + " index " + std::to_string(i) + " got " + std::to_string(got)
            + " expected " + std::to_string(want));
}

struct Trace {
    std::ifstream data;
    std::string path;
    void open(const std::string& dir, const std::string& name, unsigned c) {
        path = dir + "/" + name + std::to_string(c) + ".bin";
        data.open(path, std::ios::binary);
        check(data.good(), "missing " + path);
    }
    uint32_t word() {
        uint32_t x;
        check(bool(data.read(reinterpret_cast<char*>(&x), sizeof x)), "short trace " + path);
        return x;
    }
    void finish() {
        check(data.peek() == EOF, "extra events in " + path);
    }
};

struct Rng {
    uint32_t state;
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
};

// Integer magnitudes in 0..3 and independent 1x or 2x block scales make
// every K64 intermediate exactly representable. Use signed nonintegral
// binary32 weights to exercise rounding and the fused even-head operation.
std::vector<Vector> plane(uint8_t* mem, unsigned count, Rng& rng, float* weights = nullptr) {
    static constexpr unsigned code[] = {0, 2, 4, 5};
    std::vector<Vector> values(count);
    for (unsigned i = 0; i < count; ++i) {
        auto* b = mem + (weights ? 1152 : 1088) * (i / 16);
        for (unsigned s = 0; s < 4; ++s) {
            const unsigned shift = rng.next() & 1;
            b[1024 + 4*(i%16) + s] = 127 + shift;
            for (unsigned d = 32*s; d < 32*s+32; ++d) {
                const unsigned x = rng.next() & 7;
                const int m = int(x & 3) << shift;
                values[i][d] = x & 4 ? -m : m;
                const auto raw = code[x & 3] | ((x & 4) << 1);
                auto& dst = b[512*(d/64) + 32*(i%16) + (d%64)/2];
                dst = d%2 ? dst | (raw << 4) : raw;
            }
        }
        if (weights) {
            weights[i] = (int(rng.next() % 20001) - 10000) / 2347.f;
            if (TIES) weights[i] = 0.f;
            store<float>(b + 1088 + 4*(i%16), weights[i]);
        }
    }
    return values;
}

unsigned live_count(unsigned length, unsigned row) {
    return INDEX_KEYS(length - rows + row + 1);
}

void descriptors(uint8_t* mem, unsigned length, uint64_t base) {
    for (unsigned t = 0; t < rows/2; ++t) {
        auto* d = mem + 128*t;
        std::memset(d, 0, 128);
        store<uint64_t>(d, base + INDEX_Q + 144*heads*t);
        store<uint64_t>(d + 8, base + INDEX_K);
        store<uint64_t>(d + 16, base + INDEX_IDS + 8*k*t);
        store<uint32_t>(d + 24, INDEX_KEYS(length)/16);
        store<uint32_t>(d + 28, 8 + 2*(heads == 64) + (k == 2048));
        store<uint32_t>(d + 32, live_count(length, 2*t));
        store<uint32_t>(d + 36, live_count(length, 2*t+1));
    }
}

// Reject raw operands outside this bounded comparison before either binary
// runs. |E2M1| <= 6, scale <= 2, |dot| <= 128*12*12 and |weight| <= 5
// bound every intermediate by 6 million even for the unused last slot.
void preflight_index(const uint8_t* mem, unsigned length) {
    for (unsigned i = 0; i < INDEX_KEYS(length)/16; ++i)
        for (unsigned j = 0; j < 64; ++j) {
            const auto scale = mem[INDEX_K + i*1088 + 1024 + j];
            check(scale == 127 || scale == 128, "unsupported key scale");
        }
    for (unsigned i = 0; i < rows*heads/16; ++i) {
        const auto* b = mem + INDEX_Q + i*1152;
        for (unsigned j = 0; j < 64; ++j)
            check(b[1024+j] == 127 || b[1024+j] == 128, "unsupported query scale");
        for (unsigned j = 0; j < 16; ++j)
            check(std::abs(load<float>(b+1088+4*j)) <= 5.f, "unsupported weight");
    }
}

unsigned query_offset(unsigned row, unsigned h, unsigned d) {
    return QUERY + ROW_STRIDE*row + 8192*(h/8) + 256*(d/16) + 32*(h%8) + 2*(d%16);
}

unsigned kv_offset(const uint8_t* mem, bool local, unsigned id) {
    const auto map = local ? LOCAL_MAP : GLOBAL_MAP;
    const auto page = load<uint32_t>(mem + map + 4*(id/64));
    check(page < (local ? 8u : GLOBAL_PAGES), "invalid mapped page");
    return (local ? LOCAL_KV : GLOBAL_KV) + KV_STRIDE*page + 576*(id%64);
}

void attention_inputs(uint8_t* mem, unsigned length, unsigned req) {
    Rng rng{0x82c57b97u ^ (0x31415926u*req)};
    for (bool local : {true, false}) {
        const auto map = local ? LOCAL_MAP : GLOBAL_MAP;
        // The local ring covers all overlapping windows with disjoint pages.
        for (unsigned i = local ? length-rows-127 : 0; i < (local ? length : length/4); ++i) {
            const unsigned p = i/64;
            const unsigned page = local ? (5*p + 3 + req)&7 : (p ^ (p >> 1) ^ (req*(GLOBAL_PAGES/2 + 1)));
            store<uint32_t>(mem + map + 4*p, page);
            auto* x = mem + kv_offset(mem, local, i);
            auto* footer = x - 576*(i%64) + 36864 + 8*(i%64);
            for (unsigned b = 0; b < 7; ++b) {
                footer[b] = 120 + (rng.next() & 1);
                for (unsigned d = 64*b; d < 64*b+64; ++d) {
                    const unsigned bits = rng.next();
                    x[d] = (bits & 128) | (80 + (bits & 31));
                }
            }
            for (unsigned d = 0; d < 64; ++d)
                store<uint16_t>(x + 448 + 2*d, bf16((int(rng.next()&255)-128)/128.f));
            if (SINK_ONLY) store<uint16_t>(x+448, bf16(-0x1p54f));
        }
    }
    for (unsigned h = 0; h < 8*batches; ++h) {
        const float sink = (int(rng.next() & 255) - 96) / 32.f;
        store(mem + SINK + h*4, SINK_ONLY ? -0x1p110f : sink);
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned d = 0; d < 512; ++d)
                store(mem + query_offset(r,h,d), bf16(SINK_ONLY ?
                    (d == 448 ? 0x1p54f : 0.f) : (int(rng.next()&255)-128)/256.f));
    }
}

using Dot = std::array<std::array<uint32_t, 2>, heads>;
void score_row(const std::vector<Vector>& q, const std::vector<Vector>& keys,
               const float* w, std::vector<Dot>& dots, Scores& score) {
    for (unsigned i = 0; i < keys.size(); ++i) {
        float sum[4]{};
        float relu[heads];
        for (unsigned h = 0; h < heads; ++h) {
            const int lo = std::inner_product(q[h].begin(), q[h].begin()+64, keys[i].begin(), 0);
            const int hi = std::inner_product(q[h].begin()+64, q[h].end(), keys[i].begin()+64, lo);
            dots[i][h] = {bits(float(lo)), bits(float(hi))};
            relu[h] = std::max(hi, 0);
        }
        for (unsigned j = 0; j < heads/8; ++j) {
            for (unsigned l = 0; l < 4; ++l) {
                const unsigned h = 8*j + 2*l;
                const float odd = relu[h+1] * w[h+1];
                sum[l] += std::fma(relu[h], w[h], odd);
            }
        }
        score[i] = (sum[0] + sum[1]) + (sum[2] + sum[3]);
    }
}

Ids winners(const Scores& score, unsigned live) {
    Ids ids(live);
    std::iota(ids.begin(), ids.end(), 0u);
    std::sort(ids.begin(), ids.end(), [&](unsigned a, unsigned b) {
        return score[a] == score[b] ? a > b : score[a] > score[b];
    });
    ids.resize(k);
    std::sort(ids.begin(), ids.end());
    return ids;
}

void native_dots(Trace& trace, unsigned r, const std::vector<Dot>& dots) {
    for (unsigned i = 0; i < dots.size(); i += 8)
        for (unsigned b = 0; b < heads; b += 16)
            for (unsigned z = 0; z < 2; ++z)
                for (unsigned u = i; u < i+8; ++u)
                    for (unsigned h = b; h < b+16; ++h)
                        match(trace.word(), dots[u][h][z], r, u*128 + h*2 + z, "native K64");
}

void folded_dots(Trace& trace, Trace& ranks, unsigned t, unsigned length,
                 const std::vector<Dot>* dots, const Scores* scores) {
    for (unsigned i = 0; i < INDEX_KEYS(length); ++i) {
        for (unsigned j = 0; j < heads; j += 8)
            for (unsigned x = 0; x < 16; ++x) {
                const unsigned r = t*2 + (x&1);
                const unsigned h = j + (x&6) + (x < 8);
                if (i < live_count(length, r))
                    for (unsigned z = 0; z < 2; ++z)
                        match(trace.word(), dots[r][i][h][z], r, i*128+h*2+z, "folded K64");
            }
        for (unsigned r = 2*t; r < 2*t+2; ++r)
            if (i < live_count(length, r)) {
                uint32_t raw = bits(scores[r][i]);
                if (scores[r][i] == 0) raw = 0;
                const unsigned rank = (raw >> 31) ? ~raw : raw ^ 0x80000000u;
                match(ranks.word(), rank, r, i, "rank");
            }
    }
}

#include "consumer_ref.h"

void process(const std::string& action, const std::string& dir, unsigned length,
             const std::string& mode) {
    const bool create = action == "prepare";
    const bool self = action == "selftest";
    const bool native = mode == "native" || mode == "single" || mode == "idle";
    const bool index_only = action == "index";
    check(create || self || action == "check" || index_only, "invalid action");
    check(create || self || native || mode == "serial" || mode == "mixed", "invalid mode");
    check(rows == 4 ? length >= 2304 && length <= 49152 && !(length%256)
                    : length == 8192 || length == 16384 || length == 32768, "invalid history");
    check(create || self || index_only || (k == 512 && heads == 64 && requests == 2),
          "unqualified attention shape");
    Bytes mem(size, 0xa5), out;
    Trace dots[2], ids[2], ranks[2], copies[2], loads[2];
    if (!create && !self) {
        out.resize(size);
        std::ifstream file(dir + "/output.bin", std::ios::binary);
        check(file.read(reinterpret_cast<char*>(out.data()), size) && file.peek() == EOF,
              "missing or incomplete output image");
        for (unsigned c = 0; c < 2; ++c) {
            dots[c].open(dir, "dots", c);
            if (native) ids[c].open(dir, "ids", c);
            else ranks[c].open(dir, "ranks", c);
            if (!index_only) {
                copies[c].open(dir, "copies", c);
                loads[c].open(dir, "loads", c);
            }
        }
    }
    for (unsigned req = 0; req < requests; ++req) {
        auto* m = mem.data() + REQUEST_BYTES*req;
        Rng rng{0x56b362edu ^ (0x97531cafu * req)};
#ifdef PROFILE_MISTRAL
        // The two H32/token profiles use different prepared histories.
        rng.state ^= 0x120d993bu;
#endif
        descriptors(m, length, DDR_BASE + req*REQUEST_BYTES);
        const auto keys = plane(m + INDEX_K, INDEX_KEYS(length), rng);
        std::vector<Dot> expect[rows];
        Scores scores[rows];
        if (k == 512 && heads == 64) attention_inputs(m, length, req);
        for (unsigned r = 0; r < rows; ++r) {
            float weights[heads];
            const auto q = plane(m + INDEX_Q + 72*heads*r, heads, rng, weights);
            if (create) continue;
            expect[r].resize(INDEX_KEYS(length));
            scores[r].resize(INDEX_KEYS(length));
            score_row(q, keys, weights, expect[r], scores[r]);
            if (native) {
                native_dots(dots[r%2], r, expect[r]);
                for (unsigned i = 0; i < INDEX_KEYS(length); ++i) {
                    const auto offset = SCORES + score_stride*r + 4*i;
                    match(load<uint32_t>(out.data()+req*REQUEST_BYTES+offset),
                          bits(scores[r][i]), r, i, "native score");
                    store(m+offset, scores[r][i]);
                }
            }
            const auto selected = winners(scores[r], live_count(length,r));
            if (!self) for (unsigned i = 0; i < k; ++i) {
                const unsigned pos = INDEX_IDS + 4*k*r + 4*i;
                const unsigned id = native ? ids[r%2].word() :
                    load<unsigned>(out.data() + req*REQUEST_BYTES + pos);
                match(id, selected[i], r, i, "winner");
                if (!native) store(m+pos, id);
            }
            if (!index_only && k == 512 && heads == 64)
                for (unsigned b = 0; b < batches; ++b)
                    check_consumer(m, r, req, length, selected, self ? nullptr : &copies[r%2],
                                   self ? nullptr : &loads[r%2], native, b);
        }
        preflight_index(m,length);
        if (!create && !self && !native)
            for (unsigned t = 0; t < rows/2; ++t) folded_dots(dots[t%2], ranks[t%2], t, length, expect, scores);
    }
    if (self) return;
    if (create) {
        std::ofstream file(dir + "/input.bin", std::ios::binary);
        check(bool(file.write(reinterpret_cast<char*>(mem.data()), size)), "fixture write failed");
        if (rows == 16) {
            std::ofstream shape(dir + "/shape");
            check(bool(shape << rows << ' ' << k << ' ' << requests << '\n'), "shape write failed");
        }
        return;
    }
    for (unsigned c = 0; c < 2; ++c) {
        dots[c].finish();
        if (native) ids[c].finish();
        else ranks[c].finish();
        if (!index_only) {
            copies[c].finish();
            loads[c].finish();
        }
    }
    for (unsigned i = 0; i < size; ++i)
        if (mem[i] != out[i]) match(out[i], mem[i], i/REQUEST_BYTES, i%REQUEST_BYTES, "DDR byte");
    std::cout << "PASS " << mode << ' ' << length << (requests == 1 ? " A" : " A+B")
              << " rows=" << rows*requests << " H=" << heads << " D=128 k=" << k << ' '
              << (index_only ? "index" : std::to_string(8*batches) + " attention heads + LSE") << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 4 || argc == 5, "fixture prepare|index|check|selftest DIR TOKENS [native|serial|mixed]");
        process(argv[1], argv[2], std::stoul(argv[3]), argc == 5 ? argv[4] : "");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

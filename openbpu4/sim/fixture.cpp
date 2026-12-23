// Host-only generator and oracle. Neither ranks nor results enter the input arena.
#include "../kernels/csa/layout.h"
#ifndef SINK_ONLY
#define SINK_ONLY 0
#endif
#ifndef TIES
#define TIES 0
#endif
#include "../test/kernel/reference/attention_ref.h"
#include <cfenv>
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
constexpr size_t size = REQUEST_COUNT * REQUEST_BYTES;
constexpr unsigned heads = INDEX_HEADS, k = INDEX_TOPK, rows = SUFFIX_ROWS;
constexpr unsigned requests = REQUEST_COUNT, batches = HEAD_BATCHES;
constexpr unsigned max_keys = INDEX_KEYS(HISTORY);
constexpr unsigned score_stride = 1u << SCORE_LOG2;
static_assert(max_keys >= k && max_keys % 64 == 0);
static_assert(rows == 4 && requests == 2 && heads == 64 && k == 512);
static_assert(sizeof(unsigned) == 4 && sizeof(float) == 4);
static_assert(rows/2*128 <= INDEX_Q && INDEX_Q + rows*heads*72 <= INDEX_K);
static_assert(INDEX_K + (max_keys/16) * 1088 <= SCORES && 4*max_keys <= score_stride);
static_assert(SCORES + rows*score_stride <= INDEX_IDS);
static_assert(INDEX_IDS + 4*rows*k <= LOCAL_MAP);
static_assert(LOCAL_MAP + 4*(HISTORY/64) <= GLOBAL_MAP && GLOBAL_MAP + 4*GLOBAL_PAGES <= SINK);
static_assert(SINK + 4*64 <= LOCAL_KV);
static_assert(LOCAL_KV + LOCAL_BYTES <= GLOBAL_KV);
static_assert(GLOBAL_KV + GLOBAL_BYTES <= QUERY);
static_assert(QUERY + rows * ROW_STRIDE <= OUTPUT);
static_assert(OUTPUT + rows * ROW_STRIDE <= LSE);
static_assert(LSE + rows * 256 <= REQUEST_BYTES);

void check(bool condition, const std::string& why) {
    if (!condition) throw std::runtime_error(why);
}

void match(unsigned got, unsigned want, unsigned r, unsigned i, const char* what) {
    if (got != want)
        throw std::runtime_error(std::string(what) + " mismatch row " + std::to_string(r)
            + " index " + std::to_string(i) + " got " + std::to_string(got)
            + " expected " + std::to_string(want));
}

void save(const std::string& path, const void* data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char*>(data), bytes);
    out.close();
    check(out.good(), "write failed " + path);
}

// During preparation, write the expected tensor and mass streams. A replay
// compares observed words against a fresh reconstruction of the same inputs.
struct Trace {
    std::ifstream data;
    std::ofstream expected;
    std::string path;
    void open(const std::string& dir, const std::string& name, unsigned c,
              bool writing = false) {
        path = dir + "/" + name + std::to_string(c) + ".bin";
        if (writing) {
            expected.open(path, std::ios::binary);
            check(expected.good(), "cannot create " + path);
        } else {
            data.open(path, std::ios::binary);
            check(data.good(), "missing " + path);
        }
    }
    uint32_t word() {
        uint32_t x;
        if (!data.read(reinterpret_cast<char*>(&x), sizeof x))
            throw std::runtime_error("short trace " + path);
        return x;
    }
    template<class T> void compare(const T& block, unsigned row, unsigned tile, const char* label) {
        if (expected.is_open()) {
            expected.write(reinterpret_cast<const char*>(&block), sizeof block);
        } else if (data.is_open()) {
            T observed;
            if (!data.read(reinterpret_cast<char*>(&observed), sizeof block))
                throw std::runtime_error("short " + path + " at " + label);
            if (std::memcmp(&block, &observed, sizeof block) != 0) {
                const auto* a = reinterpret_cast<const uint8_t*>(&observed);
                const auto* b = reinterpret_cast<const uint8_t*>(&block);
                for (unsigned i = 0; i < sizeof block; i += 4)
                    match(load<uint32_t>(a+i), load<uint32_t>(b+i), row,
                          tile*(sizeof block/4)+i/4, label);
            }
        }
    }
    void finish() {
        if (data.is_open()) check(data.peek() == EOF, "extra events in " + path);
        if (expected.is_open()) {
            expected.close();
            check(expected.good(), "write failed " + path);
        }
    }
};
struct Core {
    Trace dots, ids, ranks, copies, loads, maploads, main, masses, captured;
    void finish() {
        for (Trace* t : {&dots, &ids, &ranks, &copies, &loads, &maploads, &main, &masses, &captured})
            t->finish();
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
    // Preserve the entire fixture when reducing active Main heads.
    for (unsigned h = 0; h < 64; ++h) {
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
        check(std::isfinite(score[i]), "nonfinite score");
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
    for (unsigned pair = 0; pair < INDEX_KEYS(length); pair += 2) {
        for (unsigned r = 2*t; r < 2*t+2; ++r) {
            for (unsigned j = 0; j < heads; j += 8)
                for (unsigned x = 0; x < 16; ++x) {
                    const unsigned i = pair + ((x ^ (x >> 1)) & 1);
                    const unsigned h = j + (x&6) + (x < 8);
                    if (i < live_count(length, r))
                        for (unsigned z = 0; z < 2; ++z)
                            match(trace.word(), dots[r][i][h][z], r, i*128+h*2+z, "folded K64");
                }
            for (unsigned i = pair; i < pair+2 && i < live_count(length, r); ++i) {
                uint32_t raw = bits(scores[r][i]);
                if (scores[r][i] == 0) raw = 0;
                const unsigned rank = (raw >> 31) ? ~raw : raw ^ 0x80000000u;
                match(ranks.word(), rank, r, i, "rank");
            }
        }
    }
}

#include "../test/kernel/reference/k32_ref.h"
#include "../test/kernel/reference/consumer_ref.h"

void process(const std::string& action, const std::string& dir, unsigned length,
             const std::string& mode) {
    const bool create = action == "prepare", self = action == "selftest";
    const bool local = mode == "resident" || mode == "resident_idle";
    check(!local || (length == 24576 && HEAD_BATCHES != 8 && action == "check"),
          "invalid resident profile");
    const bool native = mode == "native" || mode == "idle" || local;
    const bool index_only = action == "index", replay = !create && !self;
    check(create || self || action == "check" || index_only, "invalid action");
    check(!replay || native || mode == "serial" || mode == "mixed", "invalid mode");
    check(length == HISTORY, "history disagrees with the compiled memory layout");
    check(std::fegetround() == FE_TONEAREST, "oracle needs RNE");
    check_k32();

    Bytes mem(size, 0xa5), out;
    Core cores[2];
    if (replay) {
        out.resize(size);
        std::ifstream file(dir + "/output.bin", std::ios::binary);
        check(file.read(reinterpret_cast<char*>(out.data()), size) && file.peek() == EOF,
              "missing or incomplete output image");
    }
    for (unsigned c = 0; c < 2; ++c) {
        auto& core = cores[c];
        if (create) {
            core.main.open(dir, "main_expected", c, true);
            core.masses.open(dir, "masses_expected", c, true);
        } else if (replay) {
            core.dots.open(dir, "dots", c);
            if (local) core.captured.open(dir, "scores", c);
            if (native) core.ids.open(dir, "ids", c);
            else core.ranks.open(dir, "ranks", c);
            if (!index_only) {
                core.copies.open(dir, "copies", c);
                core.loads.open(dir, "loads", c);
                core.main.open(dir, "main", c);
                core.masses.open(dir, "masses", c);
                core.maploads.open(dir, "maploads", c);
            }
        }
    }
    for (unsigned req = 0; req < requests; ++req) {
        auto* m = mem.data() + REQUEST_BYTES*req;
        const auto suffix = std::to_string(req) + ".bin";
        Rng rng{0x56b362edu ^ (0x97531cafu * req)};
        descriptors(m, length, DDR_BASE + req*REQUEST_BYTES);
        const auto keys = plane(m + INDEX_K, max_keys, rng);
        attention_inputs(m, length, req);
        std::vector<Dot> expect[rows];
        Scores scores[rows];
        Ids selected[rows];
        for (unsigned r = 0; r < rows; ++r) {
            float weights[heads];
            const auto q = plane(m + INDEX_Q + 72*heads*r, heads, rng, weights);
            expect[r].resize(max_keys);
            scores[r].resize(max_keys);
            score_row(q, keys, weights, expect[r], scores[r]);
            selected[r] = winners(scores[r], live_count(length,r));
        }
        preflight_index(m,length);
        if (create) {
            // Freeze the unmodified arena before writing any reference
            // results into the separate host workspace.
            save(dir+"/input"+suffix, m, REQUEST_BYTES);
            save(dir+"/maps"+suffix, m+LOCAL_MAP, SINK-LOCAL_MAP);
            Scores all_scores;
            Ids all_ids;
            for (unsigned r = 0; r < rows; ++r) {
                all_scores.insert(all_scores.end(), scores[r].begin(), scores[r].end());
                all_ids.insert(all_ids.end(), selected[r].begin(), selected[r].end());
            }
            save(dir+"/scores"+suffix, all_scores.data(), 4*all_scores.size());
            save(dir+"/expected_ids"+suffix, all_ids.data(), 4*all_ids.size());
        }
        if (replay && !native)
            for (unsigned t = 0; t < rows/2; ++t)
                folded_dots(cores[t].dots, cores[t].ranks, t, length, expect, scores);

        for (unsigned r = 0; r < rows; ++r) {
            auto& core = cores[r%2];
            if (replay && native) {
                native_dots(core.dots, r, expect[r]);
                for (unsigned i = 0; i < max_keys; ++i) {
                    if (local) {
                        match(core.captured.word(), bits(scores[r][i]), r, i, "SMEM score");
                        continue;  // DDR scratch must still contain its original poison.
                    }
                    const unsigned offset = SCORES + score_stride*r + 4*i;
                    match(load<uint32_t>(out.data()+req*REQUEST_BYTES+offset),
                          bits(scores[r][i]), r, i, "native score");
                    store(m+offset, scores[r][i]);
                }
            }
            if (replay) for (unsigned i = 0; i < k; ++i) {
                const unsigned pos = INDEX_IDS + 4*k*r + 4*i;
                const unsigned id = native ? core.ids.word() :
                    load<unsigned>(out.data() + req*REQUEST_BYTES + pos);
                match(id, selected[r][i], r, i, "winner");
                if (!native) store(m+pos, id);
            }
            if (index_only) continue;
            const auto kv = read_kv(m, r, selected[r]);
            const auto passes = score_passes(scores[r], selected[r], live_count(length,r));
            for (unsigned cohort = 0; cohort < batches/2; ++cohort) {
                check_addresses(core, kv, native, r, req, cohort, local ? 0 : passes);
                std::vector<Tile> tiles(10);
                for (unsigned b = 0; b < 2; ++b)
                    check_batch(m, r, req, 2*cohort+b, kv, tiles);
                for (unsigned t = 0; t < 10; ++t)
                    tiles[t].verify(core, r, 10*cohort+t);
            }
        }
        if (create) {
            // Expected images use the original row strides, with 0xa5 in
            // inactive heads. Restore poison before emitting input.bin.
            save(dir+"/expected_output"+suffix, m+OUTPUT, rows*ROW_STRIDE);
            save(dir+"/expected_lse"+suffix, m+LSE, rows*256);
            std::memset(m+OUTPUT, 0xa5, rows*ROW_STRIDE);
            std::memset(m+LSE, 0xa5, rows*256);
        }
    }
    for (auto& core : cores) core.finish();
    if (create) save(dir+"/input.bin", mem.data(), size);
    if (replay) {
        // Catch writes to any immutable data, gap, unselected output head,
        // non-owner request, or byte outside the defined scratch regions.
        for (unsigned i = 0; i < size; ++i)
            if (mem[i] != out[i]) match(out[i], mem[i], i/REQUEST_BYTES, i%REQUEST_BYTES, "DDR byte");
    }
    std::cout << "PASS " << (replay ? mode : action) << ' ' << length
              << " A+B rows=" << rows*requests << " H=" << heads << " D=128 k=" << k;
    if (!index_only) {
        std::cout << " Main=" << 8*batches << " gathers=" << 10*(batches/2)*requests*rows
                  << " BF16=" << 512*8*batches*requests*rows << " LSE=" << 8*batches*requests*rows;
        if (replay) std::cout << " checked_masses=" << cores[0].masses.data.is_open()
                              << " checked_maploads=" << cores[0].maploads.data.is_open();
    }
    std::cout << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 4 || argc == 5, "fixture prepare|index|check|selftest DIR TOKENS [native|idle|serial|mixed|resident|resident_idle]");
        process(argv[1], argv[2], std::stoul(argv[3]), argc == 5 ? argv[4] : "");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

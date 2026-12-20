// The host freezes payloads and ordered streams before either RTL launch.
// The simulator receives input.bin only. IDs, scores and outputs are poisoned.
#include "../../kernels/dots3/layout.h"
#include "../../test/kernel/reference/attention_ref.h"
#include "../../test/folded/score/arithmetic.h"
#include <cfenv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include "prepare.h"

namespace {
namespace fs = std::filesystem;
using csa_attn::detail::load;
using csa_attn::detail::store;
using csa_attn::detail::dot16;
using csa_attn::detail::bf16;
using csa_attn::detail::expand;
using Bytes = std::vector<uint8_t>;
using Stream = std::vector<uint32_t>;
constexpr unsigned stride = 1u << SCORE_LOG2;
constexpr unsigned lanes = 8, k = INDEX_TOPK, n = HISTORY, rows = SUFFIX_ROWS;
constexpr unsigned heads = INDEX_HEADS, requests = REQUEST_COUNT;
constexpr unsigned mem_bytes = requests * REQUEST_BYTES;
static_assert(rows == 4 && lanes == 8 && heads == 64 && k == 2048 && requests == 2);
static_assert(n == 14*1024 && n%64 == 0 && HEAD_BATCHES == 1);
static_assert(rows/2*128 <= INDEX_Q && INDEX_Q + rows*heads*72 <= INDEX_K);
static_assert(INDEX_K + n*68 <= SCORES && 4*n <= stride);
static_assert(SCORES + rows*stride <= INDEX_IDS);
static_assert(INDEX_IDS + 4*k*rows <= GLOBAL_MAP && GLOBAL_MAP + 4*n <= GLOBAL_KV);
static_assert(GLOBAL_KV + GLOBAL_BYTES <= QUERY && QUERY + QUERY_STRIDE*rows <= OUTPUT);
static_assert(OUTPUT + ROW_STRIDE*rows <= REQUEST_BYTES);
static_assert(0x4800 + 32*KV_STRIDE == LIVE_LIST - 0x08000000);
static_assert(LIVE_LIST + 4*k == 0x0800f800);

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
void save(const fs::path& path, const void* data, size_t bytes) {
    std::ofstream file(path, std::ios::binary);
    if (bytes) file.write(static_cast<const char*>(data), bytes);
    file.close();
    require(file.good(), "write failed " + path.string());
}
Bytes read(const fs::path& path) {
    Bytes data(fs::file_size(path));
    std::ifstream file(path, std::ios::binary);
    if (!data.empty()) file.read(reinterpret_cast<char*>(data.data()), data.size());
    require(file.good(), "read failed " + path.string());
    return data;
}

struct Core {
    Stream main, masses, native_dots, folded_dots, ranks, ids, maploads;
    Stream native_copies, folded_copies;
    void save_all(const fs::path& path, unsigned c) const {
        auto put = [&](const std::string& name, const Stream& trace) {
            save(path / (name + std::to_string(c) + ".bin"), trace.data(), trace.size()*4);
        };
        put("main", main);
        put("masses", masses);
        put("native-dots", native_dots);
        put("folded-dots", folded_dots);
        put("ranks", ranks);
        put("ids", ids);
        put("maploads", maploads);
        put("native-copies", native_copies);
        put("folded-copies", folded_copies);
        put("loads", {});
    }
};

Vector unpack(const uint8_t* plane, unsigned row, bool query) {
    const auto* b = plane + (query ? 1152 : 1088)*(row/16);
    Vector v;
    for (unsigned i = 0; i < 128; ++i)
        v.x[i] = (b[512*(i/64) + 32*(row%16) + i%64/2] >> (4*(i%2))) & 15;
    std::copy_n(b + 1024 + 4*(row%16), 4, v.scale);
    if (query) v.weight = load<float>(b + 1088 + 4*(row%16));
    return v;
}

uint32_t rank_code(float value) {
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite MXFP4 score");
    const auto b = bits(value == 0.f ? 0.f : value);
    return b >> 31 ? ~b : b ^ 0x80000000u;
}

unsigned native_passes(const std::vector<float>& score, unsigned live, float threshold) {
    // The Native selector negates negative raw bits modulo 2^32. Folded
    // complements them. Both preserve order but radix prefixes can differ.
    auto key = [](float x) {
        const uint32_t raw = bits(x);
        return raw >> 31 ? 0u - raw : raw ^ 0x80000000u;
    };
    const uint32_t cutoff = key(threshold);
    unsigned passes = 1; // Final emission or compaction pass
    for (unsigned shift : {23, 15, 7, 0}) {
        ++passes;
        unsigned count = 0;
        for (unsigned i = 0; i < live; ++i)
            count += (key(score[i]) >> shift) >= (cutoff >> shift);
        if (count == k || (count <= 3072 && 2*count <= live)) break;
    }
    return passes;
}

using Pair = std::array<uint32_t, 2>;
using Fragments = std::array<Pair, heads>;
struct Row {
    std::vector<Fragments> dots = std::vector<Fragments>(n);
    std::vector<float> score = std::vector<float>(n);
    Stream ids;
    unsigned passes = 0;
};

void produce(const uint8_t* m, const std::vector<Vector>& keys, unsigned r, Row& out) {
    Vector q[heads];
    for (unsigned h = 0; h < heads; ++h) q[h] = unpack(m + INDEX_Q, r*heads+h, true);
    for (unsigned t = 0; t < n; ++t) {
        float relu[heads], sum[4]{};
        for (unsigned h = 0; h < heads; ++h) {
            const Terms terms(q[h], keys[t]);
            const auto lo = terms.half(0, 0);
            const auto hi = terms.half(1, lo);
            out.dots[t][h] = {lo, hi};
            relu[h] = std::max(fp32(hi), 0.f);
        }
        for (unsigned i = 0; i < heads; i += 2)
            sum[(i/2)%4] += std::fma(relu[i], q[i].weight, relu[i+1] * q[i+1].weight);
        out.score[t] = (sum[0] + sum[1]) + (sum[2] + sum[3]);
    }
    const unsigned live = n-rows+r+1;
    out.ids.resize(live);
    std::iota(out.ids.begin(), out.ids.end(), 0u);
    std::partial_sort(out.ids.begin(), out.ids.begin()+k, out.ids.end(),
        [&](unsigned a, unsigned b) {
            return out.score[a] == out.score[b] ? a > b : out.score[a] > out.score[b];
        });
    out.ids.resize(k);
    out.passes = native_passes(out.score, live, out.score[out.ids.back()]);
    std::sort(out.ids.begin(), out.ids.end());
}

void index_traces(Core* cores, const Row* row) {
    for (unsigned r = 0; r < rows; ++r) {
        auto& core = cores[r%2];
        core.ids.insert(core.ids.end(), row[r].ids.begin(), row[r].ids.end());
        for (unsigned i = 0; i < n; i += 8)
            for (unsigned h = 0; h < heads; h += 16)
                for (unsigned z = 0; z < 2; ++z)
                    for (unsigned u = 0; u < 8; ++u)
                        for (unsigned l = 0; l < 16; ++l)
                            core.native_dots.push_back(row[r].dots[i+u][h+l][z]);
    }
    for (unsigned c = 0; c < 2; ++c) {
        auto& core = cores[c];
        for (unsigned base = 0; base < n; base += 2)
            for (unsigned r = 2*c; r < 2*c+2; ++r) {
                const unsigned live = n-rows+r+1;
                for (unsigned h = 0; h < heads; h += 8)
                    for (unsigned x = 0; x < 16; ++x) {
                        const unsigned i = base + ((x ^ (x >> 1)) & 1);
                        if (i >= live) continue;
                        const auto& pair = row[r].dots[i][h+(x&6)+(x<8)];
                        core.folded_dots.insert(core.folded_dots.end(), pair.begin(), pair.end());
                    }
                for (unsigned i = base; i < base+2 && i < live; ++i)
                    core.ranks.push_back(rank_code(row[r].score[i]));
            }
    }
}

void addresses(Core& core, const uint8_t* m, const Row& row, unsigned req, unsigned r) {
    const unsigned base = req * REQUEST_BYTES;
    auto copy = [&](Stream& dst, unsigned src, unsigned dest, unsigned lines) {
        dst.push_back(base + src);
        dst.push_back(((dest/128) << 10) | lines);
    };
    copy(core.native_copies, INDEX_Q + 4608*r, 0, 36);
    for (unsigned i = 0; i < n/16; ++i)
        copy(core.native_copies, INDEX_K + 1088*i, 0x1200 + (i%8)*1024, 8);
    const unsigned live = n-rows+r+1;
    for (unsigned pass = 0; pass < row.passes; ++pass)
        for (unsigned start = 0; start < live; start += 8192)
            copy(core.native_copies, SCORES + stride*r + start*4, 0,
                 (std::min(8192u, live-start)+31)/32);
    copy(core.folded_copies, INDEX_IDS + r*8192, 0xd800, 64);
    for (Stream* stream : {&core.native_copies, &core.folded_copies})
        copy(*stream, QUERY + r*QUERY_STRIDE, 0, 72);
    for (unsigned i = 0; i < k; ++i) {
        const unsigned t = row.ids[i];
        require(t < live, "noncausal selection");
        core.maploads.push_back(base + GLOBAL_MAP + 4*t);
        const unsigned pos = load<unsigned>(m + GLOBAL_MAP + 4*t);
        require(t == pos, "invalid identity map");
        for (Stream* stream : {&core.native_copies, &core.folded_copies})
            copy(*stream, GLOBAL_KV + pos*KV_STRIDE, 0x4800 + (i%32)*KV_STRIDE, 9);
    }
}

float exponential(float x) {
    const float a = std::max(-150.f, x * 1.4426950408889634f);
    const int e = int(std::nearbyint(a));
    const float z = (a - e) * 0.6931471805599453f;
    float p = 1.f/5040;
    for (float c : {1.f/720, 1.f/120, 1.f/24, 1.f/6, .5f, 1.f, 1.f})
        p = std::fma(p,z,c);
    return std::ldexp(p,e);
}

float tree32(const float* values) {
    float x[32];
    std::copy_n(values, 32, x);
    for (unsigned step = 1; step < 32; step *= 2)
        for (unsigned i = 0; i < 32; i += 2*step) x[i] += x[i+step];
    return x[0];
}

struct Tile {
    uint32_t qk[2][36][16][8], pv[2][512][8], masses[2][8][16];
};

struct Reference {
    float worst = 0.f;
    unsigned misses = 0;
    unsigned elements = 0;

    void attention(Core& core, uint8_t* m, const Row& row, unsigned r) {
        constexpr float scale = 0.07216878364870322f;
        std::vector<std::array<uint16_t,576>> kv(k);
        for (unsigned i = 0; i < k; ++i)
            std::memcpy(kv[i].data(), m + GLOBAL_KV + KV_STRIDE*row.ids[i], KV_STRIDE);
        float peak[lanes], denom[lanes]{}, num[lanes][512]{};
        std::fill_n(peak, lanes, -INFINITY);
        uint16_t q[lanes][576];
        for (unsigned h = 0; h < lanes; ++h)
            for (unsigned d = 0; d < 576; ++d)
                q[h][d] = load<uint16_t>(m + prep::q_offset(r,h,d));
        for (unsigned offset = 0; offset < k; offset += 32) {
            Tile trace;
            for (unsigned h = 0; h < lanes; ++h) {
                float logits[32], mass[32];
                uint16_t packed[32];
                const float old = peak[h];
                for (unsigned i = 0; i < 32; ++i) {
                    float c = 0.f;
                    for (unsigned d = 0; d < 576; d += 16) {
                        c = dot16(q[h]+d, kv[offset+i].data()+d, c);
                        trace.qk[i/16][d/16][i%16][h] = bits(c);
                    }
                    logits[i] = c * scale;
                    peak[h] = std::max(peak[h], logits[i]);
                }
                const float alpha = exponential(old - peak[h]);
                for (unsigned i = 0; i < 32; ++i) {
                    mass[i] = exponential(logits[i] - peak[h]);
                    trace.masses[i/16][h][i%16] = bits(mass[i]);
                    packed[i] = bf16(mass[i]);
                }
                denom[h] = denom[h]*alpha + tree32(mass);
                for (unsigned d = 0; d < 512; ++d) {
                    float pv = 0.f;
                    for (unsigned j = 0; j < 32; j += 16) {
                        uint16_t v[16];
                        for (unsigned i = 0; i < 16; ++i) v[i] = kv[offset+j+i][d];
                        pv = dot16(packed+j, v, pv);
                        trace.pv[j/16][d][h] = bits(pv);
                    }
                    num[h][d] = num[h][d]*alpha + pv;
                }
            }
            for (const auto& panel : trace.qk)
                for (const auto& step : panel)
                    for (const auto& col : step) core.main.insert(core.main.end(), col, col+lanes);
            for (const auto& step : trace.pv)
                for (const auto& col : step) core.main.insert(core.main.end(), col, col+lanes);
            for (const auto& block : trace.masses)
                for (const auto& lane : block) core.masses.insert(core.masses.end(), lane, lane+16);
        }

        // Independent full-support FP32 softmax and V product. This path
        // has no K16 boundaries, tile quantization or polynomial exponent.
        for (unsigned h = 0; h < lanes; ++h) {
            float logits[k], top = -INFINITY, total = 0.f;
            for (unsigned i = 0; i < k; ++i) {
                float dot = 0.f;
                for (unsigned d = 0; d < 576; ++d)
                    dot = std::fma(expand(q[h][d]), expand(kv[i][d]), dot);
                logits[i] = dot * scale;
                top = std::max(top, logits[i]);
            }
            for (auto& x : logits) total += (x = std::exp(x-top));
            float ref[512]{};
            for (unsigned i = 0; i < k; ++i) {
                const float p = logits[i] / total;
                for (unsigned d = 0; d < 512; ++d) ref[d] = std::fma(p, expand(kv[i][d]), ref[d]);
            }
            const float inv = 1.f / std::max(denom[h], 1.f);
            for (unsigned d = 0; d < 512; ++d) {
                const auto value = bf16(num[h][d] * inv);
                store(m + OUTPUT + ROW_STRIDE*r + 32*(d/2) + 4*h + 2*(d%2), value);
                const auto diff = std::abs(expand(value) - ref[d]);
                require(std::isfinite(diff), "nonfinite attention output");
                misses += diff > .0015f + .015f * std::abs(ref[d]);
                worst = std::max(worst, diff);
                ++elements;
            }
        }
    }
};

void selftest() {
    std::vector<float> scores(n, -4.f);
    std::fill_n(scores.begin(), k-1, 1.f);
    scores[k-1] = -1.f;
    std::fill_n(scores.begin()+k, 1025, -1.1f);
    require(native_passes(scores, n, -1.f) == 2 && rank_code(-1.f) == 0x407fffffu,
            "negative cutoff on a radix boundary");
    require(bits(exponential(-INFINITY)) == 0 && exponential(0.f) == 1.f, "exponential endpoints");
    for (int j = 0; j < 6400; ++j) {
        const float x = -float(j) / 128.f;
        require(std::abs(exponential(x)/std::exp(x) - 1.f) < 4.e-6f, "exponential range");
    }
    float v[32] = {1.f, 0x1p-24f, 0x1p-24f, 0x1p-24f};
    require(bits(tree32(v)) == 0x3f800001u, "pairwise mass reduction");
    const float a = 1.f + 0x1p-23f, b = 1.f - 0x1p-23f;
    require(a*b - 1.f == 0.f && std::fma(a,b,-1.f) == -0x1p-46f, "UPDATE rounding boundary");
    float sample[128]{};
    uint8_t packed[1088]{};
    sample[0] = 6.f;
    sample[1] = -2.5f;
    sample[2] = .75f;
    prep::pack(packed, 0, sample);
    require(packed[0] == 0xc7 && packed[1] == 2 && packed[1024] == 127, "E2M1 RNE");
    uint16_t x[16]{};
    x[0] = bf16(1.f);
    require(dot16(x,x,dot16(x,x,0.f)) == 2.f, "K16 prior C");
}

void prepare(const fs::path& path) {
    require(fs::create_directory(path/"expected"), "expected directory must be new");
    Bytes mem(mem_bytes, 0xa5);
    prep::generate(mem);
    save(path/"input.bin", mem.data(), mem.size());
    Core core[2];
    Reference ref;
    Stream selected, scores;
    for (unsigned req = 0; req < requests; ++req) {
        auto* m = mem.data() + req*REQUEST_BYTES;
        std::vector<Vector> keys(n);
        for (unsigned i = 0; i < n; ++i) keys[i] = unpack(m + INDEX_K, i, false);
        Row row[rows];
        for (unsigned r = 0; r < rows; ++r) {
            produce(m, keys, r, row[r]);
            selected.insert(selected.end(), row[r].ids.begin(), row[r].ids.end());
            for (float score : row[r].score) scores.push_back(bits(score));
            addresses(core[r%2], m, row[r], req, r);
            ref.attention(core[r%2], m, row[r], r);
        }
        index_traces(core, row);
    }
    std::cout << "Dense FP32 comparison across " << ref.elements << " active outputs, max error "
              << ref.worst << ", tolerance misses " << ref.misses << '\n';
    require(ref.elements == 32768 && selected.size() == 16384, "incomplete dots3 coverage");
    require(!ref.misses, "BF16 result exceeds FP32 fixture tolerance");
    const auto expected = path / "expected";
    save(expected/"attention.bin", mem.data(), mem.size());
    save(expected/"ids.bin", selected.data(), selected.size()*4);
    save(expected/"scores.bin", scores.data(), scores.size()*4);
    for (unsigned c = 0; c < 2; ++c) core[c].save_all(expected, c);
}

void compare(const Bytes& a, const Bytes& b, const std::string& label) {
    require(a.size() == b.size(), label + " length mismatch");
    auto mismatch = std::mismatch(a.begin(), a.end(), b.begin());
    if (mismatch.first != a.end())
        throw std::runtime_error(label + " mismatch at byte " + std::to_string(mismatch.first-a.begin()));
}
void verify(const fs::path& path, const fs::path& out, const std::string& mode) {
    require(mode == "native" || mode == "mixed" || mode == "serial", "invalid replay");
    const bool native = mode == "native";
    const auto dir = path / "expected";
    const auto index = read(dir / (native ? "scores.bin" : "ids.bin"));
    Bytes mem = read(dir/"attention.bin");
    const size_t count = native ? n : k;
    require(index.size() == rows*requests*count*4 && mem.size() == mem_bytes, "oracle extent");
    for (unsigned j = 0; j < requests; ++j)
        for (unsigned r = 0; r < rows; ++r)
            std::memcpy(mem.data() + j*REQUEST_BYTES + (native ? SCORES+r*stride : INDEX_IDS+r*4*k),
                        index.data() + (j*rows+r)*4*count, 4*count);
    for (unsigned c = 0; c < 2; ++c) {
        auto trace = [&](std::string file, bool per_arm) {
            file += std::to_string(c) + ".bin";
            const auto prefix = per_arm ? (native ? "native-" : "folded-") : "";
            compare(read(dir/(prefix+file)), read(out/file), file);
        };
        trace("dots", true);
        trace(native ? "ids" : "ranks", false);
        trace("copies", true);
        trace("maploads", false);
        trace("loads", false);
        trace("main", false);
        trace("masses", false);
    }
    compare(mem, read(out/"output.bin"), "DDR, inactive heads and guards");
    std::cout << "PASS paired dots3 BF16 " << mode << " scores, IDs, mappings, all K16 boundaries, masses and output\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(std::fegetround() == FE_TONEAREST, "binary32 RNE required");
        selftest();
        if (argc == 2 && std::string(argv[1]) == "selftest") {
            std::cout << "PASS dots3 arithmetic witnesses\n";
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "prepare") prepare(argv[2]);
        else if (argc == 5 && std::string(argv[1]) == "check") verify(argv[2], argv[3], argv[4]);
        else throw std::invalid_argument("fixture selftest | prepare INPUT | check INPUT OUTPUT {native|mixed|serial}");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

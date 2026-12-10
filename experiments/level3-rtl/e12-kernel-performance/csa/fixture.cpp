// Independent logical FP4 inputs, exact fused score order and a paged BF16 oracle.
#include "attention_ref.h"
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;
using Vector = std::array<int8_t, 128>;
using csa_attn::detail::load;
using csa_attn::detail::store;
constexpr size_t Size = 0x4200000;
constexpr uint64_t Base = 0x100000000ULL;
constexpr unsigned K = 0x200000, Ks = 0x400000, Scores = 0x500000, Ids = 0x600000;

void check(bool condition, const std::string& problem) {
    if (!condition) throw std::runtime_error(problem);
}

template<class T>
void equal(T got, T expected, unsigned r, unsigned i, const std::string& name) {
    if (got != expected)
        throw std::runtime_error(name + " mismatch row " + std::to_string(r) + " index " +
            std::to_string(i) + " got " + std::to_string(got) + " expected " +
            std::to_string(expected));
}

uint32_t state = 0x56b362ed;
uint32_t random_word() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

// Integer E2M1 magnitudes with independent scales keep each K64 sum exact.
// The signed binary32 weights still exercise rounding and fused contraction.
std::vector<Vector> plane(Bytes& m, unsigned base, unsigned scales, unsigned count, unsigned tile) {
    static constexpr unsigned code[] = {0, 2, 4, 5};
    std::vector<Vector> values(count);
    for (unsigned v = 0; v < count; ++v) {
        for (unsigned s = 0; s < 4; ++s) {
            const unsigned shift = random_word() & 1;
            m.at(scales + 4*v + s) = 127 + shift;
            for (unsigned d = 32*s; d < 32*s+32; ++d) {
                const unsigned x = random_word() & 7;
                const int mag = int(x & 3) << shift;
                values[v][d] = x & 4 ? -mag : mag;
                const auto packed = code[x & 3] | ((x & 4) << 1);
                const unsigned off = 64*tile*(v/tile) + 32*tile*(d/64) + 32*(v%tile) + (d%64)/2;
                m.at(base + off) |= packed << (4*(d%2));
            }
        }
    }
    return values;
}

float score(const std::vector<Vector>& query, const Vector& key, const float* weights) {
    float s[4]{};
    for (unsigned g = 0; g < 8; ++g) {
        for (unsigned l = 0; l < 4; ++l) {
            const unsigned h = 8*g + 2*l;
            auto relu = [&](unsigned i) {
                const int sum = std::inner_product(key.begin(), key.end(), query[i].begin(), 0);
                return float(std::max(0, sum));
            };
            const float odd = relu(h+1) * weights[h+1];
            s[l] += std::fma(relu(h), weights[h], odd);
        }
    }
    return (s[0] + s[1]) + (s[2] + s[3]);
}

void process(const std::string& action, const std::string& dir, unsigned context, unsigned rows,
             unsigned cores, bool full, bool ties, unsigned batches = 4) {
    check(cores && cores <= 4 && rows && (rows == 1 || rows % cores == 0) && rows <= 128 &&
          context >= 2047 + rows && context <= 131072 && batches >= 1 && batches <= 4,
          "invalid CSA dimensions");
    const bool create = action == "prepare";
    check(create || action == "native" || action == "idx", "unknown action");
    Bytes m(Size), out;
    std::vector<std::ifstream> ranks(cores), copies(cores);
    auto word = [](std::ifstream& in) {
        uint32_t v;
        if (!in.read(reinterpret_cast<char*>(&v), sizeof(v)))
            throw std::runtime_error("Missing score or panel event");
        return v;
    };
    if (!create) {
        for (unsigned h = 0; h < cores; ++h) {
            const auto suffix = std::to_string(h) + ".bin";
            ranks[h].open(dir + "/scores" + suffix, std::ios::binary);
            copies[h].open(dir + "/copies" + suffix, std::ios::binary);
            check(ranks[h] && copies[h], "Missing monitor output");
        }
        out.resize(Size);
        std::ifstream file(dir + "/output.bin", std::ios::binary);
        check(file.read(reinterpret_cast<char*>(out.data()), Size) && file.peek() == EOF,
              "missing or incomplete RTL output");
    }
    // Native issues a whole final panel. Nonresident entries are zero
    // vectors with unit scale, and only causal ranks participate in selection.
    std::fill(m.begin()+Ks, m.begin()+Ks+4*((context/4+63)/64)*64, 127);
    const auto keys = plane(m, K, Ks, context/4, 32);
    std::fill(m.begin()+Scores, m.begin()+0x640000, 0xa5);
    std::fill(m.begin()+CSA_OUTPUT, m.end(), 0xa5);
    for (unsigned r = 0; r < rows; ++r) {
        const unsigned qpos = context - rows + r, live = (qpos+1)/4;
        const unsigned q = 0x10000 + 8192*r, qs = q + 4096, w = qs + 256;
        const auto query = plane(m, q, qs, 64, 8);
        float weights[64];
        for (unsigned h = 0; h < 64; ++h) {
            weights[h] = ties ? 0.f : (int(random_word()%20001)-10000) / 2347.f;
            store<float>(&m.at(w + 4*h), weights[h]);
        }
        auto* desc = m.data() + 128*r;
        store<uint32_t>(desc, 0x01010001);
        store<uint32_t>(desc+4, qpos);
        store<uint32_t>(desc+8, context/4);
        store<uint32_t>(desc+12, r);
        unsigned pos = 16;
        for (auto offset : {q, qs, w, K, Ks}) {
            store<uint64_t>(desc+pos, Base+offset);
            pos += 8;
        }
        if (full) csa_attn::prepare(m.data(), r, qpos, live);
        if (create) continue;
        std::vector<float> scores(live);
        std::vector<unsigned> ids(live);
        std::iota(ids.begin(), ids.end(), 0);
        for (unsigned i = 0; i < live; ++i) {
            scores[i] = score(query, keys[i], weights);
            const uint32_t bits = csa_attn::detail::bits(scores[i]);
            const uint32_t ordered = scores[i] == 0 ? 0x80000000u :
                                     (bits >> 31) ? ~bits : bits ^ 0x80000000u;
            equal(word(ranks[r%cores]), action == "native" ? bits : ordered, r, i, "score/rank");
            if (action == "native" && r + cores >= rows)
                equal(load<uint32_t>(&out.at(Scores + (r%cores)*0x20000 + 4*i)),
                      bits, r, i, "final workspace");
        }
        std::sort(ids.begin(), ids.end(), [&](unsigned a, unsigned b) {
            return scores[a] == scores[b] ? a > b : scores[a] > scores[b];
        });
        ids.resize(512);
        std::sort(ids.begin(), ids.end());
        for (unsigned i = 0; i < 512; ++i)
            equal(load<uint32_t>(&out.at(Ids + r*2048 + i*4)), ids[i], r, i, "selected ID");
        if (full) {
            // Each batch gathers the stream once for QK and once for PV.
            // Compare the accepted copy, including SMEM row.
            for (unsigned pass = 0; pass < 2 * batches; ++pass) {
                for (unsigned i = 0; i < 640; ++i) {
                    const bool local = i < 128;
                    const unsigned id = local ? qpos - 127 + i : ids[i - 128];
                    const auto map = local ? CSA_LOCAL_MAP : CSA_GLOBAL_MAP;
                    const auto page = load<uint32_t>(&m.at(map + (id/64)*4));
                    const unsigned src = (local ? CSA_LOCAL : CSA_COMPRESSED)
                                       + 1024*(page*64 + id%64);
                    const unsigned dst = 0x5000 + (i%32)*1024;
                    equal(word(copies[r%cores]), src, r, pass*640+i, "gather address");
                    equal(word(copies[r%cores]), ((dst/128)<<10) | 8u, r, pass*640+i, "gather tile");
                }
            }
            auto expected = csa_attn::reference(m.data(), r, ids.data(), batches);
            auto untouched = csa_attn::read(m.data(), r);
            auto got = csa_attn::read(out.data(), r);
            for (unsigned i = 0; i < 8192 * batches; ++i)
                equal(got.output[i], expected.output[i], r, i, "BF16 output");
            // Prepare fills [CSA_OUTPUT, m.end()) with 0xa5; trailing entries must stay untouched.
            for (unsigned i = 8192 * batches; i < 32768; ++i)
                equal(got.output[i], untouched.output[i], r, i, "untouched BF16 output");
            for (unsigned i = 0; i < 16 * batches; ++i)
                equal(csa_attn::detail::bits(got.lse[i]), csa_attn::detail::bits(expected.lse[i]),
                      r, i, "LSE bits");
            for (unsigned i = 16 * batches; i < 64; ++i)
                equal(csa_attn::detail::bits(got.lse[i]), csa_attn::detail::bits(untouched.lse[i]),
                      r, i, "untouched LSE bits");
            std::cout << "MAX_LSE_ERROR " << r << ' ' << expected.max_lse_error << '\n';
        }
    }
    if (create) {
        std::ofstream file(dir + "/input.bin", std::ios::binary);
        check(bool(file.write(reinterpret_cast<char*>(m.data()), Size)), "fixture write failed");
    } else {
        for (unsigned h = 0; h < cores; ++h)
            check(ranks[h].peek() == EOF && copies[h].peek() == EOF, "Unexpected extra probe event");
        std::cout << "PASS " << action << ' ' << context << ' ' << rows << ' ' << cores
                  << ' ' << (full ? "full" : "index") << ' ' << (ties ? "ties" : "dense") << '\n';
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 8 || argc == 9,
              "fixture prepare|native|idx DIR CONTEXT ROWS CORES FULL TIES [ATTN_BATCHES]");
        const unsigned long batches = argc == 9 ? std::stoul(argv[8]) : 4;
        check(batches >= 1 && batches <= 4, "invalid CSA attention batch count");
        process(argv[1], argv[2], std::stoul(argv[3]), std::stoul(argv[4]), std::stoul(argv[5]),
                std::stoi(argv[6]), std::stoi(argv[7]), static_cast<unsigned>(batches));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

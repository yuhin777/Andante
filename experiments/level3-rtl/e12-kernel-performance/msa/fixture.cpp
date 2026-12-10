// Independent logical FP4 inputs, exact MSA mode=0 block-max / tie-break oracle,
// and bit-exact BF16 attention validator.
#include "attention_ref.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;
using Vector = std::array<int8_t, 128>;
using msa_attn::detail::load;
using msa_attn::detail::store;
constexpr size_t Size = MSA_DDR_BYTES;
constexpr uint64_t Base = 0x100000000ULL;

void check(bool condition, const std::string& problem) {
    if (!condition) throw std::runtime_error(problem);
}

template<class T>
void equal(T got, T expected, unsigned r, unsigned i, const std::string& name) {
    if (got != expected) {
        throw std::runtime_error(
            name + " mismatch row " + std::to_string(r) + " index " + std::to_string(i) +
            " got " + std::to_string(got) + " expected " + std::to_string(expected));
    }
}

uint32_t random_word(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

unsigned round_up(unsigned x, unsigned align) {
    return ((x + align - 1u) / align) * align;
}

// Integer E2M1 magnitudes (0, 1, 2, 3) with subgroup scale exponents 127 or 128
// keep every K64 + K64 accumulation exact in FP32.
std::vector<Vector> plane(uint32_t& state, Bytes& m, unsigned base, unsigned scales,
                          unsigned count, unsigned tile) {
    static constexpr unsigned code[] = {0, 2, 4, 5};
    std::vector<Vector> values(count);
    for (unsigned v = 0; v < count; ++v) {
        for (unsigned s = 0; s < 4; ++s) {
            const unsigned shift = random_word(state) & 1u;
            m.at(scales + 4u * v + s) = static_cast<uint8_t>(127u + shift);
            for (unsigned d = 32u * s; d < 32u * s + 32u; ++d) {
                const unsigned x = random_word(state) & 7u;
                const int mag = int(x & 3u) << shift;
                values[v][d] = static_cast<int8_t>(x & 4u ? -mag : mag);
                const unsigned packed = code[x & 3u] | ((x & 4u) << 1);
                const unsigned off = 64u * tile * (v / tile) + 32u * tile * (d / 64u) +
                                     32u * (v % tile) + (d % 64u) / 2u;
                m.at(base + off) |= static_cast<uint8_t>(packed << (4u * (d % 2u)));
            }
        }
    }
    return values;
}

inline uint32_t canonical_fp32(float x) {
    const uint32_t b = msa_attn::detail::bits(x);
    return b == 0x80000000u ? 0u : b;
}

inline uint32_t ordered_rank(uint32_t canon) {
    return (canon >> 31) ? ~canon : (canon ^ 0x80000000u);
}

std::vector<uint32_t> select_msa_row(const std::vector<uint32_t>& ranks, unsigned blocks) {
    std::vector<uint32_t> ids, win_ranks;
    ids.reserve(15);
    win_ranks.reserve(15);
    for (unsigned blk = 0; blk < blocks; ++blk) {
        const uint32_t r = ranks[blk];
        if (ids.size() < 15u) {
            ids.push_back(blk);
            win_ranks.push_back(r);
            continue;
        }
        uint32_t worst_rank = win_ranks[0];
        unsigned worst_idx = 0;
        for (unsigned k = 1; k < 15u; ++k) {
            if (win_ranks[k] <= worst_rank) {
                worst_rank = win_ranks[k];
                worst_idx = k;
            }
        }
        if (r > worst_rank) {
            for (unsigned k = worst_idx; k < 14u; ++k) {
                ids[k] = ids[k + 1u];
                win_ranks[k] = win_ranks[k + 1u];
            }
            ids[14] = blk;
            win_ranks[14] = r;
        }
    }
    std::vector<uint32_t> out(16u, 0xffffffffu);
    const unsigned len = std::min(15u, blocks);
    for (unsigned k = 0; k < len; ++k) out[k] = ids[k];
    out[len] = blocks;
    return out;
}

void process(const std::string& action, const std::string& dir, unsigned blocks, unsigned rows,
             unsigned cores, unsigned jobs, bool full, bool ties, bool distinct_kv,
             unsigned k_sel) {
    check(cores == 1 || cores == 2 || cores == 4, "invalid core count");
    check(rows >= 1 && rows <= 32, "invalid MSA row count");
    check(blocks <= 128, "invalid MSA block count");
    check((jobs == 1 || (jobs >= cores && jobs % cores == 0)) && jobs <= 16, "invalid MSA job count");
    check(k_sel >= 1 && k_sel <= 16, "invalid MSA K_SEL");
    if (full) {
        check(jobs * rows <= 160, "full attention exceeds writable DDR output window");
        check(blocks >= k_sel - 1, "full attention requires blocks >= K_SEL - 1");
    }
    const bool create = action == "prepare";
    const bool selftest = action == "selftest";
    check(create || selftest || action == "native" || action == "idx", "unknown action");

    Bytes m(Size, 0);
    std::fill(m.begin() + MSA_IDS_OUT, m.begin() + MSA_OUT_END, 0xa5);

    const unsigned active_pools = distinct_kv ? std::min(cores, jobs) : 1u;
    std::vector<std::vector<Vector>> pool_keys(active_pools);
    for (unsigned p = 0; p < active_pools; ++p) {
        const unsigned pool_off = MSA_KV_BASE + p * MSA_POOL_STRIDE;
        const unsigned kval_off = pool_off + MSA_POOL_KVAL;
        const unsigned kscale_off = pool_off + MSA_POOL_KSCALE;
        if (blocks > 0) {
            std::fill(m.begin() + kscale_off, m.begin() + kscale_off + 512u * blocks, 127u);
            uint32_t pool_rng = 0x56b362edu + 0x13572468u * p;
            pool_keys[p] = plane(pool_rng, m, kval_off, kscale_off, 128u * blocks, 32u);
            if (ties && blocks > 1u) {
                for (unsigned blk = 1u; blk < blocks; ++blk) {
                    std::copy_n(m.begin() + kval_off, 8192u, m.begin() + kval_off + 8192u * blk);
                    std::copy_n(m.begin() + kscale_off, 512u, m.begin() + kscale_off + 512u * blk);
                    for (unsigned u = 0; u < 128u; ++u)
                        pool_keys[p][128u * blk + u] = pool_keys[p][u];
                }
            }
        }
        if (full) msa_attn::prepare_kv_pool(m.data(), p, blocks);
    }

    const unsigned per_block = 128u / rows;
    const unsigned qscale_pad_bytes = 4u * round_up(rows, 16u);
    uint32_t q_rng = 0x9b4d21f3u;
    std::vector<std::vector<Vector>> job_queries(jobs);
    std::vector<unsigned> job_q0(jobs), job_pool(jobs);

    for (unsigned j = 0; j < jobs; ++j) {
        const unsigned pool = distinct_kv ? (j % cores) : 0u;
        const unsigned q0 = 128u * blocks + (j % per_block) * rows;
        const unsigned qval_off = MSA_QVAL_BASE + j * MSA_QVAL_STRIDE;
        const unsigned qscale_off = MSA_QSCALE_BASE + j * MSA_QSCALE_STRIDE;
        job_q0[j] = q0;
        job_pool[j] = pool;

        std::fill(m.begin() + qscale_off, m.begin() + qscale_off + qscale_pad_bytes, 127u);
        job_queries[j] = plane(q_rng, m, qval_off, qscale_off, rows, 8u);
        if (full) msa_attn::prepare_queries(m.data(), j, rows);

        uint8_t* desc = m.data() + MSA_DESC_BASE + 128u * j;
        store<uint32_t>(desc + 0, 1u | (rows << 24));
        store<uint32_t>(desc + 4, q0);
        store<uint32_t>(desc + 8, 0u);
        store<uint32_t>(desc + 12, j);
        const uint64_t qv = blocks ? (Base + qval_off) : 0ULL;
        const uint64_t qs = blocks ? (Base + qscale_off) : 0ULL;
        const uint64_t kv = blocks ? (Base + MSA_KV_BASE + pool * MSA_POOL_STRIDE + MSA_POOL_KVAL) : 0ULL;
        const uint64_t ks = blocks ? (Base + MSA_KV_BASE + pool * MSA_POOL_STRIDE + MSA_POOL_KSCALE) : 0ULL;
        store<uint64_t>(desc + 16, qv);
        store<uint64_t>(desc + 24, qs);
        store<uint64_t>(desc + 32, 0ULL);
        store<uint64_t>(desc + 40, kv);
        store<uint64_t>(desc + 48, ks);
    }

    if (create) {
        std::ofstream file(dir + "/input.bin", std::ios::binary);
        check(bool(file.write(reinterpret_cast<const char*>(m.data()), Size)), "fixture write failed");
        return;
    }

    if (selftest) {
        for (unsigned j = 0; j < jobs; ++j) {
            const auto& keys = pool_keys[job_pool[j]];
            for (unsigned r = 0; r < rows; ++r) {
                std::vector<uint32_t> blk_ranks(blocks);
                for (unsigned blk = 0; blk < blocks; ++blk) {
                    uint32_t best_rank = 0;
                    for (unsigned u = 0; u < 128u; ++u) {
                        const int dot = std::inner_product(
                            job_queries[j][r].begin(), job_queries[j][r].end(),
                            keys[128u * blk + u].begin(), 0);
                        const uint32_t c = canonical_fp32(float(dot));
                        const uint32_t rk = ordered_rank(c);
                        if (u == 0 || rk > best_rank) best_rank = rk;
                    }
                    blk_ranks[blk] = best_rank;
                }
                const auto exp_ids = select_msa_row(blk_ranks, blocks);
                if (ties && blocks >= 15u) {
                    for (unsigned k = 0; k < 15u; ++k) check(exp_ids[k] == k, "tie break selftest failed");
                }
                check(exp_ids[std::min(15u, blocks)] == blocks, "forced block selftest failed");
                if (full) {
                    const auto res = msa_attn::reference(
                        m.data(), j, rows, job_pool[j], job_q0[j], exp_ids.data(), r, k_sel);
                    check(res.max_abs_error < 0.05, "unexpected attention numerical error in selftest");
                }
            }
        }
        std::cout << "SELFTEST PASS " << blocks << ' ' << rows << ' ' << cores << ' ' << jobs
                  << ' ' << (full ? "full" : "index") << ' ' << (ties ? "ties" : "dense")
                  << ' ' << (distinct_kv ? "distinct" : "shared") << '\n';
        return;
    }

    Bytes out(Size);
    std::ifstream file(dir + "/output.bin", std::ios::binary);
    check(file.read(reinterpret_cast<char*>(out.data()), Size) && file.peek() == EOF,
          "missing or incomplete RTL output");

    std::vector<std::ifstream> ranks(cores), copies(cores);
    for (unsigned h = 0; h < cores; ++h) {
        const std::string suffix = std::to_string(h) + ".bin";
        ranks[h].open(dir + "/scores" + suffix, std::ios::binary);
        copies[h].open(dir + "/copies" + suffix, std::ios::binary);
        check(bool(ranks[h]) && bool(copies[h]), "missing monitor probe output");
    }
    auto word = [](std::ifstream& in) {
        uint32_t v;
        if (!in.read(reinterpret_cast<char*>(&v), sizeof(v)))
            throw std::runtime_error("missing score or gather event");
        return v;
    };

    for (unsigned j = 0; j < jobs; ++j) {
        const unsigned h = j % cores;
        const unsigned pool = job_pool[j];
        const auto& keys = pool_keys[pool];

        std::vector<std::vector<uint32_t>> blk_canon(rows, std::vector<uint32_t>(blocks));
        std::vector<std::vector<uint32_t>> blk_rank(rows, std::vector<uint32_t>(blocks));
        for (unsigned blk = 0; blk < blocks; ++blk) {
            for (unsigned r = 0; r < rows; ++r) {
                uint32_t best_c = 0, best_rk = 0;
                for (unsigned u = 0; u < 128u; ++u) {
                    const int dot = std::inner_product(
                        job_queries[j][r].begin(), job_queries[j][r].end(),
                        keys[128u * blk + u].begin(), 0);
                    const uint32_t c = canonical_fp32(float(dot));
                    const uint32_t rk = ordered_rank(c);
                    if (u == 0 || rk > best_rk) {
                        best_c = c;
                        best_rk = rk;
                    }
                }
                blk_canon[r][blk] = best_c;
                blk_rank[r][blk] = best_rk;
                if (action == "idx")
                    equal(word(ranks[h]), best_c, j * rows + r, blk, "block max canon");
            }
        }

        const unsigned ids_base = MSA_IDS_OUT + j * MSA_IDS_STRIDE;
        std::vector<std::vector<uint32_t>> expected_ids(rows);
        for (unsigned r = 0; r < rows; ++r) {
            expected_ids[r] = select_msa_row(blk_rank[r], blocks);
            for (unsigned w = 0; w < 16u; ++w) {
                equal(load<uint32_t>(&out.at(ids_base + 64u * r + 4u * w)),
                      expected_ids[r][w], j * rows + r, w, "exported ID");
            }
        }
        for (unsigned off = 64u * rows; off < MSA_IDS_STRIDE; ++off)
            equal<unsigned>(out.at(ids_base + off), 0xa5u, j, off, "untouched ID sentinel");

        if (full) {
            const unsigned forced_idx = std::min(15u, blocks);
            for (unsigned r = 0; r < rows; ++r) {
                for (unsigned ks = 0; ks < k_sel; ++ks) {
                    const unsigned blk = expected_ids[r][(ks + 1u == k_sel) ? forced_idx : ks];
                    for (unsigned kv_kind = 0; kv_kind < 2u; ++kv_kind) {
                        const unsigned plane_base = MSA_KV_BASE + pool * MSA_POOL_STRIDE +
                                                    (kv_kind ? MSA_POOL_V_BF16 : MSA_POOL_K_BF16) +
                                                    32768u * blk;
                        for (unsigned a = 0; a < 4u; ++a) {
                            const unsigned src = plane_base + 8192u * a;
                            const unsigned dst_row = (a & 1u) ? (0x4000u / 128u) : (0x2000u / 128u);
                            const unsigned ev_idx = (ks * 2u + kv_kind) * 4u + a;
                            equal(word(copies[h]), src, j * rows + r, ev_idx, "gather address");
                            equal(word(copies[h]), (dst_row << 10) | 64u, j * rows + r, ev_idx, "gather tile");
                        }
                    }
                }
                const auto expected = msa_attn::reference(
                    m.data(), j, rows, pool, job_q0[j], expected_ids[r].data(), r, k_sel);
                const auto got = msa_attn::read_output(out.data(), j * rows + r);
                for (unsigned i = 0; i < 1024u; ++i)
                    equal(got.output[i], expected.output[i], j * rows + r, i, "BF16 output");
                std::cout << "MAX_ATTN_ERROR " << j << ' ' << r << ' ' << expected.max_abs_error << '\n';
            }
        }
    }

    for (unsigned off = MSA_IDS_OUT + jobs * MSA_IDS_STRIDE; off < MSA_OUT_BF16; ++off)
        equal<unsigned>(out.at(off), 0xa5u, jobs, off, "untouched ID tail");
    const unsigned out_used = full ? (MSA_OUT_BF16 + jobs * rows * msa_attn::q_row_bytes) : MSA_OUT_BF16;
    for (unsigned off = out_used; off < MSA_OUT_END; ++off)
        equal<unsigned>(out.at(off), 0xa5u, jobs, off, "untouched output sentinel");

    for (unsigned h = 0; h < cores; ++h)
        check(ranks[h].peek() == EOF && copies[h].peek() == EOF, "unexpected extra probe event");

    std::cout << "PASS " << action << ' ' << blocks << ' ' << rows << ' ' << cores << ' ' << jobs
              << ' ' << (full ? "full" : "index") << ' ' << (ties ? "ties" : "dense")
              << ' ' << (distinct_kv ? "distinct" : "shared") << " ksel=" << k_sel << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 10 || argc == 11,
              "fixture prepare|native|idx|selftest DIR BLOCKS ROWS CORES JOBS FULL TIES DISTINCT_KV [K_SEL]");
        const unsigned k_sel = argc == 11 ? static_cast<unsigned>(std::stoul(argv[10])) : 4u;
        process(argv[1], argv[2],
                static_cast<unsigned>(std::stoul(argv[3])),
                static_cast<unsigned>(std::stoul(argv[4])),
                static_cast<unsigned>(std::stoul(argv[5])),
                static_cast<unsigned>(std::stoul(argv[6])),
                std::stoi(argv[7]) != 0,
                std::stoi(argv[8]) != 0,
                std::stoi(argv[9]) != 0,
                k_sel);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

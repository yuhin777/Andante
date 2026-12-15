#pragma once
// The oracle reads page tables from logical DDR. No SMEM staging layout or
// operand supplied by the replay can change the reference computation.
constexpr float log2e = 1.4426950408889634f;

float exp2_negative(float x) {
    x = std::max(x, -150.f);
    const int n = int(std::nearbyint(x));
    const float y = (x - float(n)) * 0.6931471805599453f;
    float p = 1.f/5040.f;
    for (float c : {1.f/720.f, 1.f/120.f, 1.f/24.f, 1.f/6.f, .5f, 1.f, 1.f})
        p = std::fma(p, y, c);
    return std::ldexp(p, n);
}

float log2_positive(float x) {
    int e;
    const float u = std::frexp(x, &e)*2.f;
    const float y = (u-1.f)/(u+1.f);
    float p = 1.f/15.f;
    for (int i = 13; i > 0; i -= 2) p = std::fma(p, y*y, 1.f/i);
    return std::fma((y+y)*p, log2e, float(e-1));
}

float sum_eight(const float* x) {
    return ((x[0]+x[1]) + (x[2]+x[3])) + ((x[4]+x[5]) + (x[6]+x[7]));
}

struct Token {
    uint16_t key[512];
    uint8_t raw[448];
    float scale[7], dense[512];
    unsigned payload, footer, map;
};

std::vector<Token> read_kv(const uint8_t* m, unsigned row, const Ids& selected) {
    std::vector<Token> kv(640);
    for (unsigned i = 0; i < 640; ++i) {
        const bool local = i < 128;
        const unsigned id = local ? HISTORY-rows-127+row+i : selected.at(i-128);
        check(local || id < live_count(HISTORY,row), "selected a causal padding position");
        auto& t = kv[i];
        t.map = (local ? LOCAL_MAP : GLOBAL_MAP) + 4*(id/64);
        t.payload = kv_offset(m, local, id);
        t.footer = t.payload - 576*(id%64) + 36864 + 8*(id%64);
        for (unsigned g = 0; g < 7; ++g) {
            const unsigned code = m[t.footer+g];
            check(code > 0 && code < 255, "unqualified CSA scale");
            t.scale[g] = std::ldexp(1.f, int(code)-127);
            for (unsigned d = 64*g; d < 64*g+64; ++d) {
                t.raw[d] = m[t.payload+d];
                t.dense[d] = e4m3_value(t.raw[d]) * t.scale[g];
                t.key[d] = bf16(t.dense[d]);
            }
        }
        for (unsigned d = 448; d < 512; ++d) {
            t.key[d] = load<uint16_t>(m + t.payload + 448 + 2*(d-448));
            t.dense[d] = expand(t.key[d]);
        }
    }
    return kv;
}

// Count reads of the original scores independently of the histogram code.
// The resident selector reads once. The tiled selector needs one pass per
// unresolved digit and one final pass for either compaction or publication.
unsigned score_passes(const Scores& score, const Ids& ids, unsigned live) {
    if (live <= 12288) return 1;
    auto key = [](float value) {
        const uint32_t raw = bits(value);
        return raw >> 31 ? 0u-raw : raw ^ 0x80000000u;
    };
    uint32_t cutoff = 0xffffffffu;
    for (unsigned i : ids) cutoff = std::min(cutoff, key(score[i]));
    unsigned passes = 1;
    for (unsigned shift : {23,15,7,0}) {
        ++passes;
        unsigned count = 0;
        for (unsigned i = 0; i < live; ++i)
            count += (key(score[i]) >> shift) >= (cutoff >> shift);
        if (count == k || (count <= 3072 && 2*count <= live)) break;
    }
    return passes;
}

void check_addresses(Core& core, const std::vector<Token>& kv, bool native, unsigned r,
                     unsigned req, unsigned cohort, unsigned passes) {
    if (!core.copies.data.is_open()) return;
    const unsigned base = req*REQUEST_BYTES;
    const auto copy = [&](unsigned src, unsigned dest, unsigned lines, unsigned ordinal) {
        match(core.copies.word(), base+src, r, ordinal, "TMA physical source");
        match(core.copies.word(), ((dest/128)<<10) + lines, r, ordinal, "TMA destination and extent");
    };
    if (cohort == 0) {
        if (native) {
            copy(INDEX_Q + 4608*r, 0, 36, 0);
            for (unsigned g = 0; g < max_keys/16; ++g)
                copy(INDEX_K + 1088*g, 0x1200 + (g%8)*1024, 8, g);
            const unsigned live = live_count(HISTORY,r);
            for (unsigned p = 0; p < passes; ++p)
                for (unsigned start = 0; start < live; start += 8192)
                    copy(SCORES + score_stride*r + 4*start, 0,
                         (std::min(8192u, live-start)+31)/32, start);
        } else {
            copy(INDEX_IDS + r*2048, 0xe000, 16, 0);
        }
    }
    for (unsigned b = 0; b < 2; ++b)
        copy(QUERY + ROW_STRIDE*r + (2*cohort+b)*8192, 8192*b, 64, b);
    for (unsigned tile = 0; tile < 640; tile += 64) {
        for (unsigned j = 0; j < 64; ++j) {
            const auto& t = kv[tile+j];
            if (core.maploads.data.is_open())
                match(core.maploads.word(), base+t.map, r, tile+j, "page-table address");
            copy(t.payload, 0x4000 + 640*j, 3, tile+j);
            copy(t.payload+448, 0x4000 + 640*j + 512, 1, tile+j);
            for (unsigned lane = 0; lane < 8; ++lane)
                match(core.loads.word(), base+t.payload+384+8*lane, r, 8*(tile+j)+lane,
                      "KV residual address");
        }
        for (unsigned j = 0; j < 64; ++j)
            match(core.loads.word(), base+kv[tile+j].footer, r, tile+j, "KV footer address");
    }
}

// Native dot returns traverse logical B columns, then the eight head lanes.
// QK for both batches precedes the ordinary and rotary PV of each batch.
struct Tile {
    uint32_t qk[2][4][32][16][8];
    uint32_t ordinary[2][7][2][64][8];
    uint32_t rotary[2][4][64][8];
    uint32_t masses[2][4][8][16];
    void verify(Core& core, unsigned row, unsigned tile) const {
        core.main.compare(qk, row, tile, "QK K16 feedback");
        for (unsigned b = 0; b < 2; ++b) {
            core.main.compare(ordinary[b], row, tile, "ordinary PV K32 feedback");
            core.main.compare(rotary[b], row, tile, "rotary PV K16 feedback");
        }
        core.masses.compare(masses, row, tile, "FP32 mass");
    }
};

void check_batch(uint8_t* m, unsigned r, unsigned req, unsigned batch,
                 const std::vector<Token>& kv, std::vector<Tile>& tiles) {
    const unsigned b = batch % 2;
    double max_lse_error = 0, sq_error = 0, sq_value = 0, max_diff = 0;
    unsigned tolerance_misses = 0;
    for (unsigned h = 0; h < 8; ++h) {
        uint16_t query[512];
        for (unsigned d = 0; d < 512; ++d)
            query[d] = load<uint16_t>(m+query_offset(r,h+8*batch,d));
        const auto sink = load<float>(m + SINK + 32*batch + 4*h);
        double exact[641];
        exact[640] = sink;
        float top = -1e30f, partial[8]{}, accum[512]{};
        for (unsigned t = 0; t < 640; t += 64) {
            auto& tile = tiles[t/64];
            float logit[64], mass[64];
            const float old = top;
            for (unsigned i = 0; i < 64; ++i) {
                float dot = 0.f;
                const auto& token = kv[t+i];
                for (unsigned d = 0; d < 512; d += 16) {
                    dot = dot16(query+d, token.key+d, dot);
                    tile.qk[b][i/16][d/16][i%16][h] = bits(dot);
                }
                logit[i] = dot * (0.04419417382415922f * log2e);
                top = std::max(top, logit[i]);
                double dense = 0;
                for (unsigned d = 0; d < 512; ++d)
                    dense += double(expand(query[d]))*token.dense[d];
                exact[t+i] = dense/std::sqrt(512.);
            }
            const float alpha = exp2_negative(old - top);
            for (unsigned i = 0; i < 64; ++i) {
                mass[i] = exp2_negative(logit[i]-top);
                tile.masses[b][i/16][h][i%16] = bits(mass[i]);
            }
            for (unsigned j = 0; j < 8; ++j)
                partial[j] = partial[j]*alpha + sum_eight(mass+8*j);
            for (unsigned g = 0; g < 7; ++g) {
                float weighted[64], peak = 1.e-10f;
                for (unsigned i = 0; i < 64; ++i) {
                    weighted[i] = mass[i]*kv[t+i].scale[g];
                    peak = std::max(peak, weighted[i]);
                }
                const float sigma = peak / 448.f, inv_sigma = 1.f / sigma;
                uint8_t w[64];
                for (unsigned i = 0; i < 64; ++i) w[i] = pack_e4m3(weighted[i]*inv_sigma);
                for (unsigned j = 0; j < 64; ++j) {
                    const unsigned d = 64*g+j;
                    uint32_t c = 0;
                    for (unsigned p = 0; p < 2; ++p) {
                        uint8_t v[32];
                        for (unsigned i = 0; i < 32; ++i) v[i] = kv[t+32*p+i].raw[d];
                        c = k32_bits(w+32*p, v, c);
                        tile.ordinary[b][g][p][j][h] = c;
                    }
                    const float prior = accum[d]*alpha;
                    accum[d] = std::fma(fp(c), sigma, prior);
                }
            }
            uint16_t w[64];
            for (unsigned i = 0; i < 64; ++i) w[i] = bf16(mass[i]);
            for (unsigned j = 0; j < 64; ++j) {
                const unsigned d = 448+j;
                float c = accum[d]*alpha;
                for (unsigned p = 0; p < 4; ++p) {
                    uint16_t v[16];
                    for (unsigned i = 0; i < 16; ++i) v[i] = kv[t+16*p+i].key[d];
                    c = dot16(w+16*p, v, c);
                    tile.rotary[b][p][j][h] = bits(c);
                }
                accum[d] = c;
            }
        }
        float total = 0;
        for (float v : partial) total += v;
        const float sink_log2 = sink*log2e;
        const float rescale = exp2_negative(std::min(0.f, top-sink_log2));
        const float extra = exp2_negative(std::min(0.f, sink_log2-top));
        const float inv = total == 0.f ? 0.f : rescale / std::fma(total,rescale,extra);
        float lse = sink_log2;
        if (total > 0.f) {
            const float tokens = top + log2_positive(total);
            lse = std::max(tokens,sink_log2)
                + log2_positive(1.f + exp2_negative(-std::abs(tokens-sink_log2)));
        }
        store(m + LSE + r*256 + 32*batch + 4*h, lse);

        if (SINK_ONLY) {
            check(total == 0.f && lse == sink_log2, "underflow requires sink-only LSE");
            for (unsigned d = 0; d < 512; ++d) {
                check(accum[d] == 0.f, "underflow requires zero numerator");
                store<uint16_t>(m + OUTPUT + r*ROW_STRIDE + batch*8192 + 32*(d/2) + 4*h + 2*(d%2), 0);
            }
            continue;
        }
        // Separate high-precision dense comparison, independent of the
        // approximation order used by RV64 and the bit-level reference.
        const double max_logit = *std::max_element(exact, exact+641);
        double denom = 0;
        for (double& v : exact) denom += (v = std::exp(v-max_logit));
        const double exact_lse = (max_logit + std::log(denom))/std::log(2.);
        max_lse_error = std::max(max_lse_error, std::abs(lse-exact_lse));
        for (unsigned d = 0; d < 512; ++d) {
            const auto value = bf16(accum[d]*inv);
            store(m + OUTPUT + r*ROW_STRIDE + batch*8192 + 32*(d/2) + 4*h + 2*(d%2), value);
            double sum = 0, mag = 0;
            for (unsigned i = 0; i < 640; ++i) {
                const double v = exact[i]*kv[i].dense[d];
                sum += v;
                mag += std::abs(v);
            }
            const double ref = sum/denom;
            const double diff = std::abs(expand(value)-ref);
            check(diff <= .005 + mag/(16.*denom), "attention magnitude error");
            tolerance_misses += diff > .005 + .03*std::abs(ref);
            max_diff = std::max(diff,max_diff);
            sq_error += diff*diff;
            sq_value += ref*ref;
        }
    }
    if (SINK_ONLY) {
        std::cout << "SINK_ONLY " << req << ' ' << r << " all 8 heads" << '\n';
        return;
    }
    const double rms = std::sqrt(sq_error/sq_value);
    std::cout << "DENSE " << req << ' ' << r << " batch " << batch << " relative_rms " << rms
              << " max_abs " << max_diff << " max_lse_error " << max_lse_error
              << " tolerance_misses " << tolerance_misses << '\n';
    check(max_lse_error < 1.e-4 && rms < .05 && tolerance_misses == 0, "attention vs dense FP64");
}

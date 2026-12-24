#pragma once
// Folded groups, visible keys and Native TMA issue coordinates. Layout
// disjointness (including map and score row strides) is checked in fixture.cpp.
static_assert(n % 64 == 0 && n/16 <= 65536 && n <= (k == 512 ? 262144 : 1048576));
static_assert(uint64_t(n/16) * 17 <= 0xffffffffu && INDEX_KEYS(HISTORY-rows+1) > k);
static_assert(INDEX_Q % 128 == 0 && INDEX_K % 64 == 0 && INDEX_IDS % 128 == 0);
static_assert(QUERY % 64 == 0 && QUERY_WIDTH/8 <= 512 && k/32 <= 512);
static_assert(uint64_t(requests) * REQUEST_BYTES <= (1ULL << 32));
static_assert(LIST + 4*k <= 0x08010000 && LIVE_LIST + 4*k <= 0x08010000);

// Host-only, from packed DDR bytes. The ordered and dense passes share
// input decoding, but the dense pass has no tile or quantization boundaries.
Stream support(const Row& row, unsigned r) {
    const unsigned visible = HISTORY - SUFFIX_ROWS + 1 + r;
    Stream ids;
    for (unsigned id : row.ids) {
        require(id < INDEX_KEYS(visible), "noncausal ID");
        if (GLM) {
            for (unsigned i = 0; i < 4; ++i) ids.push_back(4*id+i);
        } else ids.push_back(id);
    }
    if (GLM)
        for (unsigned i = (visible/4)*4; i < visible; ++i) ids.push_back(i);
    require(ids.size() == 2048 + (GLM ? visible%4 : 0), "support length");
    return ids;
}

void addresses(Core& c, const uint8_t* m, const Row& row, unsigned req, unsigned r) {
    const auto base = req*REQUEST_BYTES;
    auto copy = [&](Stream& dst, unsigned src, unsigned dest, unsigned lines) {
        dst.push_back(base + src);
        dst.push_back(((dest/128) << 10) | lines);
    };
    copy(c.native_copies, INDEX_Q + 72*heads*r, 0, 72*heads/128);
    for (unsigned i = 0; i < n/16; ++i)
        copy(c.native_copies, INDEX_K + 1088*i, 0x1200 + (i%8)*1024, 8);
#if CSA_SMEM_SCORES
    for (float value : row.score) c.scores.push_back(bits(value));
#else
    const unsigned live = INDEX_KEYS(HISTORY-rows+r+1);
    for (unsigned pass = 0; pass < row.passes; ++pass)
        for (unsigned i = 0; i < live; i += 8192)
            copy(c.native_copies, SCORES + stride*r + 4*i, 0, (std::min(8192u, live-i)+31)/32);
#endif
    copy(c.folded_copies, INDEX_IDS + r*k*4, 0xd800, k/32);
    const auto ids = support(row, r);
    for (unsigned batch = 0; batch < HEAD_BATCHES; ++batch) {
        for (Stream* stream : {&c.native_copies, &c.folded_copies})
            copy(*stream, QUERY + r*QUERY_STRIDE + batch*QUERY_WIDTH*16, 0, QUERY_WIDTH/8);
        for (unsigned t = 0; t < ids.size(); t += 64) {
            unsigned addr[64];
            const unsigned count = std::min(64u, unsigned(ids.size())-t);
            for (unsigned i = 0; i < count; ++i) {
                const auto id = ids[t+i];
                c.maploads.push_back(base + GLOBAL_MAP + 4*id);
                const auto pos = load<unsigned>(m + GLOBAL_MAP + 4*id);
                require(pos == id, "identity mapping");
                addr[i] = base + GLOBAL_KV + pos*KV_STRIDE;
            }
            for (unsigned i = 0; i < count; i += 8)
                for (unsigned off : {512u,520u})
                    for (unsigned l = 0; l < 8 && i+l < count; ++l)
                        c.loads.push_back(addr[i+l] + off);
            for (unsigned i = 0; i < count; ++i)
                for (unsigned d = 0; d < (GLM ? 512u : 640u); d += 8)
                    c.loads.push_back(addr[i] + d + (d >= 512 ? 16 : 0));
        }
    }
}

struct Token {
    uint8_t raw[512]{};
    uint16_t key[QUERY_WIDTH]{};
    float scale[4]{}, dense[QUERY_WIDTH]{};
};
struct Tile {
    uint32_t qk[4][QUERY_WIDTH/16][16][8], pv[8][2][64][8], masses[4][8][16];
};

struct Reference {
    float worst = 0.f;
    unsigned misses = 0, elements = 0;
    template<bool trace = true>
    void attention(Core& core, uint8_t* m, const Row& row, unsigned r) {
        const auto ids = support(row, r);
        std::vector<Token> kv(TILES*64);
        const float scale = fp32(SCALE_BITS);
        for (unsigned i = 0; i < ids.size(); ++i) {
            const auto* src = m + GLOBAL_KV + ids[i]*KV_STRIDE;
            auto& v = kv[i];
            for (unsigned g = 0; g < 4; ++g) {
                v.scale[g] = load<float>(src + 512 + 4*g);
                require(std::isfinite(v.scale[g]) && v.scale[g] > 0.f, "cache scale");
                for (unsigned d = g*128; d < (g+1)*128; ++d) {
                    v.raw[d] = src[d];
                    v.key[d] = bf16(e4m3_value(src[d]));
                    v.dense[d] = e4m3_value(src[d])*v.scale[g];
                }
            }
            if (!GLM)
                for (unsigned d = 512; d < QUERY_WIDTH; ++d) {
                    v.key[d] = load<uint16_t>(src + 528 + (d-512)*2);
                    v.dense[d] = expand(v.key[d]);
                }
        }

        for (unsigned b = 0; b < HEAD_BATCHES; ++b) {
            uint16_t q[lanes][QUERY_WIDTH];
            for (unsigned h = 0; h < lanes; ++h)
                for (unsigned d = 0; d < QUERY_WIDTH; ++d)
                    q[h][d] = load<uint16_t>(m + prep::q_offset(r,b*8+h,d));
            float peak[lanes], denom[lanes]{}, num[lanes][512]{};
            std::fill_n(peak, lanes, -INFINITY);
            for (unsigned t = 0; t < TILES*64; t += 64) {
                Tile tr;
                for (unsigned h = 0; h < lanes; ++h) {
                    const float old = peak[h];
                    float logits[64], mass[64];
                    for (unsigned i = 0; i < 64; ++i) {
                        const auto& v = kv[t+i];
                        float sum = 0.f;
                        for (unsigned base = 0; base < QUERY_WIDTH; base += 128) {
                            float c = 0.f;
                            for (unsigned d = base; d < base+128 && d < QUERY_WIDTH; d += 16) {
                                c = dot16(q[h]+d, v.key+d, c);
                                tr.qk[i/16][d/16][i%16][h] = bits(c);
                            }
                            sum += base == 512 ? c : c*v.scale[base/128];
                        }
                        logits[i] = (t+i < ids.size()) ? sum*scale : -INFINITY;
                        peak[h] = std::max(peak[h], logits[i]);
                    }
                    float max_mass = 0.f;
                    const float alpha = exponential(old-peak[h]);
                    for (unsigned i = 0; i < 64; ++i) {
                        mass[i] = exponential(logits[i]-peak[h]);
                        max_mass = std::max(max_mass,mass[i]);
                        tr.masses[i/16][h][i%16] = bits(mass[i]);
                    }
                    float total = 0.f;
                    for (unsigned i = 0; i < 64; i += 16) {
                        float partial[32]{};
                        std::copy_n(mass+i,16,partial);
                        total += tree32(partial);
                    }
                    denom[h] = denom[h]*alpha + total;
                    for (unsigned g = 0; g < 4; ++g) {
                        float max_scale = 0.f;
                        for (unsigned i = 0; i < 64; ++i)
                            max_scale = std::max(max_scale,kv[t+i].scale[g]);
                        const float bound = std::max(max_mass*max_scale,1.e-10f);
                        const float sigma = bound*(1.f/448.f), inv = 448.f/bound;
                        uint8_t w[64];
                        for (unsigned i = 0; i < 64; ++i)
                            w[i] = pack_e4m3((mass[i]*kv[t+i].scale[g])*inv);
                        for (unsigned d = 128*g; d < 128*(g+1); ++d) {
                            uint32_t c = 0;
                            for (unsigned p = 0; p < 2; ++p) {
                                uint8_t v[32];
                                for (unsigned i = 0; i < 32; ++i) v[i] = kv[t+p*32+i].raw[d];
                                c = k32_bits(w+p*32,v,c);
                                tr.pv[d/64][p][d%64][h] = c;
                            }
                            num[h][d] = std::fma(fp32(c),sigma,num[h][d]*alpha);
                        }
                    }
                }
                auto record = [](Stream& stream, const auto& tensor) {
                    const auto at = stream.size();
                    stream.resize(at+sizeof tensor/4);
                    std::memcpy(stream.data()+at,&tensor,sizeof tensor);
                };
                if constexpr (trace) {
                    record(core.main,tr.qk);
                    record(core.main,tr.pv);
                    record(core.masses,tr.masses);
                }
            }
            for (unsigned h = 0; h < lanes; ++h) {
                std::vector<float> logits(ids.size());
                float top = -INFINITY, total = 0.f, dense[512]{};
                for (unsigned i = 0; i < ids.size(); ++i) {
                    float dot = 0.f;
                    for (unsigned d = 0; d < QUERY_WIDTH; ++d)
                        dot = std::fma(expand(q[h][d]),kv[i].dense[d],dot);
                    logits[i] = dot*scale;
                    top = std::max(top,logits[i]);
                }
                for (auto& x : logits) total += (x = std::exp(x-top));
                for (unsigned i = 0; i < ids.size(); ++i)
                    for (unsigned d = 0; d < 512; ++d)
                        dense[d] = std::fma(logits[i]/total,kv[i].dense[d],dense[d]);
                const float inv = 1.f/std::max(denom[h],1.f);
                for (unsigned d = 0; d < 512; ++d) {
                    auto value = bf16(num[h][d]*inv);
                    store(m + OUTPUT + r*ROW_STRIDE + 8192*b + 32*(d/2) + 4*h + 2*(d%2),value);
                    auto error = std::abs(expand(value)-dense[d]);
                    require(std::isfinite(error),"nonfinite attention output");
                    misses += error > .012f+.05f*std::abs(dense[d]);
                    worst = std::max(worst,error);
                    ++elements;
                }
            }
        }
    }
};

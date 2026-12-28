#pragma once
// CPU synthetic input path for the E5 profile dimensions. The timed kernel
// starts with prepared projections. Packing and exponent conventions follow
// operator_input.py. No GPU RNG stream or checkpoint equivalence is implied.
namespace prep {
constexpr unsigned q_offset(unsigned r, unsigned h, unsigned d) {
    return QUERY + r*QUERY_STRIDE + (h/8)*QUERY_WIDTH*16 + (d/16)*256 + (h%8)*32 + (d%16)*2;
}

void encode(uint8_t* dst, const float* x) {
    for (unsigned g = 0; g < 4; ++g) {
        float peak = 1.e-4f;
        for (unsigned d = 128*g; d < 128*(g+1); ++d) peak = std::max(peak, std::abs(x[d]));
        float scale = peak / 448.f;
        if (!GLM) scale = std::exp2(std::ceil(std::log2(scale)));
        store(dst + 512 + 4*g, scale);
        for (unsigned d = 128*g; d < 128*(g+1); ++d) dst[d] = pack_e4m3(x[d]/scale);
    }
    if (!GLM)
        for (unsigned d = 0; d < rope; ++d) store(dst + 528 + 2*d, bf16(x[512+d]));
}

// Scope parallelism to independent requests. The shared model is generated
// once, in its original serial order. Propagate exceptions from each worker.
template<class F> void for_requests(F fn) {
#ifdef FP8_BOARD
    if (const char* raw = std::getenv("OB4_BOARD_JOBS")) {
        const std::string arg(raw);
        if (arg.empty() || arg.size() > 2 || arg.find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("OB4_BOARD_JOBS must be 1..6");
        unsigned jobs = std::stoul(arg);
        if (!jobs || jobs > 6) throw std::invalid_argument("OB4_BOARD_JOBS must be 1..6");
        if (jobs > 1) {
            vector<std::future<void>> workers;
            for (unsigned i = 0; i < std::min(jobs, unsigned(REQUEST_COUNT)); ++i)
                workers.emplace_back(std::async(std::launch::async, [&, i] {
                    for (unsigned j = i; j < REQUEST_COUNT; j += jobs) fn(j);
                }));
            for (auto& worker : workers) worker.get();
            return;
        }
    }
#endif
    for (unsigned j = 0; j < REQUEST_COUNT; ++j) fn(j);
}

void generate(vector<uint8_t>& mem) {
    Rows inputs;
    for_requests([&](unsigned j) {
        auto* m = mem.data() + j*REQUEST_BYTES;
        Random init(713 + 97*j);
        for (unsigned r = 0; r < SUFFIX_ROWS; ++r) {
            auto& row = inputs[SUFFIX_ROWS*j+r];
            row.resize(hidden);
            for (auto& x : row) x = init.next();
        }
        for (unsigned t = 0; t < INDEX_KEYS(old); ++t) {
            float key[128];
            for (auto& x : key) x = rounded(init.next() * (GLM ? .6f : 1.f));
            pack(m + INDEX_K, t, key);
        }
        for (unsigned t = 0; t < HISTORY; ++t) {
            store(m + GLOBAL_MAP + 4*t, t);
            if (t >= old) continue;
            float token[QUERY_WIDTH];
            for (auto& x : token) x = rounded(init.next() * .6f);
            encode(m + GLOBAL_KV + t*KV_STRIDE, token);
        }
        for (unsigned tile = 0; tile < SUFFIX_ROWS/2; ++tile) {
            auto* p = m + 128*tile;
            const uint64_t base = DDR_BASE + j*REQUEST_BYTES;
            std::memset(p, 0, 128);
            store(p, base + INDEX_Q + 2*tile*INDEX_HEADS*72);
            store(p + 8, base + INDEX_K);
            store(p + 16, base + INDEX_IDS + 2*tile*INDEX_TOPK*4);
            store<uint32_t>(p + 24, INDEX_KEYS(HISTORY)/16);
            store<uint32_t>(p + 28, 8 + 2*(INDEX_HEADS==64) + (INDEX_TOPK==2048));
            store<uint32_t>(p + 32, INDEX_KEYS(old + 2*tile + 1));
            store<uint32_t>(p + 36, INDEX_KEYS(old + 2*tile + 2));
        }
    });

    Random model(1000713);
    Rows latent = MISTRAL ? inputs : project(model, inputs, rank, 1.f);
    Rows source = latent;
    for (auto& row : source) norm(row.data(), row.size(), 1.f, MISTRAL);
    Rows iq = project(model, source, INDEX_HEADS*index_span, 1.f);
    Rows ik = project(model, inputs, index_span + INDEX_HEADS, 1.f);
    Rows kv = project(model, inputs, QUERY_WIDTH, .6f);
    if (GLM) latent = source;
    if (!MISTRAL && !GLM)
        for (unsigned i = 0; i < R; ++i)
            latent[i].insert(latent[i].begin(), source[i].begin(), source[i].end());
    constexpr unsigned step = nope + (GLM ? 0 : rope) + (GLM || MISTRAL ? 0 : 128);
    Rows raw = project(model, latent, MAIN_HEADS*step, .6f);

    if (MISTRAL) {
        // Learned per-head affine log-position gains, shared across requests.
        auto scale = [&](Rows& rows, unsigned count, unsigned stride) {
            for (unsigned h = 0; h < count; ++h) {
                float a = rounded(model.next() * (.05f/std::sqrt(float(count))));
                float b = rounded(1.f + rounded(model.next() * (.1f/std::sqrt(float(count)))));
                for (unsigned i = 0; i < R; ++i) {
                    float t = rounded(std::log(float(old + (i%SUFFIX_ROWS) + 1)));
                    float gain = rounded(rounded(t*a)+b);
                    for (unsigned d = 0; d < stride; ++d) {
                        float& x = rows[i][h*stride+d];
                        x = rounded(x*gain);
                    }
                }
            }
        };
        scale(iq, INDEX_HEADS, 128);
        scale(raw, MAIN_HEADS, step);
    }
    for (auto& key : ik) norm(key.data(), index_span, 1.f, true);
    if (GLM) {
        Rows gate = project(model, inputs, index_span, 1.f);
        float ape[4][128];
        for (auto& row : ape)
            for (float& x : row) x = rounded(model.next()/std::sqrt(128.f));
        for (unsigned j = 0; j < REQUEST_COUNT; ++j) {
            auto* m = mem.data() + j*REQUEST_BYTES;
            float pooled[128];
            for (unsigned d = 0; d < index_span; ++d) {
                float scale = -INFINITY, sum = 0.f, value = 0.f;
                for (unsigned r = 0; r < 4; ++r)
                    scale = std::max(scale, gate[4*j+r][d] + ape[r][d]);
                for (unsigned r = 0; r < 4; ++r) {
                    float weight = std::exp(gate[4*j+r][d] + ape[r][d] - scale);
                    sum += weight;
                    value += weight * ik[4*j+r][d];
                }
                pooled[d] = rounded(value/sum);
            }
            mix_index(pooled, 0);
            pack(m + INDEX_K, INDEX_KEYS(old), pooled);
        }
    }
    for (unsigned i = 0; i < R; ++i) {
        auto* m = mem.data() + (i/SUFFIX_ROWS)*REQUEST_BYTES;
        const unsigned r = i%SUFFIX_ROWS, t = old+r;
        if (!GLM) {
            if (MISTRAL) rotate(ik[i].data(), t);
            else mix_index(ik[i].data(), t);
            pack(m + INDEX_K, t, ik[i].data());
        }
        for (unsigned h = 0; h < INDEX_HEADS; ++h) {
            float* q = iq[i].data() + h*index_span;
            if (MISTRAL) rotate(q,t);
            else mix_index(q,t);
            const float weight = ik[i][index_span+h] * (1.f/std::sqrt(float(index_span*INDEX_HEADS)));
            pack(m + INDEX_Q, r*INDEX_HEADS+h, q, &weight);
        }
        norm(kv[i].data(), 512, .6f);
        if (!GLM) rotate(kv[i].data() + 512,t);
        encode(m + GLOBAL_KV + t*KV_STRIDE, kv[i].data());
    }
    for (unsigned h = 0; h < MAIN_HEADS; ++h) {
        Rows q = project(model, raw, 512, 1.f, h*step, nope);
        for (unsigned i = 0; i < R; ++i) {
            auto* m = mem.data() + (i/SUFFIX_ROWS)*REQUEST_BYTES;
            const unsigned r = i%SUFFIX_ROWS;
            auto* tail = raw[i].data() + h*step + nope;
            if (!GLM) rotate(tail, old + r);
            for (unsigned d = 0; d < QUERY_WIDTH; ++d)
                store(m + q_offset(r,h,d), bf16(d < 512 ? q[i][d] : tail[d-512]));
        }
    }
}
} // namespace prep

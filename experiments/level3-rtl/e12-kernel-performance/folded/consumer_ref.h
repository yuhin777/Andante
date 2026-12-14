// Host checks for the bounded E4M3 test domain. Read the page tables from
// logical DDR independently of the RV64 SMEM layout and packed fragments.
#pragma once

float exp2_negative(float x) {
    x = std::max(x, -150.f);
    const int n = int(std::nearbyint(x));
    float y = (x - float(n)) * 0.6931471805599453f;
    float p = 1.f/5040.f;
    for (float c : {1.f/720.f, 1.f/120.f, 1.f/24.f, 1.f/6.f, .5f, 1.f, 1.f})
        p = std::fma(p, y, c);
    return std::ldexp(p, n);
}
constexpr float log2e = 1.4426950408889634f;

float log2_positive(float x) {
    int e;
    float u = std::frexp(x, &e)*2.f;
    const float y = (u-1.f)/(u+1.f);
    float p = 1.f/15.f;
    for (int i = 13; i > 0; i -= 2) p = std::fma(p, y*y, 1.f/i);
    return std::fma((y+y)*p, log2e, float(e-1));
}

float raw_fp8(uint8_t x) {
    const int e = (x >> 3) & 15;
    check(e >= 10 && e <= 13, "out-of-domain E4M3 cache operand");
    const float magnitude = std::ldexp(float(8 + (x & 7)), e-10);
    return x & 128 ? -magnitude : magnitude;
}

float quantized_weight(float x) {
    // E4M3 RNE, checked independently of the kernel's bit manipulation.
    // Within this fixture every rounded coefficient is an integer.
    if (x == 0.f) return 0.f;
    check(x >= 8.f && x < 464.f, "out-of-domain E4M3 probability");
    int e;
    const float m = std::frexp(x, &e);
    return std::min(448.f, std::ldexp(std::nearbyint(m*16.f), e-4));
}

struct Token {
    std::array<uint16_t,512> key;
    std::array<uint16_t,448> raw;
    std::array<float,7> scale;
};

float pv(const Token* tokens, const uint16_t* w, unsigned d, float c) {
    // Prove both K32 boundary values from an exact integer reduction.
    // For rotary features preserve all 4 K16 updates to the running C.
    int sum = 0;
    for (unsigned i = 0; i < 64; i += 16) {
        uint16_t v[16];
        for (unsigned u = 0; u < 16; ++u) {
            const auto& t = tokens[i+u];
            v[u] = d < 448 ? t.raw[d] : t.key[d];
            if (d < 448)
                sum += int(expand(v[u])) * int(expand(w[i+u]));
        }
        c = dot16(w+i,v,c);
        if (d < 448 && i%32 == 16)
            check(c == float(sum), "FP8 K32 feedback differs from exact integral sum");
    }
    return c;
}

float sum_eight(const float* x) {
    return ((x[0]+x[1]) + (x[2]+x[3])) + ((x[4]+x[5]) + (x[6]+x[7]));
}

void check_consumer(uint8_t* m, unsigned r, unsigned req, unsigned length, const Ids& selected,
                    Trace* trace, Trace* loads, bool native, unsigned batch) {
    const auto copy = [&](unsigned src, unsigned dest, unsigned lines, unsigned ordinal) {
        if (!trace) return;
        match(trace->word(), req*REQUEST_BYTES + src, r, ordinal, "TMA physical source");
        match(trace->word(), ((dest/128)<<10) + lines, r, ordinal, "TMA destination and extent");
    };
    if (batch) {
        copy(QUERY + ROW_STRIDE*r + batch*8192, 0, 64, 0);
    } else if (native && trace) {
        copy(INDEX_Q + 4608*r, 0, 36, 0);
        for (unsigned g = 0; g < length/64; ++g)
            copy(INDEX_K + 1088*g, 0x1200 + (g%8)*1024, 8, g);
        // A complete cached row needs one TMA. The original streaming
        // binary can revisit a pair of 8192-word and tail transfers.
        const auto live = live_count(length,r);
        bool cached = false, started = false;
        unsigned next = 0;
        while (true) {
            const auto address = trace->word();
            if (address == req*REQUEST_BYTES + QUERY + ROW_STRIDE*r) break;
            check(!cached, "native score reload after resident copy");
            const auto off = address - (req*REQUEST_BYTES + SCORES + score_stride*r);
            match(off, next*4, r, next, "native score address");
            const auto lines = trace->word();
            if (!started && lines == (live+31)/32) {
                cached = true;
            } else {
                check(live > 8192, "unexpected streamed score copy");
                const auto count = std::min(8192u, live-next);
                match(lines, (count+31)/32, r, next, "native score copy");
                next = next + count == live ? 0 : next + count;
            }
            started = true;
        }
        check(started && !next, "incomplete native score transfer");
        match(trace->word(), 64, r, 0, "native query copy");
    } else {
        copy(INDEX_IDS + r*2048, 0xe000, 16, 0);
        copy(QUERY + ROW_STRIDE*r, 0, 64, 0);
    }
    std::vector<Token> kv(640);
    std::array<unsigned,64> footers{};
    for (unsigned i = 0; i < 640; ++i) {
        const bool local = i < 128;
        const unsigned id = local ? length-rows-127+r+i : selected.at(i-128);
        const unsigned src = kv_offset(m, local, id);
        const unsigned dst = 0x2000 + (i%64)*640;
        copy(src, dst, 3, i);
        copy(src+448, dst+512, 1, i);
        auto& t = kv[i];
        const auto footer = src - 576*(id%64) + 36864 + 8*(id%64);
        if (loads) {
            // Each gather takes the residual 64 B in eight lanes, then
            // fetches one 64-bit footer per logical entry in tile order.
            for (unsigned lane = 0; lane < 8; ++lane)
                match(loads->word(), req*REQUEST_BYTES + src + 384 + 8*lane,
                      r, 8*i+lane, "KV residual address");
            footers[i%64] = req*REQUEST_BYTES + footer;
            if (i%64 == 63)
                for (unsigned j = 0; j < 64; ++j)
                    match(loads->word(), footers[j], r, i-63+j, "KV scale address");
        }
        for (unsigned j = 0; j < 7; ++j) {
            t.scale[j] = std::ldexp(1.f, int(m[footer+j])-127);
            for (unsigned d = j*64; d < j*64+64; ++d) {
                const float raw = raw_fp8(m[src+d]);
                t.raw[d] = bf16(raw);
                t.key[d] = bf16(raw*t.scale[j]);
            }
        }
        for (unsigned d = 448; d < 512; ++d)
            t.key[d] = load<uint16_t>(m+src+448+2*(d-448));
    }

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
            float logit[64], mass[64];
            const float old = top;
            for (unsigned i = 0; i < 64; ++i) {
                float dot = 0.f;
                const auto& key = kv[t+i].key;
                for (unsigned d = 0; d < 512; d += 16)
                    dot = dot16(query+d, key.data()+d, dot);
                logit[i] = dot * (0.04419417382415922f * log2e);
                top = std::max(top, logit[i]);
                double dense = 0;
                for (unsigned d = 0; d < 512; ++d)
                    dense += double(expand(query[d]))*expand(key[d]);
                exact[t+i] = dense/std::sqrt(512.);
            }
            const float alpha = exp2_negative(old - top);
            for (unsigned i = 0; i < 64; ++i)
                mass[i] = exp2_negative(logit[i]-top);
            for (unsigned j = 0; j < 8; ++j)
                partial[j] = partial[j]*alpha + sum_eight(mass+8*j);
            for (unsigned b = 0; b < 8; ++b) {
                uint16_t w[64];
                float scale = 1.e-10f;
                if (b < 7) {
                    float weighted[64];
                    for (unsigned i = 0; i < 64; ++i) {
                        weighted[i] = mass[i] * kv[t+i].scale[b];
                        scale = std::max(scale, weighted[i]);
                    }
                    scale /= 448.f;
                    for (unsigned i = 0; i < 64; ++i)
                        w[i] = bf16(quantized_weight(weighted[i]*(1.f/scale)));
                } else {
                    for (unsigned i = 0; i < 64; ++i)
                        w[i] = bf16(mass[i]);
                }
                for (unsigned d = b*64; d < b*64+64; ++d) {
                    float prior = accum[d]*alpha;
                    accum[d] = b < 7 ? std::fma(pv(&kv[t], w, d, 0.f), scale, prior)
                                     : pv(&kv[t], w, d, prior);
                }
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
                const double v = exact[i]*expand(kv[i].key[d]);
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
    std::cout << "DENSE " << req << ' ' << r << " relative_rms " << rms
              << " max_abs " << max_diff << " max_lse_error " << max_lse_error
              << " tolerance_misses " << tolerance_misses << '\n';
    check(max_lse_error < 1.e-4 && rms < .05 && tolerance_misses == 0, "attention vs dense FP64");
}

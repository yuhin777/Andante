#pragma once
// CPU version of the dots_bf preparation in E5 operator_input.py. Parameters
// and request histories are synthetic. Host RNG streams are distinct from
// CUDA. All eight hidden rows share one set of projection matrices.
namespace prep {
using std::vector;
using csa_attn::detail::bf16;
using csa_attn::detail::expand;
using csa_attn::detail::store;
constexpr unsigned R = SUFFIX_ROWS * REQUEST_COUNT;
constexpr unsigned hidden = 5120, rank = 1024, nope = 128, rope = 64;
constexpr unsigned width = 512 + rope;
constexpr unsigned index_span = 128;
constexpr unsigned old = HISTORY - SUFFIX_ROWS;

struct Random {
    std::mt19937 source;
    std::normal_distribution<float> sample;
    explicit Random(uint32_t seed) : source(seed), sample(0.f, 1.f) {}
    float next() { return expand(bf16(sample(source))); }
};

inline float rounded(float x) { return expand(bf16(x)); }
using Rows = std::array<vector<float>, R>;

Rows project(Random& model, const Rows& src, unsigned outputs, float gain,
             unsigned offset = 0, unsigned count = 0) {
    if (!count) count = src[0].size();
    const float scale = gain / std::sqrt(float(count));
    Rows dst;
    for (auto& row : dst) row.resize(outputs);
    vector<float> weight(count);
    for (unsigned y = 0; y < outputs; ++y) {
        for (float& x : weight) x = rounded(model.next() * scale);
        for (unsigned row = 0; row < R; ++row) {
            const auto* x = src[row].data() + offset;
            float sum = 0.f;
            for (unsigned i = 0; i < count; ++i) sum += x[i] * weight[i];
            dst[row][y] = rounded(sum);
        }
    }
    return dst;
}

void norm(float* x, unsigned n, float gain, bool subtract_mean = false) {
    float mean = 0.f;
    if (subtract_mean) {
        for (unsigned i = 0; i < n; ++i) mean += x[i];
        mean /= n;
    }
    float s = 0.f;
    for (unsigned i = 0; i < n; ++i) s += (x[i]-mean) * (x[i]-mean);
    const float inv = 1.f / std::sqrt(s/n + (subtract_mean ? 1.e-6f : 1.e-5f));
    for (unsigned i = 0; i < n; ++i) x[i] = rounded(((x[i]-mean) * inv) * rounded(gain));
}

void rotate(float* x, unsigned position) {
    float y[rope];
    for (unsigned i = 0; i < rope/2; ++i) {
        const float angle = position / std::pow(10000.f, float(i) / 32.f);
        const float a = x[2*i], b = x[2*i+1];
        y[i] = rounded(a * std::cos(angle) - b * std::sin(angle));
        y[i+32] = rounded(a * std::sin(angle) + b * std::cos(angle));
    }
    std::copy_n(y, rope, x);
}

void mix_index(float* x, unsigned position) {
    rotate(x, position);
    float y[index_span];
    const float gain = rounded(1.f / std::sqrt(float(index_span)));
    for (unsigned i = 0; i < index_span; ++i) {
        float sum = 0.f;
        for (unsigned j = 0; j < index_span; ++j)
            sum += x[j] * (__builtin_parity(i & j) ? -gain : gain);
        y[i] = rounded(sum);
    }
    std::copy_n(y, index_span, x);
}

// Absolute 32-value group maximum, UE8M0 upward scale, nearest-even E2M1.
// Payload halves and the four scale bytes occupy the native Indexer planes.
void pack(uint8_t* start, unsigned row, const float* src, const float* weight = nullptr) {
    static constexpr float thresholds[] = {.25f, .75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.f};
    auto* block = start + (weight ? 1152 : 1088) * (row / 16);
    for (unsigned group = 0; group < 4; ++group) {
        float maximum = 0.f;
        for (unsigned i = 32*group; i < 32*(group+1); ++i)
            maximum = std::max(maximum, std::abs(src[i]));
        const int power = std::ceil(std::log2(std::max(maximum, 6.f * 0x1p-126f) / 6.f));
        if (power < -126 || power > 127) throw std::runtime_error("MXFP4 scale range");
        block[1024 + (row%16)*4 + group] = uint8_t(power + 127);
        for (unsigned i = 32*group; i < 32*(group+1); ++i) {
            const float mag = std::ldexp(std::abs(src[i]), -power);
            uint8_t code = std::signbit(src[i]) ? 8 : 0;
            for (unsigned j = 0; j < 7; ++j)
                code += j%2 ? mag >= thresholds[j] : mag > thresholds[j];
            auto& b = block[512*(i/64) + 32*(row%16) + i%64/2];
            b = i%2 ? b | (code << 4) : code;
        }
    }
    if (weight) store(block + 1088 + (row%16)*4, *weight);
}

constexpr unsigned q_offset(unsigned r, unsigned h, unsigned d) {
    return QUERY + r*QUERY_STRIDE + (h/8)*9216 + (d/16)*256 + (h%8)*32 + (d%16)*2;
}

void generate(std::vector<uint8_t>& mem) {
    Random model(1000713);
    Rows inputs;
    for (unsigned j = 0; j < REQUEST_COUNT; ++j) {
        Random init(713 + 97*j);
        auto* m = mem.data() + REQUEST_BYTES*j;
        for (unsigned r = 0; r < SUFFIX_ROWS; ++r) {
            auto& row = inputs[SUFFIX_ROWS*j+r];
            row.resize(hidden);
            for (auto& x : row) x = init.next();
        }
        for (unsigned t = 0; t < HISTORY; ++t) {
            store(m + GLOBAL_MAP + 4*t, t);
            if (t >= old) continue;
            float key[index_span];
            for (float& x : key) x = init.next();
            pack(m + INDEX_K, t, key);
        }
        for (unsigned t = 0; t < old; ++t)
            for (unsigned d = 0; d < width; ++d)
                store(m + GLOBAL_KV + t*KV_STRIDE + 2*d, bf16(init.next() * .6f));
        for (unsigned tile = 0; tile < SUFFIX_ROWS/2; ++tile) {
            auto* p = m + 128*tile;
            const uint64_t base = DDR_BASE + j*REQUEST_BYTES;
            std::memset(p, 0, 128);
            store(p, base + INDEX_Q + 2*tile*INDEX_HEADS*72);
            store(p + 8, base + INDEX_K);
            store(p + 16, base + INDEX_IDS + 2*tile*INDEX_TOPK*4);
            store<uint32_t>(p + 24, HISTORY/16);
            store<uint32_t>(p + 28, 11);   // H64, Top-2048, two rows
            store<uint32_t>(p + 32, old + 2*tile + 1);
            store<uint32_t>(p + 36, old + 2*tile + 2);
        }
    }
    Rows latent = project(model, inputs, rank, 1.f);
    for (auto& row : latent) {
        norm(row.data(), rank, 1.f);
        for (auto& x : row) x = rounded(x * std::sqrt(float(hidden)/rank));
    }
    Rows iq = project(model, latent, INDEX_HEADS*index_span, 1.f);
    Rows ik = project(model, inputs, index_span + INDEX_HEADS, 1.f);
    Rows kv = project(model, inputs, width, .6f);
    Rows raw = project(model, latent, MAIN_HEADS*(nope+rope), .6f);
    for (unsigned i = 0; i < R; ++i) {
        auto* m = mem.data() + (i / SUFFIX_ROWS)*REQUEST_BYTES;
        const unsigned r = i % SUFFIX_ROWS, t = old + r;
        norm(ik[i].data(), index_span, 1.f, true);
        mix_index(ik[i].data(), t);
        pack(m + INDEX_K, t, ik[i].data());
        for (unsigned h = 0; h < INDEX_HEADS; ++h) {
            float* q = iq[i].data() + h*index_span;
            mix_index(q, t);
            const float weight = ik[i][index_span+h] * (1.f/std::sqrt(float(index_span*INDEX_HEADS)));
            pack(m + INDEX_Q, r*INDEX_HEADS+h, q, &weight);
        }
        norm(kv[i].data(), 512, .6f);
        norm(kv[i].data() + 512, rope, 1.f);
        rotate(kv[i].data() + 512, t);
        for (unsigned d = 0; d < width; ++d)
            store(m + GLOBAL_KV + t*KV_STRIDE + 2*d, bf16(kv[i][d]));
    }
    // Generate all 128 Main heads, even when replay consumes the first M8.
    for (unsigned h = 0; h < MAIN_HEADS; ++h) {
        const unsigned col = h*(nope + rope);
        Rows q = project(model, raw, 512, 1.f, col, nope);
        for (unsigned i = 0; i < R; ++i) {
            auto* m = mem.data() + (i / SUFFIX_ROWS)*REQUEST_BYTES;
            const unsigned r = i % SUFFIX_ROWS;
            auto* tail = raw[i].data() + col + nope;
            rotate(tail, old + r);
            for (unsigned d = 0; d < width; ++d)
                store(m + q_offset(r,h,d), bf16(d < 512 ? q[i][d] : tail[d-512]));
        }
    }
}
} // namespace prep

// Compile from a staged case with -I <case>. No DDR image is allocated.
#define main staged_main
#include "oracle.cpp"
#undef main
#include <random>

int main() try {
    std::mt19937 rng(190713);
    const auto check = [](bool ok) { q1k::require(ok, "arithmetic mismatch"); };
    check(q1k::rank(0, 0) == q1k::rank(-0.f, 0));
    check(q1k::rank(-1, 1048575) < q1k::rank(-0.f, 0));
    check(q1k::rank(1, 1048575) < q1k::rank(std::nextafter(1.f, 2.f), 0));
    check(q1k::rank(1, 524287) < q1k::rank(1, 524288));
    check(q1k::rank(1, 1048575) - q1k::rank(1, 0) == 1048575);
    for (unsigned r = 0; r < Q_ROWS; r += 2) {
        std::array<uint32_t, 32> d;
        d.fill(0xa5a5a5a5);
        q1k::descriptor(reinterpret_cast<uint8_t *>(d.data()), r);
        auto addr = [&](unsigned j) { return d[j] | (uint64_t(d[j + 1]) << 32); };
        const auto base = uint64_t(DDR_BASE) + (r / 4) * uint64_t(REQUEST_BYTES);
        check(addr(0) == base + INDEX_Q + (r % 4) * INDEX_HEADS * 72);
        check(addr(2) == DDR_BASE + INDEX_K);
        check(addr(4) == base + INDEX_IDS + (r % 4) * INDEX_TOPK * 4);
        check(d[6] == (INDEX_TOPK == 512 ? HISTORY / 4 : HISTORY - WINDOW) / 16);
        check(d[7] == 8 + 2 * (INDEX_HEADS == 64) + (INDEX_TOPK == 2048));
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned n = HISTORY - Q_ROWS + 1 + r + i;
            check(d[8 + i] == (INDEX_TOPK == 512 ? n / 4 : n - WINDOW));
        }
        check(std::all_of(d.begin() + 10, d.end(), [](unsigned v) { return !v; }));
    }
    std::vector<unsigned> order(q1k::live(0));
    std::iota(order.begin(), order.end(), 0u);
    std::vector<float> scores(order.size());
    std::vector<uint64_t> pairs;
    for (unsigned i : order) {
        scores[i] = int(rng() % 17) - 8;
        pairs.push_back(q1k::rank(scores[i], i));
    }
    std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
        return scores[a] == scores[b] ? a > b : scores[a] > scores[b];
    });
    order.resize(INDEX_TOPK);
    std::sort(order.begin(), order.end());
    q1k::Image small(INDEX_IDS + INDEX_TOPK * 4, 0xa5);
    check(q1k::select(small.data(), 0, pairs) == order);
#if Q1K_CSA
    check_k32();
    for (unsigned i = 0; i < 8192; ++i) {
        Vector a, b;
        for (auto &x : a)
            x = int(rng() % 13) - 6;
        for (auto &x : b)
            x = int(rng() % 13) - 6;
        check(csa_dot(a, b) == std::inner_product(a.begin(), a.end(), b.begin(), 0));
    }
#else
    for (unsigned i = 0; i < 16384; ++i) {
        Vector a, b;
        for (auto *x : {&a, &b}) {
            for (auto &v : x->x)
                v = rng() % 16;
            unsigned base = 96 + rng() % 62;
            for (auto &v : x->scale)
                v = base + rng() % 4;
        }
        Decoded q(a), key(b);
        check(q.fast && key.fast);
        check(bits(dot128(q, key)) == bits(scalar(a, b)));
    }
    Vector a, b;
    for (unsigned i = 0; witness(i, a, b); ++i)
        check(bits(dot128(Decoded(a), Decoded(b))) == bits(scalar(a, b)));
    prep::Rows x;
    for (auto &row : x) {
        row.resize(83);
        for (float &v : row)
            v = (int(rng() % 32769) - 16384) * 0x1p-13f;
    }
    q1k::jobs = 3;
    prep::Random model(1837), serial(1837);
    auto y = prep::project(model, x, 528, .6f, 7, 64);
    for (unsigned j = 0; j < 528; ++j) {
        float w[64];
        for (float &v : w)
            v = prep::rounded(serial.next() * (.6f / 8.f));
        for (unsigned r = 0; r < x.size(); ++r) {
            float sum = 0.f;
            for (unsigned i = 0; i < 64; ++i)
                sum += x[r][i + 7] * w[i];
            check(bits(y[r][j]) == bits(prep::rounded(sum)));
        }
    }
    check(bits(serial.next()) == bits(model.next()));
#endif
    std::cout << "PASS descriptors, rank ties, candidate order and dot arithmetic";
#if !Q1K_CSA
    std::cout << ", ordered projection and RNG state";
#endif
    std::cout << std::endl;
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}

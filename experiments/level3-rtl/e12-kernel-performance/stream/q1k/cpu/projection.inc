// The E8 RNG visits output, then input. Transpose a small weight panel so
// vector lanes span outputs. Every output still accumulates its inputs in
// increasing scalar order, with separate multiplication and addition.
Rows project(Random &model, const Rows &src, unsigned outputs, float gain, unsigned offset = 0,
             unsigned count = 0) {
    if (!count)
        count = src[0].size();
    const float scale = gain / std::sqrt(float(count));
    const unsigned lanes = 16, block = 512;
    q1k::require(outputs % lanes == 0 && offset + count <= src[0].size(), "projection shape");
    Rows dst;
    for (auto &row : dst)
        row.resize(outputs);
    vector<float> w(count * std::min(block, outputs));
    for (unsigned base = 0; base < outputs; base += block) {
        const unsigned size = std::min(block, outputs - base);
        for (unsigned y = 0; y < size; y += lanes)
            for (unsigned p = 0; p < lanes; ++p)
                for (unsigned i = 0; i < count; ++i)
                    w[count * y + lanes * i + p] = rounded(model.next() * scale);
        q1k::parallel(R, [&](unsigned r) {
            const auto *x = src[r].data() + offset;
            for (unsigned y = 0; y < size; y += lanes) {
                float sum[lanes]{};
                const auto *weights = w.data() + y * count;
                for (unsigned i = 0; i < count; ++i)
                    for (unsigned p = 0; p < lanes; ++p)
                        sum[p] += x[i] * weights[lanes * i + p];
                for (unsigned p = 0; p < lanes; ++p)
                    dst[r][base + y + p] = rounded(sum[p]);
                if (!r && !y) {
                    float ref = 0.f;
                    for (unsigned i = 0; i < count; ++i)
                        ref += x[i] * weights[lanes * i];
                    q1k::require(bits(sum[0]) == bits(ref), "projection reduction order");
                }
            }
        });
    }
    return dst;
}

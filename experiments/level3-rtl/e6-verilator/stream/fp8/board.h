#pragma once
// Retain the complete poisoned image plus compact per-arm scratch. The
// board exposes DDR, but has no ports for the simulator's internal traces.
void prepare(const fs::path& path) {
    const auto dir = path / "expected";
    require(fs::create_directory(dir), "expected directory must be new");
    Bytes mem(mem_bytes, 0xa5);
    prep::generate(mem);
    save(path/"input.bin", mem.data(), mem.size());
    Stream selected(size_t(requests)*rows*k), scores(size_t(requests)*rows*n);
    Reference ref[requests];
    prep::for_requests([&](unsigned req) {
        auto* m = mem.data() + size_t(req)*REQUEST_BYTES;
        std::vector<Vector> keys(n);
        for (unsigned i = 0; i < n; ++i) keys[i] = unpack(m + INDEX_K, i, false);
        Core core;
        for (unsigned r = 0; r < rows; ++r) {
            Row row;
            produce(m, keys, r, row);
            const size_t j = req*rows+r;
            require(row.ids.size() == k && row.score.size() == n, "incomplete index row");
            std::copy(row.ids.begin(), row.ids.end(), selected.begin()+j*k);
            std::transform(row.score.begin(), row.score.end(), scores.begin()+j*n, bits);
            ref[req].attention<false>(core, m, row, r);
        }
    });
    unsigned elements = 0;
    float worst = 0.f;
    for (const auto& check : ref) {
        require(!check.misses, "BF16 result exceeds FP32 fixture tolerance");
        require(check.elements == rows*HEAD_BATCHES*lanes*512, "incomplete FP8-KV coverage");
        elements += check.elements;
        worst = std::max(worst, check.worst);
    }
    std::cout << "Dense FP32 comparison across " << elements << " active outputs, max error "
              << worst << ", tolerance misses 0\n";
    save(dir/"attention.bin", mem.data(), mem.size());
    save(dir/"ids.bin", selected.data(), selected.size()*4);
    save(dir/"scores.bin", scores.data(), scores.size()*4);
}

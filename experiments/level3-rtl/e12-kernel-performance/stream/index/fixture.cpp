// Prepare a bounded, reproducible workload and verify every accepted stream.
#include "layout.h"
#include "attention_ref.h"
#include <cfenv>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include "oracle.h"  // Reuse the CSA index functions in the anonymous namespace.

static_assert(rows == 4 && max_keys % 64 == 0 && sizeof(unsigned) == 4);
static_assert(rows/2*128 <= INDEX_Q && INDEX_Q + rows*heads*72 <= INDEX_K);
static_assert(INDEX_K + (max_keys/16)*1088 <= SCORES && 4*max_keys <= score_stride);
static_assert(SCORES + rows*score_stride <= INDEX_IDS && INDEX_IDS + 4*rows*k <= REQUEST_BYTES);

void check_copies(Trace& t, unsigned req, unsigned r, unsigned passes) {
    auto copy = [&](unsigned addr, unsigned dst, unsigned lines) {
        match(t.word(), req*REQUEST_BYTES + addr, r, addr, "TMA source");
        match(t.word(), ((dst/128) << 10) | lines, r, addr, "TMA destination and extent");
    };
    copy(INDEX_Q + 72*heads*r, 0, 72*heads/128);
    for (unsigned g = 0; g < max_keys/16; ++g)
        copy(INDEX_K + 1088*g, 0x1200 + (g%8)*1024, 8);
    const auto live = live_count(HISTORY,r);
    for (unsigned p = 0; p < passes; ++p)
        for (unsigned start = 0; start < live; start += 8192)
            copy(SCORES + score_stride*r + 4*start, 0,
                 (std::min(8192u,live-start)+31)/32);
}

void verify_image(const std::string& path, const Bytes& expected) {
    Bytes image(expected.size());
    std::ifstream file(path, std::ios::binary);
    check(file.read(reinterpret_cast<char*>(image.data()), image.size()) && file.peek() == EOF,
          "missing or incomplete image " + path);
    for (unsigned i = 0; i < image.size(); ++i)
        if (expected[i] != image[i])
            match(image[i], expected[i], i/REQUEST_BYTES, i%REQUEST_BYTES, path.c_str());
}

void process(const std::string& in, const std::string& raw, const std::string& mode) {
    const bool native = mode == "native", replay = !mode.empty();
    check(!replay || native || mode == "mixed", "unknown mode");
    check(std::fegetround() == FE_TONEAREST, "need RNE");
    Bytes mem(size, 0xa5);
    Core cores[2];
    if (replay) for (unsigned c = 0; c < 2; ++c) {
        auto& core = cores[c];
        core.dots.open(raw, "dots", c);
        core.ids.open(raw, "ids", c);
        core.ranks.open(raw, "ranks", c);
        core.copies.open(raw, "copies", c);
        core.main.open(raw, "main", c);
        core.masses.open(raw, "masses", c);
        core.loads.open(raw, "loads", c);
        core.maploads.open(raw, "maploads", c);
        if (native && CSA_SMEM_SCORES) core.captured.open(raw, "scores", c);
    }
    uint64_t valid = 0;
    for (unsigned req = 0; req < requests; ++req) {
        auto* m = mem.data()+req*REQUEST_BYTES;
        Rng rng{0x56b362edu ^ (0x97531cafu*req)};
        descriptors(m, HISTORY, DDR_BASE + req*REQUEST_BYTES);
        const auto keys = plane(m + INDEX_K, max_keys, rng);
        std::vector<Dot> dots[rows];
        Scores scores[rows];
        for (unsigned r = 0; r < rows; ++r) {
            float weights[heads];
            const auto q = plane(m + INDEX_Q + 72*heads*r, heads, rng, weights);
            dots[r].resize(max_keys);
            scores[r].resize(max_keys);
            score_row(q, keys, weights, dots[r], scores[r]);
            const unsigned live = live_count(HISTORY, r);
            valid += live;
            const auto selected = winners(scores[r], live);
            const auto suffix = std::to_string(req)+"-"+std::to_string(r)+".bin";
            if (!replay) {
                save(in+"/scores"+suffix, scores[r].data(), 4*max_keys);
                save(in+"/ids"+suffix, selected.data(), 4*k);
            } else if (native) {
                auto& core = cores[r%2];
                native_dots(core.dots, r, dots[r]);
                for (unsigned i = 0; i < max_keys; ++i) {
                    if (CSA_SMEM_SCORES)
                        match(core.captured.word(), bits(scores[r][i]), r, i, "SMEM score");
                    else
                        store(m + SCORES + score_stride*r + 4*i, scores[r][i]);
                }
                for (unsigned i = 0; i < k; ++i)
                    match(core.ids.word(), selected[i], r, i, "Native ID");
                check_copies(core.copies, req, r, score_passes(scores[r], selected, live));
            }
            if (replay) std::memcpy(m + INDEX_IDS + 4*k*r, selected.data(), 4*k);
        }
        preflight_index(m, HISTORY);
        if (replay && !native)
            for (unsigned t = 0; t < 2; ++t)
                folded_dots(cores[t].dots, cores[t].ranks, t, HISTORY, dots, scores);
    }
    if (replay) {
        for (auto& core : cores) core.finish();
        verify_image(raw+"/output.bin", mem);
        for (unsigned req = 0; req < requests; ++req) {
            auto* m = mem.data()+req*REQUEST_BYTES;
            std::memset(m + INDEX_IDS, 0xa5, 4*k*rows);
            if (native && !CSA_SMEM_SCORES) std::memset(m + SCORES, 0xa5, score_stride*rows);
        }
        verify_image(in+"/input.bin", mem);
    } else {
        save(in+"/input.bin", mem.data(), mem.size());
    }
    std::cout << "PASS index-only " << PROFILE << ' ' << (replay ? mode : "prepare")
              << " L=" << HISTORY << " requests=" << requests << " R=" << rows
              << " H=" << heads << " k=" << k << " padded_keys=" << max_keys
              << " live_scores=" << valid << " ID_words=" << requests*rows*k
              << " SMEM=" << CSA_SMEM_SCORES << " unroll4=" << CSA_HIST4 << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "prepare") process(argv[2], "", "");
        else if (argc == 5 && std::string(argv[1]) == "check") process(argv[2], argv[3], argv[4]);
        else throw std::runtime_error("fixture prepare OUT | check OUT RAW native|mixed");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

// Check the threshold RTL. Candidate storage and stable compaction are software.
#include "profiles.h"
#include "Vradix_match.h"
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Word = std::uint32_t;
using IDs = std::vector<int>;
using Scores = std::vector<float>;
constexpr int run = 1280;
std::mt19937 rng(56066);
Vradix_match dut;
int tests = 0, stalled = 0;

struct Events {
    int merges = 0, lines = 0, packs = 0, reads = 0, searches = 0;
};

void check(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "merge=" << tests << " plane=" << int(dut.plane) << " error=" << what << '\n';
        throw std::runtime_error(what);
    }
}

void tick() {
    dut.clk = 1;
    dut.eval();
    dut.clk = 0;
    dut.eval();
}

void reset() {
    dut.rst = 1;
    dut.start = 0;
    dut.step = 0;
    tick();
    check(!dut.done && !dut.busy && !dut.rd && !dut.cam_search && !dut.cam_write, "reset");
    dut.rst = 0;
}

void launch(int k, int b) {
    dut.large_k = k == 2048;
    dut.run_count = b;
    dut.start = 1;
    dut.step = 0;
    tick();
    check(!dut.busy && !dut.done, "paused launch");
    dut.step = 1;
    tick();
    check(dut.busy && !dut.done, "start");
    dut.large_k = k != 2048;  // The command is already captured.
    dut.run_count = 0;
    dut.start = 0;
}

Word rank_of(float score) {
    static_assert(sizeof(Word) == sizeof(float), "binary32 required");
    Word bits;
    std::memcpy(&bits, &score, sizeof(bits));
    if (bits == 0x80000000u) bits = 0;
    return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

// Oracle uses numerical FP32 scores and logical IDs, independent of the rank transform.
IDs sorted_ids(const Scores& scores, int n) {
    IDs order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a > b : scores[a] > scores[b];
    });
    return order;
}

// Candidates are in ascending ID order, so a later index wins an equal-score tie.
IDs merge(const Scores& scores, int k, int mode, Events& events, int heads = 32) {
    const int m = int(scores.size()), n = (m + 31) / 32;
    IDs order = sorted_ids(scores, m);
    const float cutoff = scores[order[k - 1]];
    int skip = 0;
    for (int i = k; i < m; ++i) skip += scores[order[i]] == cutoff;
    std::vector<Word> ranks(32 * n, 0xffffffffu);  // Poison invalid lanes.
    std::transform(scores.begin(), scores.end(), ranks.begin(), rank_of);
    const Word threshold = rank_of(cutoff);

    // A line survives pass p's input filter iff a valid lane has the first p
    // digits of the final threshold. This also predicts all suppressed accesses.
    bool live[8][104] = {};
    for (int p = 0; p < 8; ++p)
        for (int i = 0; i < m; ++i)
            if (p == 0 || ((ranks[i] ^ threshold) >> (32 - 4 * p)) == 0)
                live[p][i / 32] = true;

    launch(k, m - k);
    int active = 0, searches = 0, writes = 0;
    for (int t = 0; !dut.done; ++t) {
        const int p = active / (2 * n + 26), j = active % (2 * n + 26);
        check(dut.busy && t < 12000 && p < 8 && dut.plane == p, "progress");
        const bool step = mode == 0 ? true : mode == 1 ? (t + 1) % heads != 0
                                           : mode == 2 ? rng() % 4 != 0 : t % 4 == 0;
        dut.step = step;
        dut.eval();
        const bool search = step && p > 0 && j % 2 == 0 && j < 2*n && live[p - 1][j/2];
        const bool read = step && j % 2 == 0 && j >= 2 && j < 2*n + 2 && live[p][j/2 - 1];
        const bool write = step && p < 7 && j % 2 && j >= 5 && j < 2*n + 5 && live[p][(j-5)/2];
        check(dut.cam_search == search && dut.cam_write == write, "bank schedule");
        check(dut.rd == read && (!read || dut.line_index == j/2 - 1), "plane schedule");

        std::array<Word, 4> next{};
        if (read) {
            for (int lane = 0; lane < 32; ++lane) {
                const Word digit = (ranks[32 * (j/2 - 1) + lane] >> (28 - 4 * p)) & 15u;
                next[lane / 8] |= digit << (4 * (lane % 8));
            }
        } else {
            for (Word& value : next) value = rng();  // Never preserve SRAM data on a stall.
        }
        tick();
        for (int i = 0; i < 4; ++i) dut.digits[i] = next[i];
        active += step;
        stalled += !step;
        events.reads += read;
        searches += search;
        writes += write;
    }
    check(!dut.busy && active == 8 * (2 * n + 26) && searches == writes, "finish");
    check(dut.threshold == threshold && dut.skip == skip, "threshold or tie skip");
    dut.step = 0;
    for (int i = 0; i < 3; ++i) {
        tick();
        check(dut.done && !dut.busy && dut.threshold == threshold && dut.skip == skip,
              "held completion");
    }

    IDs kept;
    int remaining = dut.skip;
    for (int i = 0; i < m; ++i) {
        if (ranks[i] == dut.threshold && remaining) --remaining;
        else if (ranks[i] >= dut.threshold) kept.push_back(i);
    }
    order.resize(k);
    std::sort(order.begin(), order.end());
    check(remaining == 0 && kept == order, "stable selection");
    dut.step = 1;
    tick();
    check(!dut.done && !dut.busy, "consumed completion");
    ++tests;
    ++events.merges;
    events.lines += n;
    events.packs += (n + 3) / 4;
    events.searches += searches;
    return kept;
}

Scores fixture(int n, int pattern) {
    Scores scores(n);
    for (int i = 0; i < n; ++i) {
        Word x = rng();
        switch (pattern) {
            case 0: x = i % 2 ? 0x80000000u : 0; break;
            case 1: x = (x & 0x80000000u) | (x % 0x7f800000u); break;
            case 2: x = 0x3f800000u | (x & 0x007fffffu); break;
            case 3: x = 0x3f800000u | (x & 3u); break;
            // Drop the first B line before the AB prefix can resurrect stale B data.
            case 4: x = i < 32 ? 0x30000000u : 0x2b000000u; break;
            case 5: x = 0x3f800000u + i; break;
            case 6: x = 0xbf800000u + i; break;
            default: x = (x & 1u) ? 0xff7fffffu : 0x7f7fffffu;
        }
        std::memcpy(&scores[i], &x, sizeof(x));
    }
    return scores;
}

void row(const Scores& scores, Profile x, int n, int r, bool report, int prepared = max_visible) {
    const int v = std::min(prepared, std::max(0, n - x.window) / x.pool);
    const int k = x.k;
    IDs ids(std::min(k, v));
    std::iota(ids.begin(), ids.end(), 0);
    Events events;
    int capacity = run - r * (run / 8);
    for (int i = k; i < v; capacity = run) {
        const int end = std::min(v, i + capacity);
        while (i < end) ids.push_back(i++);
        Scores input;
        for (int id : ids) input.push_back(scores[id]);
        IDs next;
        for (int j : merge(input, k, 1, events, x.heads)) next.push_back(ids[j]);
        ids.swap(next);
    }
    IDs ref = sorted_ids(scores, v);
    ref.resize(std::min(v, k));
    std::sort(ref.begin(), ref.end());
    check(ids == ref, "full-row numerical sort");
    if (report)
        std::cout << "replay profile=" << x.name << " n=" << n << " V=" << v
                  << " H=" << x.heads << " k=" << k << " merges=" << events.merges
                  << " N=" << events.lines << " P=" << events.packs
                  << " D=" << events.reads << " C=" << events.searches << '\n';
}

// Constant planes make the threshold independent of the requested line.
// Consume the old result and launch a different shape on the very same edge.
void check_handoff() {
    for (int i = 0; i < 4; ++i) dut.digits[i] = 0x88888888u;
    launch(512, 1);
    for (int lines : {17, 104}) {
        for (int i = 0; i < 8 * (2 * lines + 26); ++i) {
            check(dut.busy && !dut.done, "back-to-back progress");
            tick();
        }
        check(dut.done && !dut.busy && dut.threshold == 0x88888888u &&
              dut.skip == (lines == 17 ? 1 : run), "back-to-back result");
        dut.run_count = run;
        dut.large_k = 1;
        dut.start = lines == 17;
        tick();
        dut.start = 0;
    }
    check(!dut.busy && !dut.done, "back-to-back retirement");
}

void replay(const char* file) {
    std::ifstream input(file, std::ios::binary);
    for (Profile x : profiles) {
        Scores scores(max_visible);
        input.read(reinterpret_cast<char*>(scores.data()), scores.size() * sizeof(float));
        check(bool(input), "missing or short score stream");
        for (float score : scores) check(std::isfinite(score), "nonfinite input");
        for (int n : {131072, 262144, 524288}) row(scores, x, n, 7, true);
        for (int r = 0; r < 8; ++r) {
            const int k = x.k, first = k + run - r * (run / 8);
            for (int v : {0, 1, k - 1, k, k + 1, first, first + 1, first + run + 17})
                row(scores, x, (v + 1) * x.pool - 1 + x.window, r, false);
        }
        if (x.window) row(scores, x, 127, 0, false);
        if (x.pool == 4 && x.heads == 64) row(scores, x, 4096, 7, false, 513);
    }
    check(input.peek() == std::ifstream::traits_type::eof(), "excess scores");
}
}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    check(argc <= 2, "usage: Vradix_match [scores.bin]");
    reset();
    // Interrupt a live search with a pending SRAM response, then reuse the bank.
    for (int i = 0; i < 4; ++i) dut.digits[i] = 0;
    // Exercise both phases separately. A search never coincides with a write.
    for (int t : {6, 7}) {
        launch(2048, run);
        for (int i = 0; i < 2*104 + 26 + t; ++i) tick();
        check(t == 6 ? dut.cam_search && dut.rd : dut.cam_write, "restart fixture");
        dut.step = 0;
        tick();
        reset();
    }
    Events events;
    for (int k : {512, 2048}) {
        for (int p = 0; p < 8; ++p)
            for (int mode = 0; mode < 4; ++mode)
                merge(fixture(k + run, p), k, mode, events);
        for (int b = 1; b <= run; ++b)
            merge(fixture(k + b, b % 8), k, b % 4, events);
    }
    check_handoff();
    if (argc == 2) replay(argv[1]);
    dut.final();
    std::cout << "PASS merges=" << tests << " stalled=" << stalled << '\n';
}
